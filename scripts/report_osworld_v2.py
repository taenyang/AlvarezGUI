"""Build a local WAIT diagnostic ledger. No task imports, model results or worker approvals."""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

if __package__:
    from . import osworld_v21_effects as effects, osworld_v21_judge as judge, osworld_v21_online as net
else:
    import osworld_v21_effects as effects
    import osworld_v21_judge as judge
    import osworld_v21_online as net

from alvarezgui.node_agent import osworld_v2_tasks as v21
from alvarezgui.node_agent.osworld_v2 import asset_index, task_path, verify_asset, verify_release


SAVE = re.compile(r'''hotkey\(\s*['"](?:ctrl|control)['"]\s*,\s*['"]s['"]''', re.I)


def grader_signals(tree):
    """Follow same-module helpers from grading entry points without importing tasks."""
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    classes = [{m.name: m for m in n.body if isinstance(m, ast.FunctionDef)}
               for n in tree.body if isinstance(n, ast.ClassDef)]
    pending = [(fn, scope) for scope in [functions, *classes] for name, fn in scope.items()
               if name == 'evaluate' or name.endswith('_evaluate')]
    seen, flags = set(), set()
    while pending:
        fn, scope = pending.pop()
        if fn in seen:
            continue
        seen.add(fn)
        for node in ast.walk(fn):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and SAVE.search(node.value):
                flags.add('save')
            if not isinstance(node, ast.Call):
                continue
            call = node.func
            if isinstance(call, ast.Name):
                if call.id == 'run_postconfig':
                    flags.add('postconfig')
                if call.id in functions:
                    pending.append((functions[call.id], functions))
            elif isinstance(call, ast.Attribute):
                if call.attr.startswith('_try_export'):
                    flags.add('export')
                if call.attr == 'setup' and isinstance(call.value, ast.Attribute) and call.value.attr == 'setup_controller':
                    flags.add('postconfig')
                if isinstance(call.value, ast.Name) and call.value.id == 'self' and call.attr in scope:
                    pending.append((scope[call.attr], scope))
    return sorted(flags)


def inspect_source(source):
    """Static signals only. Never emit instructions, file names, commands or grading rules."""
    tree = ast.parse(source)
    imports, constants, fields, sites, flags = set(), {}, {}, set(), set()
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    constants[target.id] = node.value.value
        if isinstance(node, ast.ClassDef):
            for stmt in node.body:
                if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                    target = stmt.targets[0] if isinstance(stmt, ast.Assign) else stmt.target
                    if isinstance(target, ast.Name) and target.id in ('volume_size', 'proxy', 'user_simulator'):
                        fields[target.id] = stmt.value.value if isinstance(stmt.value, ast.Constant) else True
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imports.add(node.module or '')
        elif isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.FunctionDef):
            if node.name == 'get_phases':
                flags.add('multi_phase')
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id not in ('build_website_url', 'prepare_stateful_website_urls', '_resolve_service_base'):
                continue
            values = node.args[:1] + [k.value for k in node.keywords if k.arg == 'app']
            for arg in values:
                for val in arg.elts if isinstance(arg, (ast.Tuple, ast.List)) else [arg]:
                    text = val.value if isinstance(val, ast.Constant) else constants.get(getattr(val, 'id', None))
                    if isinstance(text, str) and re.fullmatch('[a-z0-9.-]{1,48}', text):
                        sites.add(text)
    return dict(sites=sorted(sites), website_import='desktop_env.controllers.website' in imports,
                gitlab='desktop_env.controllers.gitlab' in imports,
                judge_import=bool(imports & {'desktop_env.evaluators.model_client', 'openai', 'anthropic'}),
                simulator=bool(fields.get('user_simulator')), multi_phase='multi_phase' in flags,
                volume_gib=fields.get('volume_size'), proxy=bool(fields.get('proxy')),
                grader_signals=grader_signals(tree))


def inventory(root, assets):
    hashes = verify_release(root)
    manifest = json.loads((root / 'benchmark_releases/osworld-v2.1.json').read_bytes())
    index = asset_index(json.loads(assets.with_name(assets.name + '.index.json').read_bytes()), manifest['assets']['commit'])
    groups = defaultdict(Counter)
    checklist_digest = None
    input_digests = {}
    for name, spec in index.items():
        group = name.partition('/')[0].removeprefix('task_')
        path = assets / name
        try:
            verify_asset(path, *spec)
        except (ValueError, OSError):
            outcome = 'invalid' if path.exists() else 'missing'
        else:
            outcome = 'verified'
            if name in effects.INPUTS.values():
                input_digests[name] = hashlib.sha256(path.read_bytes()).hexdigest()
            if name == 'task_029/QA_CHECKLIST.md':
                checklist_digest = hashlib.sha256(path.read_bytes()).hexdigest()
        groups[group][outcome] += 1
    rows = {}
    for image in v21.IMAGES:
        uid = image.removeprefix(v21.PREFIX)
        signals = inspect_source(task_path(root, hashes, image).read_bytes())
        counts = groups['007_hitl' if uid == '007' else uid]
        rows[uid] = dict(lane='offline' if image in v21.LANES['offline'] else 'online', **signals,
                         assets=sum(counts.values()), missing=counts['missing'], invalid=counts['invalid'], attempts=[])
    for uid, name in effects.INPUTS.items():
        rows[uid]['grade_input_digest'] = input_digests.get(name)
    rows['029']['checklist_digest'] = checklist_digest
    return rows, dict(sum(groups.values(), Counter())), dict(groups['shared'])


def evidence(folder, row, profile, frame, transport_failed=False):
    """Unverified files, setup failures and ambiguous outcomes are never measured zeros."""
    result = dict(source=folder, profile=profile, stage=row['stage'], seconds=row.get('seconds'), wait_score=None)
    if 'memory_gib' in row:
        result['memory_gib'] = row['memory_gib']
    if row['stage'] == 'assets':
        result['status'] = 'blocked'
        return result
    if 'model_calls' in row:
        calls = row['model_calls']
        if (not isinstance(calls, dict) or set(calls) != {'generate_chat', 'generate_text'}
                or any(type(n) is not int or n < 0 for n in calls.values())):
            result.update(status='invalid_evidence', reason='model_calls')
            return result
        result.update(calls)
        if any(calls.values()) and not profile.startswith(judge.PROFILE + '-'):
            result.update(status='error', reason='model_service_required')
            return result
    if profile.startswith(judge.PROFILE + '-'):
        result.update({k: row[k] for k in ('judge_id', 'judge_valid', 'judge_delivered') if k in row})
        if not (transport_failed or row.get('error') or row.get('exception')) and not judge.verified(row):
            result.update(status='invalid_evidence', reason='judge_incomplete')
            return result
    if transport_failed or row.get('error') or row.get('exception'):
        result.update(status='error', reason='setup_transport' if transport_failed else row.get('error') or row['exception'])
        return result
    if row['stage'] not in ('complete', 'review') or not frame.is_file() or hashlib.sha256(frame.read_bytes()).hexdigest() != row.get('screen_hash'):
        result.update(status='invalid_evidence', reason='stage_or_frame')
        return result
    score = row.get('wait_score')
    if not row.get('done'):
        result.update(status='review', reason='incomplete_phase')
        return result
    if type(score) not in (int, float) or not 0 <= score <= 1:
        result.update(status='invalid_evidence', reason='invalid_score')
        return result
    pages = row.get('checks', {}).get('pages', {})
    image_fields = ('localImages', 'missingImages', 'missingRemoteImages')
    if pages:
        if any(type(page[k]) is not int or page[k] < 0 for page in pages.values() for k in image_fields if k in page):
            result.update(status='invalid_evidence', reason='invalid_image_counts')
            return result
        result['missing_images'] = sum(page.get('missingImages', 0) for page in pages.values())
        if all('localImages' in page for page in pages.values()):
            result['mirrored_images'] = sum(page['localImages'] for page in pages.values())
        if all('missingRemoteImages' in page for page in pages.values()):
            result['missing_remote_images'] = sum(page['missingRemoteImages'] for page in pages.values())
        if any('missingSources' in page for page in pages.values()):
            allowed = {'empty', 'local_or_inline', 'mirror', 'indexed', 'picsum', 'youtube',
                       'unsplash', 'randomuser', 'invalid_domain', 'other'}
            totals = Counter()
            for page in pages.values():
                counts = page.get('missingSources')
                if (not isinstance(counts, dict) or not counts.keys() <= allowed
                        or any(type(n) is not int or n <= 0 for n in counts.values())
                        or sum(counts.values()) != page.get('missingImages')
                        or page.get('missingRemoteImages', 0) > page['missingImages']):
                    result.update(status='invalid_evidence', reason='invalid_image_sources')
                    return result
                totals.update(counts)
            result['missing_sources'] = ';'.join(f'{key}:{totals[key]}' for key in sorted(totals))
        if any('missingRoles' in page for page in pages.values()):
            totals = Counter()
            for site, page in pages.items():
                allowed = {'unknown'}
                if site in ('mailhub', 'calendar', 'teamchat'):
                    allowed.add('avatar')
                if site == 'teamchat':
                    allowed.add('workspace_icon')
                if site == 'travelhubpro':
                    allowed.add('labeled_search_card')
                if str(site) == '8080' and row.get('task') == '029':
                    allowed.update(('event_banner', 'event_card'))
                counts = page.get('missingRoles')
                if (not isinstance(counts, dict) or not counts.keys() <= allowed
                        or any(type(n) is not int or n <= 0 for n in counts.values())
                        or sum(counts.values()) != page.get('missingImages')):
                    result.update(status='invalid_evidence', reason='invalid_image_roles')
                    return result
                totals.update(counts)
            result['missing_roles'] = ';'.join(f'{key}:{totals[key]}' for key in sorted(totals))
        studio = pages.get('studio.streamview', {})
        if 'hiddenBrokenLogo' in studio:
            result['hidden_broken_logo'] = studio['hiddenBrokenLogo']
    reasons = []
    if 'grade_trace' in row:
        try:
            trace = row['grade_trace']
            result.update(effects.summarize(row['task'], trace))
            if 'grade_copy_check' in row:
                allowed = ('absent',) if trace['cache'] is None else (
                    ('text_equal', 'text_differs') if row['task'] in effects.INPUTS else
                    ('frame_decoded', 'unreadable') if row['task'] == '053' else
                    ('image_decoded', 'unreadable', 'unexpected_format'))
                if row['grade_copy_check'] not in allowed:
                    raise ValueError('invalid cache check')
                result['grade_copy_check'] = row['grade_copy_check']
            if 'slide_changes' in row:
                counts = row['slide_changes']
                allowed = {'exact', 'empty_paragraphs', 'normalized', 'boundaries', 'unpaired',
                           'reordered', 'character_order', 'format_controls', 'punctuation', 'case',
                           'compatibility', 'non_alphanumeric', 'numeric_or_symbol', 'other_text'}
                expected = {'003': 6, '004': 24}.get(row['task'])
                if (not expected or result.get('grade_copy_check') not in ('text_equal', 'text_differs')
                        or not isinstance(counts, dict) or not counts.keys() <= allowed
                        or any(type(n) is not int or n <= 0 for n in counts.values())
                        or sum(counts.values()) not in (expected, expected + counts.get('unpaired', 0))):
                    raise ValueError('invalid slide counts')
                result['slide_changes'] = ';'.join(f'{key}:{counts[key]}' for key in sorted(counts))
            if 'official_text_changes' in row:
                changes = row['official_text_changes']
                limits = {'locked': 17, 'mutable': 7}
                if (row['task'] != '004' or 'slide_changes' not in result or not isinstance(changes, dict)
                        or changes.keys() != limits.keys() or any(type(n) is not int or not 0 <= n <= limits[k]
                                                                for k, n in changes.items())):
                    raise ValueError('invalid official text counts')
                result.update(locked_text_changes=changes['locked'], mutable_text_changes=changes['mutable'])
                if changes['locked']:
                    reasons.append('locked_text_changed')
            if effects.needs_review(row['task'], trace):
                reasons.append('grade_effect')
        except ValueError:
            result.update(status='invalid_evidence', reason='grade_trace')
            return result
    if 'baseline_before' in row or 'baseline_after' in row:
        before, after = row.get('baseline_before'), row.get('baseline_after')
        if (row.get('task') not in ('015', '029', '076', '092') or not {'baseline_before', 'baseline_after'} <= row.keys()
                or any(v is not None and (not isinstance(v, str) or not re.fullmatch('[0-9a-f]{64}', v))
                       for v in (before, after))):
            result.update(status='invalid_evidence', reason='baseline_digest')
            return result
        result['baseline_file'] = 'missing' if None in (before, after) else 'unchanged' if before == after else 'changed'
        if result['baseline_file'] != 'unchanged':
            reasons.append('baseline_file_' + result['baseline_file'])
    if {'baseline_pregrade', 'graded_document', 'graded_checklist'} & row.keys():
        pregrade = row.get('baseline_pregrade')
        document = row.get('graded_document')
        if row.get('task') == '029' and 'graded_document' not in row:
            cached = row.get('graded_checklist')
        elif (row.get('task') == '015' and 'graded_checklist' not in row and isinstance(document, dict)
              and isinstance(document.get('reference'), str) and re.fullmatch('[0-9a-f]{64}', document['reference'])
              and all(type(document.get(k)) is bool for k in ('structure', 'figure'))):
            cached = document.get('result')
        else:
            cached = None
        if ('baseline_file' not in result or any(not isinstance(v, str) or not re.fullmatch('[0-9a-f]{64}', v)
                                                 for v in (pregrade, cached))):
            result.update(status='invalid_evidence', reason='document_trace')
            return result
        result.update(wait_file_unchanged=pregrade == row['baseline_before'],
                      grade_file_unchanged=pregrade == row['baseline_after'],
                      graded_copy_matches=cached == row['baseline_after'])
        if not result['graded_copy_matches'] or (result['baseline_file'] == 'unchanged' and not result['wait_file_unchanged']):
            reasons.append('document_trace_mismatch')
    if profile.startswith('online-') and '-site-images' in profile:
        expected = {'016': {'careerlink', 'mailhub'}, '036': {'teamchat'}, '039': {'studio.streamview'}}
        if (set(pages) != expected.get(row['task']) or any(
                page.get('chromeError') is not False or not page.get('text') or
                not all(k in page for k in image_fields) or
                page['missingRemoteImages'] > page['missingImages'] or
                (page.get('hiddenBrokenLogo') and page['missingImages'] == page['missingRemoteImages'])
                for page in pages.values())):
            reasons.append('site_images_unverified')
    expected_sites = {'026': ('gitlab', 'teamchat'), '041': ('gitlab',),
                      '057': ('overleaf',), '072': ('overleaf', 'teamchat', 'wandb')}.get(row.get('task'))
    if expected_sites:
        if (row.get('hosted_service') != expected_sites[0] or set(pages) != set(expected_sites)
                or any(page.get('chromeError') is not False or not page.get('text') for page in pages.values())):
            reasons.append('hosted_service_unverified')
        else:
            result['hosted_service'] = expected_sites[0]
    if row.get('task') == '082':
        result['guest_aws_verified'] = row.get('guest_aws_verified') is True
        if (not result['guest_aws_verified'] or set(pages) != {'awsconsole', 'mailhub'}
                or any(page.get('chromeError') is not False or not page.get('text') for page in pages.values())):
            reasons.append('guest_aws_unverified')
    if row.get('task') == '081':
        result['compiler_pdf_verified'] = row.get('compiler_pdf_verified') is True
        if not result['compiler_pdf_verified'] or 'overleaf-collab' not in pages:
            reasons.append('collab_unverified')
    if row.get('task') == '047':
        checks = row.get('checks', {})
        if checks.get('application') != 'hertreesfirstpuzzle' or checks.get('window') is not True:
            reasons.append('game_window_unverified')
    if profile.startswith('offline-libero-'):
        if row['task'] != '064' or row.get('libero_setup_checked') is not True:
            result.update(status='invalid_evidence', reason='missing_libero_setup')
            return result
        result['libero_setup_checked'] = True
    if profile.startswith('online-'):
        uid = row['task']
        if uid in net.ADAPTED:
            result['online_setup_checked'] = row.get('online_setup_checked') is True
            if not result['online_setup_checked']:
                reasons.append('setup_unverified')
        for key, expected in [('public_tabs', net.PUBLIC_TABS.get(uid, ())),
                              ('latex_tools', net.LATEX_TOOLS if uid == '037' else ())]:
            if not expected:
                continue
            checks = row.get(key)
            if key == 'public_tabs' and 'public_tab_status' in row:
                details = row['public_tab_status']
                allowed = {'ready', 'challenge', 'browser_error', 'access_error', 'loading', 'short_text', 'target_missing'}
                if (not isinstance(details, dict) or set(details) != set(expected) or not isinstance(checks, dict)
                        or any(not isinstance(v, str) or v not in allowed or checks.get(k) is not (v == 'ready')
                               for k, v in details.items())):
                    result.update(status='invalid_evidence', reason='public_tab_status')
                    return result
                result['public_tab_status'] = ';'.join(f'{host}:{details[host]}' for host in expected)
                if 'public_render' in row:
                    render = row['public_render']
                    fields = {'canvas', 'frame', 'accessNotice'}
                    if (uid not in ('011', '075') or not isinstance(render, dict) or set(render) != set(expected)
                            or any(not isinstance(flags, dict) or set(flags) != fields
                                   or any(type(v) is not bool for v in flags.values())
                                   or (flags['accessNotice'] and checks[host])
                                   for host, flags in render.items())):
                        result.update(status='invalid_evidence', reason='public_render')
                        return result
                    flags = render[expected[0]]
                    result.update(public_canvas=flags['canvas'], public_frame=flags['frame'],
                                  public_access_notice=flags['accessNotice'])
            missing = [name for name in expected if not isinstance(checks, dict) or checks.get(name) is not True]
            result[key] = not missing
            if missing:
                reasons.append(f'{key}_unverified:' + ','.join(missing))
        if profile == net.FIGMA_PROFILE and result.get('public_tabs') and result.get('public_canvas') is not True:
            reasons.append('design_canvas_unverified')
    if profile.startswith('isolated-web-v2-stream'):
        stream = pages.get('streamview', {})
        local, seekable = stream.get('localVideos'), stream.get('seekableVideos')
        if type(local) is not int or type(seekable) is not int or not 0 <= seekable <= local:
            result.update(status='invalid_evidence', reason='stream_counts')
            return result
        result.update(local_videos=local, seekable_videos=seekable)
        expected = {'015': 1, '050': 3, '056': 2, '058': 3, '060': 3}.get(row['task'])
        if local != expected or seekable != local:
            reasons.append('incomplete_streams')
        if row['task'] in ('015', '050', '056'):
            result['player_ready'] = stream.get('playerReady') is True
            if stream.get('playerRoute') in ('home', 'watch', 'other'):
                result['player_route'] = stream['playerRoute']
            if 'tutorialCard' in stream:
                if (row['task'] != '015' or result.get('player_route') != 'home'
                        or stream['tutorialCard'] not in ('visible', 'not_verified_visible', 'absent', 'ambiguous')):
                    result.update(status='invalid_evidence', reason='tutorial_card')
                    return result
                result['tutorial_card'] = stream['tutorialCard']
            if row['task'] == '050' and stream.get('readyPlayers') != 2:
                result['player_ready'] = False
            if not result['player_ready']:
                reasons.append('player_not_ready')
    if score != 0:
        reasons.append('nonzero_wait')
    if result.get('missing_images'):
        reasons.append('missing_images')
    if any(page.get('ready') != 'complete' for page in pages.values()):
        reasons.append('page_not_ready')
    if reasons or row['stage'] == 'review':
        result['reason'] = ';'.join(reasons) or 'manual_review'
    result.update(status='review' if 'reason' in result else 'wait_zero', wait_score=score)
    return result


def collect(base, rows):
    """Use immutable attempt records, not summary modification times (resume rewrites summaries)."""
    events = []
    for summary in base.glob('batch-*/summary.json'):
        batch = summary.parent
        meta = json.loads(summary.read_bytes())
        if meta.get('release') != v21.COMMIT or meta.get('transport') != 'local-kvm' or meta.get('model', True) is not None:
            raise ValueError(f'incompatible batch: {batch.name}')
        for path in batch.glob('*/*/result.json'):
            uid = path.parents[1].name
            row = json.loads(path.read_bytes())
            if uid not in rows or row['task'] != uid or row['attempt'] != path.parent.name:
                raise ValueError(f'inconsistent attempt: {path}')
            profile = row.get('setup_profile') or ('isolated-web-v1' if row.get('sites') else
                       'legacy' if batch.name in ('batch-A', 'batch-B', 'batch-C') else 'strict')
            lane = 'online' if v21.PREFIX + uid in v21.ONLINE else 'offline'
            if (meta.get('lane', 'offline') != lane or row.get('lane', 'offline') != lane
                    or profile.startswith('online-') != (lane == 'online')):
                raise ValueError(f'inconsistent network lane: {path}')
            if profile.startswith(judge.PROFILE + '-') or 'judge_id' in meta or 'judge_id' in row:
                if (uid not in judge.TASKS or not profile.startswith(judge.PROFILE + '-')
                        or profile != meta.get('setup_profile') or not meta.get('judge_id')
                        or row.get('judge_id') != meta['judge_id']):
                    raise ValueError(f'inconsistent judge configuration: {path}')
            if row.get('memory_gib', 4) != 4:
                profile += f"-{row['memory_gib']}g"
            log = path.with_name('probe.log')
            text = log.read_text(errors='replace') if log.is_file() else ''
            failed = 'Failed to launch application. Status code:' in text or 'Setup command transport failed' in text
            item = evidence(str(path.parent.relative_to(base)), row, profile, path.with_name('initial.png'), failed)
            if uid in effects.INPUTS and 'grade_effect' in item:
                digest = rows[uid].get('grade_input_digest')
                item['grade_input_verified'] = bool(digest and row['grade_trace']['before'] == digest)
                if not item['grade_input_verified']:
                    item.update(status='invalid_evidence', reason='grade_input', wait_score=None)
            if uid == '029' and 'graded_copy_matches' in item and 'checklist_digest' in rows[uid]:
                digest = rows[uid]['checklist_digest']
                item['checklist_input_verified'] = bool(digest and row.get('baseline_before') == digest)
                if not item['checklist_input_verified']:
                    item.update(status='invalid_evidence', reason='checklist_input', wait_score=None)
            if lane == 'online':
                item['https_verified'] = row.get('https_verified') is True
                if not item['https_verified'] and item['status'] in ('wait_zero', 'review'):
                    item.update(status='invalid_evidence', reason='missing_guest_https', wait_score=None)
            if item['status'] in ('wait_zero', 'review') and re.search(r'Opening [^\n]+ exceeds time limit', text):
                item.update(status='review', reason=';'.join(filter(None, (item.get('reason'), 'page_open_timeout'))))
            if row['stage'] == 'observe' and 'Failed to get screenshot' in text and not failed:
                item.update(status='error', reason='screenshot_failed', wait_score=None)
            if not log.is_file():
                item.update(status='invalid_evidence', reason='missing_log', wait_score=None)
            events.append((path.stat().st_mtime_ns, uid, item))
    for path in base.glob('smoke[0-9][0-9][0-9]-*/result.json'):
        data = json.loads(path.read_bytes())
        uid = data['task']
        reward = data['result']['reward']
        if (uid not in rows or not path.parent.name.startswith('smoke' + uid + '-') or data.get('model', True) is not None
                or data['action']['type'] != 'wait' or reward['reward_version'] != v21.RELEASE):
            raise ValueError(f'incompatible standalone probe: {path}')
        frame = Path(unquote(urlsplit(data['before']['image_uri']).path)).resolve()
        if not frame.is_relative_to(path.parent.resolve()):
            raise ValueError('unexpected standalone frame location')
        row = dict(stage='complete', done=data['result']['done'], wait_score=reward['total'],
                   screen_hash=data['before']['screen_hash'])
        item = evidence(path.parent.name, row, 'standalone', frame)
        events.append((path.stat().st_mtime_ns, uid, item))
    for _, uid, item in sorted(events, key=lambda event: (event[0], event[2]['source'])):
        rows[uid]['attempts'].append(item)
    for row in rows.values():
        row['latest_by_profile'] = {item['profile']: item for item in row['attempts']}
        # The main view follows the standard 4 GiB probe. Diagnostic RAM variants
        # are separate evidence; they cannot overwrite a failed standard probe.
        normal = [a for a in row['attempts'] if a.get('memory_gib', 4) == 4]
        row['latest'] = normal[-1] if normal else {'status': 'variant_only' if row['attempts'] else 'not_probed'}


def review_category(latest):
    """Pick one primary review queue without changing status, reasons or scores."""
    if latest['status'] != 'review':
        return None
    reasons = {part.partition(':')[0] for part in latest.get('reason', '').split(';')}
    if reasons & {'public_tabs_unverified', 'design_canvas_unverified'}:
        return 'public_access'
    if 'player_not_ready' in reasons or 'incomplete_streams' in reasons:
        return 'tutorial_access'
    if reasons == {'nonzero_wait'}:
        return 'scoring_baseline'
    if reasons == {'grade_effect'} and latest.get('wait_file_unchanged') and latest.get('grade_cache') == 'matches':
        if latest.get('grade_effect') == 'changed' and latest.get('grade_input_verified'):
            return 'grader_rewrite'
        if latest.get('grade_effect') == 'created':
            return 'grader_output'
    if reasons != {'missing_images'}:
        return 'other_review'
    if (latest.get('hidden_broken_logo') is True and latest.get('missing_images') == 1
            and latest.get('missing_remote_images') == 0):
        return 'hidden_logo'
    kinds = {s.partition(':')[0] for s in latest.get('missing_sources', '').split(';') if s}
    if kinds & {'indexed', 'mirror'}:
        return 'image_delivery'
    if not kinds or not kinds <= {'picsum', 'randomuser', 'unsplash', 'youtube', 'invalid_domain', 'empty'}:
        return 'unclassified_image'
    roles = {s.partition(':')[0] for s in latest.get('missing_roles', '').split(';') if s}
    if 'event_card' in roles:
        return 'event_image_check'
    if roles and roles <= {'avatar', 'workspace_icon'} and kinds <= {'picsum', 'randomuser'}:
        return 'identity_images'
    if roles == {'labeled_search_card'} and kinds == {'unsplash'}:
        return 'labeled_search_images'
    if 'invalid_domain' in kinds:
        return 'mixed_image_sources'
    return 'empty_image_source' if kinds == {'empty'} else 'external_image'


# Priority is for investigation only. The second field describes evidence,
# not proof of fault or permission to include a task in a benchmark run.
REVIEW_QUEUE = {
    'public_access': ('P1', 'public_site'),
    'tutorial_access': ('P1', 'tutorial_route'),
    'image_delivery': ('P1', 'local_delivery'),
    'other_review': ('P1', 'unresolved'),
    'unclassified_image': ('P2', 'unresolved'),
    'event_image_check': ('P1', 'checklist_relevant'),
    'identity_images': ('P2', 'avatar_or_workspace'),
    'labeled_search_images': ('P2', 'search_card'),
    'mixed_image_sources': ('P2', 'site_and_external'),
    'external_image': ('P2', 'external_reference'),
    'scoring_baseline': ('P2', 'initial_score'),
    'grader_rewrite': ('P2', 'grading_interval'),
    'grader_output': ('P1', 'grading_interval'),
    'empty_image_source': ('P3', 'empty_src'),
    'hidden_logo': ('P3', 'hidden_local_resource'),
}


def review_fields(uid, item, audit):
    category = review_category(item)
    if category is None:
        return {}
    priority, origin = REVIEW_QUEUE[category]
    fields = dict(review_priority=priority, review_category=category, review_origin=origin)
    if 'nonzero_wait' in item.get('reason', '').split(';'):
        # A new attempt invalidates the old attribution, even at the same score.
        record = audit.get(uid, {})
        if (item.get('baseline_file') == 'unchanged' and item.get('source')
                and record.get('source') == item['source'] and record.get('unchanged') is True
                and record.get('wait_score') == item.get('wait_score') == 0.05
                and item.get('generate_chat') == item.get('generate_text') == 0):
            components = record.get('components', {})
            expected = {'015': 'structure', '076': 'slide_2', '092': 'preexisting_presentation'}.get(uid)
            if (expected and isinstance(components, dict) and components.get(expected) == 0.05
                    and all(v == 0 for k, v in components.items() if k != expected)):
                fields['initial_credit'] = expected
        if (uid == '015' and item.get('baseline_file') == 'changed'
                and item.get('wait_file_unchanged') is True and item.get('grade_file_unchanged') is False
                and item.get('graded_copy_matches') is True and item.get('source') == record.get('source')
                and record.get('unchanged') is False and record.get('change_stage') == 'grading'
                and record.get('graded_structure') is True and record.get('graded_figure') is False
                and item.get('generate_chat') == item.get('generate_text') == 0
                and record.get('wait_score') == item.get('wait_score') == .05):
            fields['initial_credit'] = 'structure_with_grade_change'
        fields.setdefault('initial_credit', 'unverified')
    return fields


def write_reports(out, rows, totals, shared):
    audit_path = out / 'initial-audit.json'
    audit = json.loads(audit_path.read_bytes()) if audit_path.is_file() else {}
    records = audit.get('results', {}) if (audit.get('scope') == 'local-wait-attribution-only'
                                           and audit.get('release') == v21.COMMIT) else {}
    reviews = {uid: review_fields(uid, row['latest'], records) for uid, row in rows.items()}
    reviews = {uid: fields for uid, fields in reviews.items() if fields}
    summary = dict(release=v21.COMMIT, scope='local-kvm-wait-only', assets=totals, shared_assets=shared,
                   tasks=len(rows), probed=sum(bool(r['attempts']) for r in rows.values()),
                   latest_status=dict(Counter(r['latest']['status'] for r in rows.values())),
                   review_priorities=dict(Counter(r['review_priority'] for r in reviews.values())),
                   attempts=sum(len(r['attempts']) for r in rows.values()))
    fields = ['task', 'lane', 'status', 'profile', 'memory_gib', 'stage', 'wait_score', 'reason', 'missing_images', 'mirrored_images', 'attempts',
              'missing_remote_images', 'missing_sources', 'missing_roles', 'hidden_broken_logo', 'baseline_file', 'player_route',
              'https_verified', 'online_setup_checked', 'public_tabs',
              'public_tab_status', 'public_canvas', 'public_frame', 'public_access_notice', 'tutorial_card',
              'wait_file_unchanged', 'grade_file_unchanged', 'graded_copy_matches', 'checklist_input_verified',
              'grade_effect', 'grade_cache', 'grade_calls', 'grade_copy_check', 'grade_input_verified', 'slide_changes',
              'locked_text_changes', 'mutable_text_changes',
              'review_priority', 'review_category', 'review_origin', 'initial_credit',
              'latex_tools', 'libero_setup_checked', 'compiler_pdf_verified',
              'hosted_service', 'guest_aws_verified', 'judge_id', 'judge_valid', 'judge_delivered',
              'local_videos', 'seekable_videos', 'player_ready', 'generate_chat', 'generate_text', 'sites', 'website_import', 'gitlab',
              'judge_import', 'simulator', 'multi_phase', 'volume_gib',
              'proxy', 'assets', 'missing', 'invalid', 'grader_signals', 'source']
    buf = io.StringIO(newline='')
    writer = csv.DictWriter(buf, fieldnames=fields, extrasaction='ignore')
    writer.writeheader()
    for uid, row in rows.items():
        writer.writerow({**row, **row['latest'], **reviews.get(uid, {}), 'task': uid, 'attempts': len(row['attempts']),
                         'sites': ';'.join(row['sites']), 'grader_signals': ';'.join(row['grader_signals'])})
    out.mkdir(parents=True, exist_ok=True)
    report = dict(summary=summary, rows=rows, reviews=reviews)
    for name, content in [('tasks.csv', buf.getvalue()), ('report.json', json.dumps(report, indent=2))]:
        temp = out / (name + '.tmp')
        temp.write_text(content, encoding='utf-8')
        temp.replace(out / name)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path, help='Directory containing release/, batch-*/ and smokeNNN-*/')
    parser.add_argument('--assets', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    root = args.base / 'release'
    rows, totals, shared = inventory(root, args.assets or root / 'cache/osworld_v2_assets')
    collect(args.base, rows)
    print(json.dumps(write_reports(args.output or args.base / 'inventory', rows, totals, shared), indent=2))


if __name__ == '__main__':
    main()
