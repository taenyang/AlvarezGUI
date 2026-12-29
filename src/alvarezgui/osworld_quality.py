"""OSWorld teacher V2 admission policy. Used by the assembler, registry and H800 staging."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

from alvarezgui.policy_output import policy_instruction, parse_policy_output
from alvarezgui.rsi_policy import ASSEMBLE, POLICY
from alvarezgui.rsi_review import _source_digest

EXTENSION = 'editor-variants-02'
REFILL = 'single-line-01'
REFILL_SHA = '0148220b875c9c24c8bc9b939805891528d9fa655978f9248c6269a64d37d58a'
VERSION = 'osworld-teacher-v2-workflows-01'
FORMAT = 'desktop-thought-action-v1'
# Canonical digest of the approved plan, including prompts, source files, split and task specs.
PLAN_SHA = '66b167fa2e5e73b63af476b2f084711faeb2bda2430bdc2cd9b9e58f5ea9b8c3'
POLICY_VERSION = 'desktop-workflows-qc-1'
ROW_CAP = ASSEMBLE['max_new_rows_per_task']
# Admission limits include terminate. They never truncate a trajectory or change the VM budget.
LIMITS = {
    'priority-board': 10, 'dispatch-log': 14, 'stock-report': 14,
    'shipment': 18, 'inspection': 18, 'file-handoff': 18, 'split-delivery': 20,
    'release-note': 22, 'sign-off': 22, 'clean-roster': 22, 'update-manifest': 24,
    'invoice': 28, 'variance': 28,
}
FILES = {'plan.json', 'episodes.jsonl', 'steps.jsonl', 'train.jsonl', 'sampling.jsonl',
         'qc.json', 'holdout.jsonl', 'evidence.json', 'corrections.jsonl'}


MERGED = 'osworld-teacher-clean-v3-merged'
# Exact ordered union. Includes both source plans, QC reports, samples, steps and frame hashes.
MERGED_MANIFEST = 'b0aeecc09a37f2f0c34be4185abdc38112f4e69b442df4070efc86fa8190ee92'


V4 = 'osworld-teacher-v4-office-100'
RELEASES = (VERSION, MERGED, V4)


def guarded(version):
    return (version or '').startswith(('osworld-teacher-v2-', 'osworld-teacher-clean-v3-',
                                      'osworld-teacher-v4-', 'osworld-teacher-v5-'))


def verify_release(version, directory, *, image_root=None):
    if version == V4:
        from alvarezgui import osworld_v4_release
        require(version == osworld_v4_release.VERSION, 'V4 release mismatch')
        return osworld_v4_release.verify(directory, image_root=image_root)
    if version == VERSION:
        return verify(directory, image_root=image_root)
    require(version == MERGED, 'unknown desktop release')
    from alvarezgui.policy_training import validate_rows
    payload = (directory/'manifest.json').read_bytes()
    require(sha(payload) == MERGED_MANIFEST, 'unapproved merged manifest')
    manifest = json.loads(payload)
    data = {}
    for name in FILES:
        blob = (directory/name).read_bytes()
        require(sha(blob) == manifest['sha256'][name], 'checksum: '+name)
        if name in ('train.jsonl', 'steps.jsonl'):
            data[name] = list(map(json.loads, blob.splitlines()))
    rows = data['train.jsonl']
    seen = set()
    for row, step in zip(rows, data['steps.jsonl'], strict=True):
        require(row['image'] == str((image_root or directory)/step['image']), 'merged image root')
        for field, key in [('image', 'input_sha256'), ('execution_image', 'execution_sha256')]:
            if step[field] not in seen:
                require(sha((directory/step[field]).read_bytes()) == step[key], 'merged image checksum')
                seen.add(step[field])
    validate_rows(rows, FORMAT, 'sft')
    return rows


def require(condition, message):
    if not condition:
        raise ValueError('OSWorld QC: ' + message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(value):
    return sha(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode())


def check_plan(plan):
    require(digest(plan) == PLAN_SHA and plan['version'] == VERSION, 'unapproved plan')
    require(plan['reviewer'] == POLICY['visual_review']['teacher'], 'reviewer changed')
    return {(c['domain'], c['skill'], c['seed']): c for c in plan['cases']}


EXTENSION_SHA = '8043ffc1ba081d7ba45c8cac4788b8d80a324a13217b0a32545e691aae90356d'


def extension_cases(plan, spec):
    require(digest(spec) == EXTENSION_SHA and spec['parent'] == digest(plan) == PLAN_SHA
            and spec['refill'] == REFILL_SHA and spec['revision'] == EXTENSION, 'unexpected extension plan')
    all_cases = plan['cases'] + spec['cases']
    require(len({c['goal'].strip().casefold() for c in all_cases}) == len(all_cases)
            and all(c['seed'] not in (*plan['train_seeds'], plan['holdout_seed']) for c in spec['cases']),
            'extension split collision')
    return {(c['domain'], c['skill'], c['seed']): c for c in spec['cases']}


def classify_failure(event):
    reason = event.get('reason', '')
    if reason == 'review unavailable':
        return 'review_pending'
    if reason == 'teacher gateway':
        return 'teacher_service'
    if reason.startswith('review:'):
        return 'visual_rejection'
    if event['status'] == 'unavailable':
        return 'environment'
    if event['status'] == 'error':
        return 'pipeline_error'
    if reason in ('unsupported input', 'unsupported shortcut', 'invalid format', 'rejected action'):
        return 'protocol'
    return 'teacher_outcome'


def select(candidates, quota):
    """Prefer short verified paths; at equal length prefer a new action sequence."""
    groups = defaultdict(list)
    selected, dropped = [], {}
    for item in candidates:
        if item['steps'] > LIMITS[item['skill']]:
            dropped[item['recording']] = 'over_budget'
        else:
            groups[item['domain'], item['skill']].append(item)
    for key in sorted(groups):
        pool = groups[key]
        seeds, paths, used = set(), set(), 0
        while pool:
            item = min(pool, key=lambda c: (c['steps'], c['path'] in paths, c['seed'], c['recording']))
            pool.remove(item)
            if item['seed'] in seeds:
                dropped[item['recording']] = 'same_seed'
            elif len(seeds) >= quota:
                dropped[item['recording']] = 'quota'
            elif used + item['steps'] > ROW_CAP:
                dropped[item['recording']] = 'row_cap'
            else:
                selected.append(item)
                seeds.add(item['seed'])
                paths.add(item['path'])
                used += item['steps']
    return selected, dropped


def bucket(ep, step, label):
    kind = step['action']['type']
    if label == 'recovery':
        return 'recovery'
    if kind in ('wait', 'enter', 'scroll'):
        return 'basic'
    if kind == 'terminate':
        return 'standard'
    if kind == 'swipe' or ep['domain'] in ('multi_apps', 'libreoffice_calc'):
        return 'hard'
    return 'standard'


def supervised(ep, step, label, history, directory):
    """Derive the exact allowed row; no teacher memory, hidden weights or audit text in the prompt."""
    eid, i = ep['episode_id'], step['step_id']
    rid = f'{eid}:{i}'
    target = {'thought': step['thought'], **step['action']}
    reply = json.dumps(target, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    require(parse_policy_output(reply, FORMAT) == target, 'invalid target')
    prompt = policy_instruction(ep['goal'], FORMAT, history)
    key = bucket(ep, step, label)
    row = dict(id=rid, episode_id=eid, group_id=ep['domain']+'-'+ep['skill'], step_id=i,
               task_type='osworld', runtime_backend='osworld', screen='1920x1080',
               app_image=f"osworld_train:{ep['domain']}/{ep['skill']}/{ep['seed']}",
               source='visual-desktop-teacher', image=str(directory/step['image']),
               image_sha256=step['input_sha256'], instruction=ep['goal'], history=history,
               history_steps=16, output_format=FORMAT, thought=step['thought'], done=step['done'],
               reward=step['reward'], sft_bucket=key,
               conversations=[dict(role='user', content=prompt), dict(role='assistant', content=reply)])
    sample = dict(sample_id=rid, step_uid=rid, role='new_demo', weight=1, review=label,
                  sft_bucket=key, skills=[ep['domain'], ep['skill'], step['action']['type']])
    return row, sample, (history+[target])[-16:]


def summary(episodes, samples, plan):
    counts = Counter(ep['skill'] for ep in episodes)
    actions = Counter(s['skills'][-1] for s in samples)
    by_skill = Counter(s['skills'][1] for s in samples)
    require(all(n <= ROW_CAP for n in by_skill.values()), 'per-skill row cap')
    require(all(n <= plan['quota'] for n in counts.values()), 'per-skill quota')
    gaps = {k: plan['quota']-counts[k] for k in LIMITS if counts[k] < plan['quota']}
    return dict(episodes=len(episodes), rows=len(samples), missing_variants=gaps,
                selection='raw-v1', max_new_rows_per_task=ROW_CAP, base=dict(dataset_version=None, rows=0),
                added=[dict(episode_id=e['episode_id'], teacher=e['teacher'], rows=e['steps'],
                            round=VERSION, thought_rewrites=0) for e in episodes],
                new_rows_by_task=dict(by_skill), actions=dict(actions),
                absent_actions=sorted({'scroll', 'swipe', 'right_click', 'double_click', 'text', 'tap', 'hotkey'}-actions.keys()),
                lengths=dict(Counter(str(ep['steps']) for ep in episodes)),
                labels=dict(Counter(s['review'] for s in samples)),
                skill_buckets_by_role={'new_demo': dict(Counter(s['sft_bucket'] for s in samples))})


def check_episode(ep, steps, evidence, plan, cases):
    d, k, seed = ep['domain'], ep['skill'], ep['seed']
    case = cases.get((d, k, seed))
    eid = f'owtrain:{d}-{k}:{seed}'
    require(case and type(seed) is int and seed != plan['holdout_seed'] and ep['episode_id'] == eid
            and ep['goal'] == case['goal'] and ep['budget'] == case['limit']
            and 2 <= len(steps) == ep['steps'] <= LIMITS[k], 'case, split or length mismatch')
    first, last = ep['initial'], ep['final']
    require(first['success'] is False and first['total'] == 0 and last['success'] is True and last['total'] == 1
            and first['actual_sha256'] != first['expected_sha256'] == last['expected_sha256'] == last['actual_sha256']
            and first['metric'] == last['metric'] == 'OSWorld exact_match', 'terminal grade')
    audit, source = evidence['audit'], evidence['source']
    labels = audit['steps']
    require(audit['reviewer'] == plan['reviewer'] and audit['prompt_sha256'] == plan['review_prompt']
            and audit['evidence'] == ep['evidence'] == sha(json.dumps(source, ensure_ascii=False).encode())
            and labels == source['steps'] and len(labels) == len(steps), 'review binding')
    raw = [{key: value for key, value in step.items() if key not in ('id', 'episode_id', 'execution_image')}
           for step in steps]
    require(_source_digest(raw, [s['input_sha256'] for s in steps]) == source['source'], 'source changed')
    require(ep['fingerprint'] == digest([[s['instruction'], s['input_sha256'], s['action']] for s in steps]),
            'fingerprint mismatch')
    for i, (s, verdict) in enumerate(zip(steps, labels, strict=True)):
        terminal = i == len(steps)-1
        require(type(verdict['id']) is int and verdict['id'] == i and verdict['label'] in ('keep','recovery')
                and isinstance(verdict['evidence'], str) and 4 <= len(verdict['evidence'].strip()) <= 400,
                'missing or rejected verdict')
        require(s['episode_id'] == eid and s['id'] == f'{eid}:{i}' and s['step_id'] == i
                and s['instruction'] == case['goal'] and s['teacher'] == ep['teacher'] in (plan['primary'], plan['fallback'])
                and s['done'] is terminal and (s['action']['type'] == 'terminate') == terminal
                and s['reward'] == (last if terminal else {'total': 0., 'success': False}), 'step binding')
        for field, key in [('image', 'input_sha256'), ('execution_image', 'execution_sha256')]:
            require(re.fullmatch('[0-9a-f]{64}', s[key]) and s[field] == f"images/{s[key]}.png", 'frame path')
    return labels


def verify(directory: Path, *, image_root=None, complete=True):
    """Read once and return the exact validated rows for staging, not a second path lookup."""
    from alvarezgui.policy_training import validate_rows
    manifest = json.loads((directory/'manifest.json').read_bytes())
    require(manifest['dataset_version'] == VERSION and manifest['output_format'] == FORMAT
            and manifest['schema_version'] == 'desktop-sft-v1' and set(manifest['sha256']) == FILES, 'manifest')
    data = {}
    for name in FILES:
        payload = (directory/name).read_bytes()
        require(sha(payload) == manifest['sha256'][name], f'checksum: {name}')
        data[name] = ([json.loads(line) for line in payload.splitlines()] if name.endswith('.jsonl') else json.loads(payload))
    plan, qc = data['plan.json'], data['qc.json']
    cases = check_plan(plan)
    require(data['holdout.jsonl'] == [c for c in plan['cases'] if c['seed'] == plan['holdout_seed']]
            and not data['corrections.jsonl'], 'reserved set')
    rows, steps, samples = data['train.jsonl'], data['steps.jsonl'], data['sampling.jsonl']
    episodes, evidence = data['episodes.jsonl'], data['evidence.json']
    require(0 < len(rows) == len(steps) == len(samples) == manifest['sample_count'], 'row count')
    coverage = {ep['episode_id']: ep['evidence'] for ep in episodes}
    require(len(coverage) == len(episodes) == manifest['episodes'] and set(coverage) == set(evidence)
            and qc['visual_review'] == {'teacher': plan['reviewer'], 'episodes': coverage}, 'review coverage')
    refill = qc.get('refill')
    if refill is not None:
        require(digest(refill) == REFILL_SHA and refill['parent'] == PLAN_SHA, 'refill plan')
    extra = {}
    if 'extension' in qc:
        require(refill is not None, 'missing first refill')
        extra = extension_cases(plan, qc['extension'])
    seen, pos = set(), 0
    for ep in episodes:
        revision = ep.get('revision', 'original')
        if revision == EXTENSION:
            approved = extra
        else:
            require(ep['seed'] in plan['train_seeds'] and (revision == 'original' or
                    (revision == REFILL and refill and ep['skill'] in refill['skills'])),
                    'unapproved recording revision')
            approved = cases
        seq = steps[pos:pos+ep['steps']]
        labels = check_episode(ep, seq, evidence[ep['episode_id']], plan, approved)
        history = []
        for step, label in zip(seq, labels, strict=True):
            for key in ('input_sha256', 'execution_sha256'):
                h = step[key]
                if h not in seen:
                    require(sha((directory/'images'/(h+'.png')).read_bytes()) == h, 'image checksum')
                    seen.add(h)
            row, sample, history = supervised(ep, step, label['label'], history, image_root or directory)
            require(rows[pos] == row and samples[pos] == sample, 'training row or sampling differs from evidence')
            pos += 1
    stats = summary(episodes, samples, plan)
    require(manifest['domains'] == dict(Counter(e['domain'] for e in episodes))
            and manifest['skills'] == len(stats['new_rows_by_task']) and qc['review_prompt'] == plan['review_prompt']
            and qc['official_test_rows'] == qc['replay_rows'] == 0, 'dataset metadata')
    require(pos == len(rows) and all(qc[k] == v for k, v in stats.items()) and qc['policy_version'] == POLICY_VERSION
            and qc['dataset_version'] == VERSION and qc['limits'] == LIMITS and qc['row_cap'] == ROW_CAP,
            'quality summary')
    ready = qc['preview'] is False and not stats['missing_variants'] and not qc['pending_reviews'] and not qc['unfinished']
    require(qc['complete'] is ready and (ready or not complete), 'incomplete batch or pending reviews')
    validate_rows(rows, FORMAT, 'sft')
    return rows
