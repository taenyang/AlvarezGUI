"""OSWorld V5 lifecycle. Independent of Android rounds and the frozen V4 pilot."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from alvarezgui import osworld_rsi as ow, osworld_quality as qc, working_memory as wm
from alvarezgui.rsi_policy import POLICY as RSI_POLICY
from alvarezgui.rsi_strategy import Strategy

VERSION = 'osworld-teacher-v5-memory-100'
CONTROL = 'osworld-teacher-v4-memory-control'
POLICY = 'desktop-rsi-v5-patch-1'
# Pilot = 2 wrong-sheet + 8 feasibility. Do not count those a second time in recovery.
QUOTAS = {'pilot': 10, 'recovery': 23, 'calc': 18, 'impress': 15,
          'multi_apps': 20, 'file_menu': 8, 'verification': 6}
NEW = {'multi_apps': 9680, 'file_menu': 9700, 'verification': 9720}
PARENT = 'dc4c1365888e3511f99368b7a24a00cebf75fa85dd481f35c6c9c5f0fa6662d7'
# Only reviewed, immutable full releases can be pinned here. A local preview cannot self-approve.
APPROVED: dict[str, str] = {}


def contract():
    cfg = Strategy()
    return dict(policy=POLICY, teachers=[cfg.primary, cfg.fallback], reviewer=RSI_POLICY['visual_review']['teacher'],
                attempts_per_seed=cfg.attempts_per_seed, min_failed_seeds=cfg.failed_seeds,
                max_rows_per_skill=cfg.max_new_rows_per_task, quotas=QUOTAS, history=wm.WINDOW,
                output_format=wm.DESKTOP_FORMAT, profile=wm.PATCH, tokens=wm.OUTPUT_TOKENS,
                memory_tokens=wm.MEMORY_TOKENS, parent=PARENT, rules='rules02')


def work(data):
    return Path(data) / 'rsi-osworld' / VERSION


def folders(data, key):
    qc.require(key in QUOTAS, 'unknown desktop wave')
    if key == 'pilot':
        return [Path(data) / 'ow-teacher-v5-pilot-1229']
    stem = 'ow-teacher-v5-' + key
    return [Path(data) / (stem + suffix) for suffix in ('-01', '-rules02')]


def priority(diagnosis):
    # The evaluation supplies aggregate needs only; never generate a fixture from a test example.
    domains = {d['domain']: d.get('needs', {}) for d in diagnosis['domains']}
    totals = Counter()
    for counts in domains.values():
        totals.update(counts)
    scores = {'recovery': totals['recovery'], 'verification': totals['completion'], 'file_menu': totals['format']}
    for key, domain in [('calc', 'libreoffice_calc'), ('impress', 'libreoffice_impress'), ('multi_apps', 'multi_apps')]:
        scores[key] = sum(domains.get(domain, {}).values())
    return sorted(scores, key=lambda key: (-scores[key], key))


def adaptive_status(root):
    """Keep generated skills and reviewed student corrections out of the fixed V5 quota."""
    base = root / 'adaptive'
    batches = []
    for path in sorted(base.glob('[0-9][0-9][0-9][0-9]/skills.json')):
        plan = ow.read(path)
        directory = path.parent
        report = ow.read(directory/'progress.json') if (directory/'progress.json').is_file() else {}
        controls = ow.read(directory/'controls.json') if (directory/'controls.json').is_file() else {}
        checks = controls.get('checks', {})
        batches.append(dict(batch=directory.name, skills=len(plan['skills']),
                            checked=bool(checks) and controls.get('plan') == qc.digest(plan)
                            and set(checks) == {s['skill'] for s in plan['skills']}
                            and all(c.get('cleanup', {}).get('removed') is True for c in checks.values()),
                            target=report.get('target'), later_handoffs=report.get('later_handoffs'),
                            by_domain=report.get('by_domain', {}), failures=report.get('failures', {}),
                            **{k: report.get(k, 0) for k in ('attempts', 'accepted', 'targets', 'student_steps', 'pending_reviews')}))
    return dict(running=ow.locked(base/'lock'), batches=batches)


def status(data):
    root = work(data)
    state = ow.read(root/'round.json') if (root/'round.json').exists() else {}
    waves = []
    for key, target in QUOTAS.items():
        paths = folders(data, key)
        attempts = accepted = rows = pending = inflight = masked = 0
        failures = Counter()
        blocked = []
        missing = {}
        busy = False
        for path in paths:
            busy |= ow.locked(path/'lock')
            inflight += sum(not (p/'event.json').is_file() for p in (path/'recording').glob('attempt-*'))
            if not (path/'progress.json').is_file():
                continue
            report = ow.read(path/'progress.json')
            if report.get('parent_accepted', accepted) != accepted:
                blocked.append('父批次变化')
            attempts += report['attempts']
            accepted += report['accepted']
            rows += report['rows']
            masked += report.get('masked_steps', report.get('masked_prefixes', 0))
            pending += report.get('pending_reviews', 0)
            failures.update(report.get('failures', {}))
            missing = report.get('missing', {})
            blocked.extend(report.get('paused', []))
            blocked.extend(report.get('exhausted', []))
        # Separate variants, never an extra quota. Keep unrelated parent gaps and blocks.
        gap = Path(data)/'ow-teacher-v5-gap03'/key
        if (gap/'plan.json').is_file():
            busy |= ow.locked(gap/'lock')
            inflight += sum(not (p/'event.json').is_file() for p in (gap/'recording').glob('attempt-*'))
            quota = ow.read(gap/'plan.json')['quota']
            if any(missing.get(k) != n for k, n in quota.items()):
                blocked.append('补录父批次变化')
            if (gap/'progress.json').is_file():
                report = ow.read(gap/'progress.json')
                attempts += report['attempts']
                accepted += report['accepted']
                rows += report['rows']
                pending += report.get('pending_reviews', 0)
                failures.update(report.get('failures', {}))
                missing = {k: n for k, n in missing.items() if k not in quota} | report['missing']
                blocked = [k for k in blocked if k not in quota]
                blocked.extend(report.get('paused', []))
                blocked.extend(report.get('exhausted', []))
        if accepted > target:
            blocked.append('超额')
        waves.append(dict(key=key, target=target, accepted=accepted, rows=rows, attempts=attempts,
                          running=busy, inflight=inflight, pending=pending, masked=masked, failures=dict(failures),
                          missing=missing, blocked=blocked, stopped=(paths[-1]/'STOP').exists()))
    running = ow.locked(root/'lock') or any(w['running'] for w in waves)
    return dict(version=VERSION, policy=POLICY, target=sum(QUOTAS.values()), waves=waves,
                adaptive=adaptive_status(root),
                accepted=sum(w['accepted'] for w in waves), rows=sum(w['rows'] for w in waves),
                running=running, paused=(root/'STOP').exists(),
                ready=all(w['accepted'] == w['target'] and not (w['pending'] or w['inflight'] or w['blocked']
                          or w['running'] or w['missing']) for w in waves),
                round=state or None, last_step=ow.read(root/'last-step.json') if (root/'last-step.json').exists() else None)


def pause(data):
    root = work(data)
    root.mkdir(parents=True, exist_ok=True)
    (root/'STOP').touch(exist_ok=True)
    # Only clear STOPs created by this round. Original operator and cleanup stops are not ours.
    for key in QUOTAS.keys() - {'pilot'}:
        path = folders(data, key)[-1]
        if path.exists():
            try:
                with (path/'STOP').open('x') as f:
                    f.write(POLICY)
            except FileExistsError:
                pass


def resume(data):
    for key in QUOTAS.keys() - {'pilot'}:
        stop = folders(data, key)[-1]/'STOP'
        if stop.is_file() and stop.read_text() == POLICY:
            stop.unlink()
    (work(data)/'STOP').unlink(missing_ok=True)


def verify_release(version, directory, *, image_root=None):
    """Registration and launcher both verify the approved bundle, not just its self-reported count."""
    import json
    from alvarezgui.policy_training import validate_rows
    directory = Path(directory)
    raw = (directory/'manifest.json').read_bytes()
    qc.require(version in (CONTROL, VERSION) and APPROVED.get(version) == qc.sha(raw), 'unapproved desktop memory release')
    manifest = json.loads(raw)
    qc.require(manifest['dataset_version'] == version and manifest['output_format'] == wm.DESKTOP_FORMAT
               and manifest['memory_profile'] == wm.PATCH and manifest['schema_version'] == 'desktop-sft-v1'
               and set(manifest['sha256']) == {'train.jsonl', 'qc.json', 'evidence.json'}, 'invalid memory manifest')
    data = {}
    for name, digest in manifest['sha256'].items():
        data[name] = (directory/name).read_bytes()
        qc.require(qc.sha(data[name]) == digest, 'changed memory release file: ' + name)
    report = json.loads(data['qc.json'])
    rows = list(map(json.loads, data['train.jsonl'].splitlines()))
    qc.require(report['complete'] and not report['preview'] and report['parent'] == PARENT
               and report['new_episodes'] == (100 if version == VERSION else 0)
               and report['replay_rows'] == 2484 and len(rows) == manifest['sample_count'] == report['rows'],
               'incomplete desktop memory release')
    validate_rows(rows, wm.DESKTOP_FORMAT, 'sft')
    seen = set()
    for row in rows:
        digest = row['image_sha256']
        rel = Path('images') / (digest + '.png')
        qc.require(Path(row['image']) == Path(image_root or directory)/rel, 'wrong memory image root')
        if digest not in seen:
            qc.require(qc.sha((directory/rel).read_bytes()) == digest, 'changed memory image')
            seen.add(digest)
    return rows
