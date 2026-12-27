"""Bounded recovery decisions for standalone teacher collection, independent of model names."""
import json
import re
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class RecoveryPlan:
    seed: int | None
    reason: str
    refunded: int = 0


def next_attempt(history, seeds, *, quota, capture_version=None, max_failed=8,
                 attempts_per_seed=2, infra_limit=3, exhausted_limit=3):
    """Refund only stale frames for an explicitly repaired capture contract.

    The caller scopes history to one task. A new teacher method may authorize
    additional fresh seeds, never retry an exhausted teacher seed as a new one.
    """
    accepted = {r['seed'] for r in history if r['result'] == 'accepted'}
    if len(accepted) >= quota:
        return RecoveryPlan(None, 'complete')
    charged, infra = Counter(), Counter()
    refunded = 0
    for r in history:
        seed = r['seed']
        if seed in accepted or r['result'] == 'reserve':
            continue
        if r['result'] != 'infra':
            charged[seed] += 1
        elif (capture_version and r.get('end') == 'stale_frame'
              and r.get('capture_version') != capture_version):
            refunded += 1
        else:
            infra[seed] += 1
    if sum(n >= infra_limit for n in infra.values()) >= exhausted_limit:
        return RecoveryPlan(None, 'infra_exhausted', refunded)
    failed = sum(n >= attempts_per_seed for n in charged.values())
    for seed in seeds:
        if seed in accepted or charged[seed] >= attempts_per_seed or infra[seed] >= infra_limit:
            continue
        if failed >= max_failed and not charged[seed]:
            return RecoveryPlan(None, 'teacher_exhausted', refunded)
        return RecoveryPlan(seed, 'retry' if charged[seed] or infra[seed] else 'fresh', refunded)
    return RecoveryPlan(None, 'no_seed', refunded)


def repeated_rejection(history, *, minimum=3):
    """Detect the same ordered failure across distinct seeds, not repeated calls on one seed."""
    seen = set()
    signature = None
    for row in reversed(history):
        if row['result'] == 'infra':
            continue
        if row['result'] != 'quarantine' or not row.get('failure_signature'):
            break
        current = row['failure_signature']
        if signature is None:
            signature = current
        if current != signature:
            break
        seen.add(row['seed'])
        if len(seen) >= minimum:
            return signature
    return None


def failure_signature(verdict, rows):
    """No raw text, answers, coordinates or model-supplied evidence in retry metadata."""
    return [f"{s['step_id']}:{json.loads(s['conversations'][-1]['content'])['type']}:{label}"
            for s in rows if (label := verdict['labels'].get(str(s['step_id'])))
            and label not in ('keep', 'recovery')]


# Map audit evidence to a controlled vocabulary. Never put previous answers,
# screenshots, or untrusted reviewer instructions in a new teacher prompt.
METHODS = {
    'switch_app': 'Switch apps via Home and the app drawer. A partial Recents card may be another activity of the same app.',
    'keyboard': 'When complete results and the footer are visible, go Home directly; do not dismiss the keyboard just to recheck them.',
    'radio': 'Use Settings > Connected devices > Connection preferences > Bluetooth rather than a transient Quick Settings tile. Check the switch response.',
    'coverage': 'Track unchecked entries in memory. Inspect the requested field, not just titles. Avoid duplicate scans of unchanged lists.',
    'premature': 'Before termination check the requested change against visible evidence, without inventing confirmation.',
    'lost_state': 'Merge new findings with still-needed confirmed facts instead of overwriting an unfinished list.',
    'storage': 'Check the storage volume, exact folder and filename. Never substitute a similarly named file.',
}


def classify_evidence(steps):
    patterns = {
        'switch_app': r'\b(recents?|adjacent card|partial card|other app|wrong app|left card)\b',
        'keyboard': r'keyboard|dismissing it reveals|dialog footer',
        'radio': r'bluetooth|pairing|activation still',
        'coverage': r'unchecked|exhaustive|only (?:their )?titles|directions were|title.only|reverse (?:title )?scan',
        'premature': r'premature|unconfirmed|not confirm|unverified',
        'lost_state': r'overwrit|discards|loses|stale memory',
        'storage': r'breadcrumb|storage|volume',
    }
    return sorted({name for step in steps if step['label'] not in ('keep', 'recovery')
                   for name, pattern in patterns.items() if re.search(pattern, step['evidence'], re.I)})


def recovery_hint(history):
    """Only pass vetted guidance, never replay free-form audit output as instructions."""
    previous = next((x for x in reversed(history) if x['result'] != 'infra'), None)
    if not previous or previous['result'] == 'accepted':
        return ''
    if previous.get('end') == 'max_steps':
        return ('Plan the path backwards from the budget. Reserve time for the last save and termination. '
                'Avoid reopening an already confirmed screen. Do not declare success before completion.')
    methods = [METHODS[k] for k in previous.get('method_codes', ()) if k in METHODS]
    if methods:
        return ' '.join(methods[:3])
    advice = {
        'memory_error': 'Preserve verified dates, both times, cumulative counts and source details. Clear obsolete blockers.',
        'wrong': 'Confirm the target and field from the visible screen. Never select an unidentified Recents card.',
        'redundant': 'Skip repeated menu visits, unnecessary waits and duplicate verification.',
        'note_error': 'Distinguish facts seen now from earlier observations and from expected effects.',
        'uncertain': 'Choose a direct method with visible support for each step.',
    }
    return ' '.join(advice[k] for k in previous.get('issues', {}) if k in advice)
