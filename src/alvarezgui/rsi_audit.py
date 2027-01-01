"""V7 RSI evidence contract. Only finite skill codes can cross into recording guidance."""
from __future__ import annotations

from collections import Counter

from alvarezgui import native_tools as nt
from alvarezgui.v7_audit import REVISION
from alvarezgui.tool_review import digest as fingerprint

# These are practice objectives, not claims about why the evaluator gave a particular grade.
METHODS = {
    'tool': 'Choose one available tool matching the visible operation. Make exactly one complete call.',
    'arguments': 'Check required parameters, types, control bounds and the direction of any drag before acting.',
    'decision': 'Describe only visible state. Distinguish what changed from what the next action should do.',
    'memory': 'Remember verified cross-screen values, patch only changed slots and remove stale facts.',
    'terminal': 'Verify each goal condition from evidence. Clear completed plans before finishing; answer only from evidence.',
    'truncation': 'Keep labels and notes concise. Reserve enough space to complete the tool call and its parameters.',
    'budget': 'Work within the output budget. Avoid copying unnecessary screen text into the decision.',
    'runtime': 'Use only controls supported by the current app and environment. Inspect the visible state before acting.',
    'grounding': 'Locate the intended control, confirm focus and aim inside its visible bounds before acting.',
    'observation': 'Inspect the current app and stable visible changes before inferring the previous action outcome.',
    'planning': 'Track the current subgoal and remaining conditions. Retire a subgoal only after confirming progress.',
    'recovery': 'Only after a real failed attempt, identify the visible symptom and change strategy. Never introduce a slip.',
    'completion': 'Verify the resulting state against every requirement; do not infer success from an action alone.',
    'feasibility': 'Distinguish a missing prerequisite from an unfamiliar UI. Require visible evidence before declaring a blocker.',
    'long_workflow': 'Sequence dependent actions, keep track across screens and leave time for final verification.',
}
CHECKS = {'tool', 'arguments', 'decision', 'memory', 'terminal'}
REJECTIONS = CHECKS | {'runtime', 'budget'}
WARNINGS = {'app_too_long', 'observed_target_too_long', 'target_name_too_long',
            'expected_effect_too_long', 'thought_too_long'}


def guidance(focus):
    """No model-generated free text, trial values, frame contents or evaluation IDs here."""
    if not isinstance(focus, (list, tuple)) or not focus or any(not isinstance(k, str) or k not in METHODS for k in focus):
        raise ValueError('unknown V7 practice objective')
    return '\n'.join('- ' + METHODS[k] for k in dict.fromkeys(focus))


def validate_step(audit, invalid, terminal):
    if not isinstance(audit, dict) or audit.get('revision') != REVISION:
        raise ValueError('需要完整 audit-v2 步骤证据，不能混用旧版评测')
    checks, warnings, reason = audit.get('checks'), audit.get('warnings'), audit.get('rejection')
    if (not isinstance(checks, dict) or not checks or checks.keys() - CHECKS
            or any(type(v) is not bool for v in checks.values())
            or not isinstance(warnings, list) or any(not isinstance(w, str) or w not in WARNINGS for w in warnings)
            or 'rejection' not in audit or 'truncated' not in audit
            or (audit['truncated'] is not None and type(audit['truncated']) is not bool)
            or type(invalid) is not bool or invalid != (reason is not None)):
        raise ValueError('malformed audit-v2 evidence')
    if reason is not None:
        if not isinstance(reason, str) or reason not in REJECTIONS or (reason in CHECKS and checks.get(reason) is not False):
            raise ValueError('inconsistent audit-v2 rejection')
        if reason in CHECKS:
            if reason != 'tool' and checks.get('tool') is not True:
                raise ValueError('missing audit-v2 tool validation')
            if any(not passed and name != reason and not (name == 'decision' and warnings)
                   for name, passed in checks.items()):
                raise ValueError('conflicting audit-v2 rejection stages')
            return
    expected = dict(tool=True, arguments=True, decision=not warnings, memory=True)
    if reason == 'budget':  # Synthetic terminate marker, not necessarily a finish proposal.
        terminal = 'terminal' in checks
    if terminal:
        expected['terminal'] = True
    if checks != expected:
        raise ValueError('incomplete audit-v2 accepted decision')


def evidence(connection, eval_id, fmt, versions):
    """Verify every recorded attempt on both arms, including prefixes of infrastructure retries.

    Keep only non-sensitive signals. A no-step infrastructure failure is not a model output;
    selecting a scored episode without steps is rejected by `selected`.
    """
    rows = connection.execute('''
        SELECT t.policy_version, t.current_step, e.episode_id, s.step_id, s.action->>'type' AS action,
               s.model_output->>'output_format' AS fmt, s.model_output->>'model_version' AS version,
               s.model_output->'v7_audit' AS audit, s.model_output->'invalid' AS invalid,
               coalesce(e.result ? 'final_reward', false) AS graded,
               s.model_output->'recovery'->>'failure' AS failure,
               s.model_output->'transition'->>'previous_outcome' AS outcome,
               s.model_output->'memory_after' ?| array['subgoal','remaining'] AS unfinished
          FROM tasks t JOIN episodes e USING(task_id) LEFT JOIN steps s USING(episode_id)
         WHERE t.eval_id=%s ORDER BY e.episode_id,s.step_id
    ''', (eval_id,)).fetchall()
    episodes, arms = {}, set()
    for r in rows:
        if r['step_id'] is None:
            if r['current_step'] or r.get('graded'):
                raise ValueError('missing audit-v2 steps')
            continue
        eid, version = r['episode_id'], r['version']
        if not eid or version not in versions or r['policy_version'] != version or r['fmt'] != fmt:
            raise ValueError('audit-v2 model or protocol mismatch')
        arms.add(version)
        info = episodes.setdefault(eid, dict(steps=0, expected=r['current_step'], version=version,
                                             warnings=0, truncated=0, rejection=None, signals=Counter()))
        if info['steps'] != r['step_id'] or info['rejection']:
            raise ValueError('non-contiguous audit-v2 evidence')
        audit = r['audit']
        validate_step(audit, False if r['invalid'] is None else r['invalid'], r['action'] in nt.TERMINAL)
        info['steps'] += 1
        info['warnings'] += bool(audit['warnings'])
        info['truncated'] += audit['truncated'] is True
        info['rejection'] = audit['rejection']
        info['last_truncated'] = audit['truncated'] is True
        info['unfinished'] = bool(r['unfinished'])
        if r['failure'] == 'wrong_target':
            info['signals']['grounding'] += 1
        if r['outcome'] == 'unexpected':
            info['signals']['observation'] += 1
        if r['failure']:
            info['signals']['recovery'] += 1
    if arms != set(versions) or any(v['steps'] != v['expected'] for v in episodes.values()):
        raise ValueError('audit-v2 coverage incomplete')
    return episodes


def selected(episodes, row):
    info = episodes.get(row['episode_id'])
    if (not info or info['version'] != row['version'] or
            bool(info['rejection']) != (row['state'] == 'invalid_output')):
        raise ValueError('scored trial lacks consistent audit-v2 evidence')
    return info


def focus(row):
    """One primary practice target per failed trial. Never count verbosity alone as failure."""
    if row['state'] in ('ok', 'infra'):
        return None
    info = row['audit']
    if info['rejection']:
        return 'truncation' if info['last_truncated'] else info['rejection']
    if row.get('official_infeasible') or row['state'] == 'false_infeasible':
        return 'feasibility'
    if row.get('max_stuck', 0) >= 3 or row.get('max_pair_visits', 0) >= 5:
        return 'recovery'
    for skill in ('grounding', 'observation', 'recovery'):
        if info['signals'].get(skill):
            return skill
    if row['state'] == 'timeout':
        return 'planning' if info['unfinished'] else 'long_workflow'
    return 'completion'


def ranked(counts):
    return sorted((k for k in counts if counts[k]), key=lambda k: (-counts[k], k))


def summary(rows):
    usable = [r for r in rows if r['state'] != 'infra' and r.get('evidence', True)]
    rejected = Counter(r['audit']['rejection'] for r in usable if r['audit']['rejection'])
    return dict(revision=REVISION, trials=len(usable), steps=sum(r['audit']['steps'] for r in usable),
                warnings=sum(r['audit']['warnings'] for r in usable),
                truncated=sum(r['audit']['truncated'] for r in usable), rejections=dict(rejected),
                needs=dict(Counter(k for r in usable if (k := focus(r)))))
