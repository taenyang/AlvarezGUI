"""V7 evidence binding. Never promote a V6 visual review to a review of new decisions."""
from hashlib import sha256
import json

from alvarezgui import native_tools as nt, transition as tr


def required_field(target):
    if target['type'] in nt.TERMINAL:
        return 'verification'
    if target['transition']['previous_outcome'] in nt.FAIL_OUTCOMES:
        return 'recovery'
    return None


def digest(obj):
    return sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()).hexdigest()


def evidence_key(row, target):
    # Portable across publication paths. Never pass rewards or later frames to a labeler.
    base = {k: row[k] for k in ('episode_id', 'step_id', 'image_sha256', 'history_image_sha256',
                                 'history', 'memory', 'instruction', 'output_format')}
    return digest([nt.REVISION, base, row.get('source'), row.get('synthetic_previous', False),
                   row.get('allow_open_app', False), {k:v for k,v in target.items() if k not in nt.EXTRA}])


def validate_annotation(annotation, key, field, value):
    if not isinstance(annotation, dict):
        raise ValueError('missing reviewed V7 decision annotation')
    review = annotation.get('review')
    if (annotation.get('request') != key or annotation.get('field') != field or not annotation.get('model')
            or annotation.get('value') != value or not isinstance(review, dict) or review.get('keep') is not True
            or not review.get('model') or not review.get('prompt')
            or annotation.get('checksum') != digest([key, annotation['model'], field, value, review])):
        raise ValueError('invalid or changed V7 decision annotation')


def _visual_row(row, target):
    # Keep the old annotation jobs and checksum algorithm byte-stable. The terminal intent
    # is deliberately absent on the wire; retain its original value ONLY in provenance.
    fields = target['transition']
    if target['type'] in nt.TERMINAL and 'source_transition' in row:
        original = tr.validate(row['source_transition'])
        if any(original[k] != fields[k] for k in ('app', 'previous_outcome', 'observed_target')):
            raise ValueError('terminal observation differs from visual annotation')
        fields = original
    return {**row, 'conversations': [{'content': json.dumps({'transition': fields})}]}


def check_row(row):
    if row['output_format'] not in nt.SPACES:
        return tr.check_row(row)
    target = nt.target(row)
    if row.get('tool_revision') != nt.REVISION or row.get('done') is not (target['type'] in nt.TERMINAL):
        raise ValueError('wrong V7 decision revision or terminal status')
    synthetic = row.get('synthetic_previous', False)
    if row.get('source') == 'derived-open-app' and target['type'] != 'open_app':
        raise ValueError('synthetic launch source requires open_app')
    follows_launch = bool(row['history'] and row['history'][-1]['type'] == 'open_app')
    if (type(synthetic) is not bool or (synthetic and not follows_launch)
            or (follows_launch and row.get('source') == 'v4-patch-recontextualized' and not synthetic)):
        raise ValueError('inconsistent synthetic launch provenance')
    if synthetic:
        tr.validate(target['transition'], first=True)
    tr.check_row(_visual_row(row, target))
    field = required_field(target)
    if field:
        validate_annotation(row.get('decision_annotation'), evidence_key(row, target), field, target[field])
    elif 'decision_annotation' in row:
        raise ValueError('unexpected V7 decision annotation')


def require_reviewed(rows):
    episodes, terminals = set(), set()
    for row in rows:
        if row.get('output_format') not in nt.SPACES:
            tr.require_reviewed([row])
            continue
        if row.get('pending_decisions'):
            raise ValueError('incomplete V7 preview: decisions still need review')
        episodes.add(row['episode_id'])
        if row['done']:
            if row['episode_id'] in terminals:
                raise ValueError('multiple V7 terminal decisions')
            terminals.add(row['episode_id'])
        check_row(row)
        tr.require_reviewed([_visual_row(row, nt.target(row))])
    if episodes != terminals:
        raise ValueError('V7 requires one reviewed terminal decision per episode')
