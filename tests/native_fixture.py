"""Test-only adapter for generating controlled synthetic native decisions."""
from alvarezgui import native_tools as nt, transition as tr, working_memory as wm, tool_review as review
from alvarezgui.policy_output import parse_policy_output, policy_instruction
from alvarezgui.policy_training import check_memory_target


def prepare(row, fmt, synthetic_previous=False):
    if row['output_format'] != nt.VIEWS_FORMAT[fmt]:
        raise ValueError('wrong source action space')
    instruction = nt.goal(row['instruction'], fmt)
    prompt = policy_instruction(instruction, fmt, row['history'], memory=row['memory'], memory_profile=wm.PATCH,
                                allow_open_app=row.get('allow_open_app', False))
    new = dict(row, output_format=fmt, instruction=instruction, tool_revision=nt.REVISION,
               synthetic_previous=synthetic_previous, conversations=[dict(role='user', content=prompt)])
    target = nt.target(row)
    if synthetic_previous:
        tr.validate(target['transition'], first=True)
    if target['type'] in nt.TERMINAL:
        new['source_transition'] = target['transition']
        target['transition'] = dict(target['transition'], target={'role':'unknown','name':'unknown'},
                                    expected_effect='unknown')
    return new, target


def convert(row, fmt, tokenizer, *, synthetic_previous=False, annotation=None):
    new, target = prepare(row, fmt, synthetic_previous)
    return _complete(row, new, target, tokenizer, annotation)


def _complete(row, new, target, tokenizer, annotation):
    fmt = new['output_format']
    field = review.required_field(target)
    if field:
        key = review.evidence_key(new, target)
        value = (annotation or {}).get('value')
        review.validate_annotation(annotation, key, field, value)
        target[field] = value
        new['decision_annotation'] = annotation
    new['conversations'].append(nt.assistant(target))
    opts = dict(memory_profile=wm.PATCH, allow_open_app=row.get('allow_open_app', False))
    before = parse_policy_output(nt.completion(row), row['output_format'], **opts)
    after = parse_policy_output(nt.completion(new), fmt, **opts)
    if field:
        after.pop(field)
    if 'source_transition' in new:
        before['transition'] = target['transition']
    if after != before:
        raise ValueError(f"{row['id']}: native tool conversion changed the decision")
    check_memory_target(new, tokenizer)
    return new


def project(rows, fmt, tokenizer, annotations):
    launches = {(r['episode_id'], r['step_id']) for r in rows if r.get('source') == 'derived-open-app'}
    converted, pending = [], []
    available = dict(annotations)
    for row in rows:
        synthetic = (row['episode_id'], row['step_id']-1) in launches
        new, target = prepare(row, fmt, synthetic)
        field = review.required_field(target)
        annotation = None
        if field:
            key = review.evidence_key(new, target)
            if key not in available:
                # This is a local work index, not a teacher prompt or a fabricated SFT target.
                pending.append(dict(id=row['id'], episode_id=row['episode_id'], step_id=row['step_id'],
                                    request=key, field=field, tool='finish' if target['type']=='terminate' else target['type'],
                                    synthetic_previous=synthetic))
                continue
            annotation = available.pop(key)
        converted.append(_complete(row, new, target, tokenizer, annotation))
    if available:
        raise ValueError('unmatched decision annotations')
    if pending:
        for row in converted:
            row['pending_decisions'] = True  # travels with uploaded JSONL even without its manifest
    return converted, pending
