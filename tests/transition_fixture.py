"""Synthetic transition fixture for validating native history, provenance and loss masks."""
from __future__ import annotations
from dataclasses import dataclass
import io, json, os, re, tempfile
from pathlib import Path
from PIL import Image
from alvarezgui import transition as tr, working_memory as wm
from alvarezgui.osworld_quality import require
from alvarezgui.policy_output import policy_instruction
from alvarezgui.policy_training import check_memory_target, validate_rows
from alvarezgui.rsi_strategy import Strategy
from scripts.native_recording import compact, sha, digest, checked, unique

PROMPT = 'test observation'
AUDIT = 'test review'

@dataclass(frozen=True)
class Step:
    episode: str
    index: int
    image: Path
    checksum: str
    action: dict  # executed action plus optional note, never the grader result or teacher patch
    patch: dict
    row: dict | None  # None only for source history, never supervised


def weak_label(note, action):
    """Text-only smoke test, never a factual observation of the result or a release label."""
    text = note if isinstance(note, str) else ''
    current = re.match(r'^(?:The )?(Calc|Impress|Writer|Chrome|GIMP|VLC|Markor|Settings|Clock|Calendar|Files|Contacts)\b'
                       r' (?:is open|shows|displays|has opened|is visible)\b', text, re.I)
    role = re.search(r'\b('+'|'.join(re.escape(r) for r in tr.ROLES if r!='unknown')+r')\b', text, re.I)
    effect = {'tap':'Control responds', 'double_click':'Item activates',
              'right_click':'A context menu appears.', 'text':'The entered text appears.',
              'swipe':'The selected area changes.', 'scroll':'The visible region scrolls.',
              'open_app':'The requested application appears.', 'home':'The home screen appears.',
              'back':'The previous view appears.'}.get(action['type'], 'unknown')
    return dict(app=current[1] if current else 'unknown', target=dict(role=role[1].lower() if role else 'unknown',
                name='unknown'), expected_effect=effect, previous_outcome='unknown', observed_target='unknown')



def annotate(cache, context, frames, call=None, review=None):
    key = digest(dict(prompt=PROMPT, audit=AUDIT if review else None, context=context, images=[s.checksum for s in frames],
                      teachers=[Strategy().primary, Strategy().fallback]))
    path = cache/(key+'.json')
    if path.is_file():
        entry = json.loads(path.read_bytes(), object_pairs_hook=unique)
        require(entry['request'] == key and entry['checksum'] == digest([key, entry['model'], entry['value'], entry.get('review')]),
                'changed annotation cache')
    else:
        images = []
        for s in frames:
            with Image.open(io.BytesIO(checked(s.image, s.checksum)), formats=['PNG']) as im:
                images.append(im.convert('RGB'))
        model, value = call(context, images)
        tr.validate(value, first=context['unknown_previous'])
        verdict = review(context, frames, value) if review else None
        entry = dict(request=key, model=model, value=value, review=verdict,
                     checksum=digest([key, model, value, verdict]))
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=cache, mode='w', delete=False) as tmp:
            tmp.write(compact(entry))
        os.replace(tmp.name, path)
    require(entry['model'] in (Strategy().primary, Strategy().fallback), 'unknown annotator')
    if review:
        from alvarezgui.rsi_policy import POLICY
        require(entry.get('review') == dict(model=POLICY['visual_review']['teacher'], prompt=digest(AUDIT), keep=True),
                'rejected or missing independent visual review: ' + key)
    return tr.validate(entry['value'], first=context['unknown_previous']), entry


def convert(steps, fmt, tokenizer, *, limit=None, cache=None, call=None, review=None):
    """Never obtain the next frame until the current annotation and target are complete."""
    results, seen, hashes = [], set(), {}
    previous, history, frames, memory = None, [], [], {}
    done = True
    for step in steps:
        if step.episode != previous:
            require(done and step.episode not in seen, 'fragmented or unfinished episode')
            previous, history, frames, memory, index, done = step.episode, [], [], {}, 0, False
            seen.add(previous)
        require(not done and step.index == index, 'missing, reordered or duplicate step')
        require(step.image.is_absolute(), 'relative source frame')
        if step.image not in hashes:
            hashes[step.image] = sha(step.image.read_bytes())
        require(hashes[step.image] == step.checksum, 'wrong source frame')
        row = step.row
        action = step.action
        if row is not None:
            raw_history = [{k:v for k,v in a.items() if k!='transition'} for a in history]
            require(row['episode_id'] == previous and row['step_id'] == index and row['history'] == raw_history
                    and row['memory'] == memory and row['memory_profile'] == wm.PATCH
                    and row['history_steps'] == wm.WINDOW, 'non-causal history or memory')
            require(not any(k in action for k in ('memory', 'memory_update', 'transition', 'foreground')),
                    'unexpected history metadata')
            first = not index or history[-1].get('type') == 'open_app'
            context = dict(current=action, previous=history[-tr.FRAMES:], unknown_previous=first)
            if cache is not None:
                label, entry = annotate(cache, context, [*frames,step], call, review)
                provenance = dict(source='teacher', request=entry['request'], model=entry['model'],
                                  review=entry['review'], checksum=entry['checksum'])
            else:
                label = tr.validate(weak_label(action.get('thought'), action), first=first)
                provenance = dict(source='weak-preview')
            action = dict(action, transition=label)
            reply = dict(thought=action['thought'], memory=step.patch,
                         **{k:v for k,v in action.items() if k!='thought'})
            prompt = policy_instruction(row['instruction'], fmt, history, memory=memory,
                                        memory_profile=wm.PATCH, allow_open_app=row.get('allow_open_app', False))
            output = dict(row, output_format=fmt, visual_views=tr.VIEWS, image=str(step.image),
                          image_sha256=step.checksum, history=history,
                          history_images=[str(x.image) for x in frames],
                          history_image_sha256=[x.checksum for x in frames],
                          transition_annotation=provenance,
                          conversations=[dict(role='user', content=prompt),dict(role='assistant',content=compact(reply))])
            check_memory_target(output, tokenizer)
            results.append(output)
            done = row['done']
            if limit and len(results) == limit:
                break
        history = (history+[action])[-wm.WINDOW:]
        frames = (frames+[step])[-tr.FRAMES:]
        memory = wm.apply(memory, wm.decode_update(memory, step.patch, wm.PATCH), profile=wm.PATCH)
        index += 1
    else:
        require(done, 'last episode unfinished')
    require(results, 'empty dataset')
    validate_rows(results, fmt, 'sft')
    return results
