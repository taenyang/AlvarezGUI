"""Synthetic frames only; never contact the visual gateway."""
import json
from dataclasses import replace
from types import SimpleNamespace

from PIL import Image
import pytest

from scripts import build_v6_dataset as build


class Tokens:
    def encode(self, text, **kwargs):
        return SimpleNamespace(ids=text.split())


def episode(directory, eid='episode', *, android=False, hole=False):
    history, memory = [], {}
    actions = [dict(thought='Open.', type='open_app', app_name='Calendar') if android else
               dict(thought='Calc is open. Click the menu.', type='tap', x=33, y=77),
               dict(thought='Enter data.', type='text', text='area'),
               dict(thought='Select.', type='tap', x=128, y=122),
               dict(thought='Finish.', type='terminate', reason='done')]
    for i, action in enumerate(actions):
        image = directory / f'{eid}-{i}.png'
        Image.new('RGB', (24, 36), (i, 0, 0)).save(image)
        checksum = build.sha(image.read_bytes())
        patch = {'progress': 'visible step'} if i == 1 else {}
        row = dict(id=f'{eid}:{i}', episode_id=eid, group_id='example', step_id=i, instruction='Goal',
                   history=history, history_steps=16, thought=action['thought'], memory=memory, done=i==3,
                   memory_profile=build.wm.PATCH, reward={'total': float(i==3)}, allow_open_app=android,
                   app_image='android_world:AudioRecorderRecordAudio:218' if android else 'osworld_train:chrome/example/0')
        yield build.Step(eid, i, image, checksum, action, patch, None if i == 1 and hole else row)
        history = history + [action]
        memory = {**memory, **patch}


@pytest.mark.parametrize('android', [False, True])
def test_causal_history_with_hidden_step_resets_per_episode(tmp_path, android):
    first = list(episode(tmp_path, 'a', android=android, hole=True))
    second = list(episode(tmp_path, 'b', android=android))
    fmt = build.tr.ANDROID if android else build.tr.DESKTOP
    rows = build.convert(first+second, fmt, Tokens())
    assert [row['id'] for row in rows] == ['a:0','a:2','a:3','b:0','b:1','b:2','b:3']
    assert rows[1]['history_images'] == [str(x.image) for x in first[:2]]
    assert rows[2]['history_image_sha256'] == [x.checksum for x in first[1:3]]
    assert rows[1]['memory'] == first[1].patch and 'transition' not in rows[1]['history'][1]
    assert rows[3]['history'] == rows[3]['history_images'] == []
    assert rows[0]['transition_annotation']['source'] == 'weak-preview'
    assert all('memory' not in x for row in rows for x in row['history'])
    for row in rows:
        current = json.loads(row['conversations'][-1]['content'])
        assert list(current)[:3] == ['thought','memory','type'] and list(current)[-1] == 'transition'
        assert current['transition']['previous_outcome'] == 'unknown'
        assert row['visual_views'] == build.tr.VIEWS
        assert all('foreground' not in item for item in row['history'])
    build.tr.verify_hashes(rows)


def test_cache_uses_current_and_earlier_only_and_checks_payload(tmp_path):
    calls = []
    steps = list(episode(tmp_path))
    def fake(context, frames):
        calls.append([f.getpixel((0,0))[0] for f in frames])
        assert set(context) == {'current','previous','unknown_previous'}
        assert 'reward' not in str(context) and 'episode_id' not in str(context)
        return build.Strategy().primary, build.weak_label('', context['current'])
    def run(seq, limit=None):
        return build.convert(seq, build.tr.DESKTOP, Tokens(), cache=tmp_path/'cache', call=fake, limit=limit)
    assert len(run(steps)) == 4
    assert calls == [[0],[0,1],[0,1,2],[1,2,3]]
    assert len(run(steps)) == 4 and len(calls) == 4
    steps[3].image.unlink()
    assert len(run(steps, 2)) == 2 and len(calls) == 4
    changed = replace(steps[0], image=steps[2].image, checksum=steps[2].checksum)
    assert len(run([changed, steps[1]], 2)) == 2 and len(calls) == 6
    for f in (tmp_path/'cache').glob('*.json'):
        entry = json.loads(f.read_bytes())
        entry['value']['app'] = 'Tampered'
        f.write_text(json.dumps(entry))
    with pytest.raises(ValueError, match='cache'):
        run(steps, 1)


def test_open_app_synthetic_boundary_not_ground_truth(tmp_path):
    def fake(context, frames):
        label = build.weak_label('', context['current'])
        if context['previous']:
            label['previous_outcome'] = 'success'
        return build.Strategy().primary, label
    with pytest.raises(ValueError, match='previous action'):
        build.convert(episode(tmp_path, android=True), build.tr.ANDROID, Tokens(), cache=tmp_path/'cache', call=fake)


def test_reject_missing_context_wrong_hash_and_discontinuous_memory(tmp_path):
    seq = list(episode(tmp_path, hole=True))
    def run(steps):
        build.convert(steps, build.tr.DESKTOP, Tokens())
    with pytest.raises(ValueError, match='step'):
        run([seq[0], *seq[2:]])
    with pytest.raises(ValueError, match='unfinished'):
        run(seq[:-1])
    with pytest.raises(ValueError, match='memory'):
        run([*seq[:2],replace(seq[2],row=dict(seq[2].row,memory={})),seq[3]])
    seq[1].image.write_bytes(b'changed history image')
    with pytest.raises(ValueError, match='source frame'):
        run(seq)


def test_review_gate_rejects_weak_changed_and_negative_labels(tmp_path):
    from alvarezgui.rsi_policy import POLICY
    steps = list(episode(tmp_path))
    with pytest.raises(ValueError, match='reviewed'):
        build.tr.require_reviewed(build.convert(steps, build.tr.DESKTOP, Tokens()))
    def fake(context, frames):
        return build.Strategy().primary, build.weak_label('', context['current'])
    def approve(context, frames, label):
        return dict(model=POLICY['visual_review']['teacher'], prompt=build.digest(build.AUDIT), keep=True)
    def reject(context, frames, label):
        return dict(approve(context,frames,label),keep=False)
    with pytest.raises(ValueError, match='independent visual review'):
        build.convert(steps, build.tr.DESKTOP, Tokens(), cache=tmp_path/'bad', call=fake, review=reject)
    rows = build.convert(steps, build.tr.DESKTOP, Tokens(), cache=tmp_path/'good', call=fake, review=approve)
    build.tr.require_reviewed(rows)
    answer = rows[0]['conversations'][-1]
    value = json.loads(answer['content'])
    value['transition']['app'] = 'forged'
    answer['content'] = build.compact(value)
    with pytest.raises(ValueError, match='changed'):
        build.tr.require_reviewed(rows)


def test_pinned_and_masked_lineage_fail_closed(tmp_path):
    (tmp_path/'manifest.json').write_text('{}')
    with pytest.raises(ValueError, match='checksum'):
        build.source_rows(tmp_path, 'f'*64, 'train.jsonl')
    with pytest.raises(ValueError, match='prefix'):
        build.desktop_prefixes(tmp_path, {'e': {'review':'f'*64, 'context_steps':1}})
