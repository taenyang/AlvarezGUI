"""OSWorld V2 selection, fail-closed export and independent training checks."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

from PIL import Image
import pytest

from alvarezgui import osworld_quality as qc
from alvarezgui.h800_launcher import H800Launcher
from alvarezgui.registry import RegistryStore, DatasetRequest
from scripts import quality_osworld_teacher as gate


def test_prefer_short_trajectories_diversify_ties_and_cap_rows():
    def candidate(name, seed, steps, path='tap', skill='invoice'):
        return dict(recording=name, seed=seed, steps=steps, path=(path,), skill=skill, domain='libreoffice_calc')
    pool = [candidate('long', 0, 16), candidate('short', 0, 8), candidate('same', 1, 9),
            candidate('diverse', 2, 9, 'hotkey'), candidate('over', 3, 29)]
    for items in [pool, list(reversed(pool))]:
        keep, reasons = qc.select(items, 2)
        assert [x['recording'] for x in keep] == ['short', 'diverse']
        assert reasons == {'long': 'same_seed', 'same': 'quota', 'over': 'over_budget'}
    kept, reasons = qc.select([candidate(str(i), i, 25) for i in range(5)], 5)
    assert len(kept) == 4 and reasons == {'4': 'row_cap'}
    assert qc.select([candidate('a', 0, 12, skill='priority-board')], 5)[1] == {'a': 'over_budget'}


@pytest.mark.parametrize('status,reason,category', [
    ('unavailable','unstable input','environment'), ('unavailable','teacher gateway','teacher_service'),
    ('unavailable','review unavailable','review_pending'), ('rejected','review: wrong','visual_rejection'),
    ('rejected','unsupported input','protocol'), ('rejected','terminal mismatch','teacher_outcome'),
    ('error','ValueError:teacher:101','pipeline_error')])
def test_failure_categories(status, reason, category):
    assert qc.classify_failure(dict(status=status, reason=reason)) == category


@pytest.fixture
def recording(tmp_path, monkeypatch):
    ot = gate.ot
    case = gate.batch.v2.Case('chrome', 'shipment', 0)
    cfg = SimpleNamespace(tasks_dir=None)
    monkeypatch.setattr(gate.batch.ow, 'instruction', lambda *a, **kw: 'reserved')
    plan = gate.batch.plan(cfg, gate.batch.V2)
    # Exercise the real frozen-plan fingerprint, including source and prompt hashes.
    qc.check_plan(plan)
    ot.save(tmp_path/'plan.json', plan)
    f = tmp_path/'recording'/('attempt-'+'a'*32)
    f.mkdir(parents=True)
    ot.save(f/'case.json', dict(domain=case.domain, skill=case.skill, seed=case.seed, goal=case.goal,
                                 budget=case.limit, model=ot.PRIMARY, sid='test'))
    ot.save(f/'cleanup.json', dict(removed=True, sid='test'))
    final = dict(success=True, total=1., metric='OSWorld exact_match', actual_sha256='a', expected_sha256='a')
    ot.save(f/'initial.json', dict(final, success=False, total=0., actual_sha256='b'))
    ot.save(f/'terminal.json', final)
    seq, labels = [], []
    for i, action in enumerate([dict(type='scroll', x=10, y=50, dy=3), dict(type='terminate', reason='done')]):
        image = f/f'{i:03d}.png'
        Image.new('RGB', (1920,1080), ('white','black')[i]).save(image)
        digest = qc.sha(image.read_bytes())
        seq.append(dict(step_id=i, image=str(image), action=action, teacher=ot.PRIMARY, done=bool(i),
                        reward=final if i else dict(success=False,total=0.), instruction=case.goal,
                        input_sha256=digest, execution_sha256=digest, memory={}, memory_update={},
                        thought='Observed.', raw=ot.compact(dict(thought='Observed.',memory={},**action))))
        labels.append(dict(id=i, label='keep', evidence='Visible progress.'))
    (f/'steps.jsonl').write_text(''.join(ot.compact(s)+'\n' for s in seq))
    evidence = ot.save_evidence(tmp_path/'visual-review', seq, [r['input_sha256'] for r in seq], labels)
    review = dict(reviewer=ot.REVIEWER, prompt_sha256=ot.digest(ot.REVIEW), evidence=evidence, steps=labels)
    ot.save(f/'review.json', review)
    event = dict(name=case.name, domain=case.domain, skill=case.skill, seed=0, steps=2, status='accepted',
                 teacher=ot.PRIMARY, folder=f.name, evidence=evidence,
                 fingerprint=ot.digest([[s['instruction'],s['input_sha256'],s['action']] for s in seq]))
    ot.save(f/'event.json', event)
    tok = SimpleNamespace(encode=lambda s, **kw: SimpleNamespace(ids=s.split()))
    return tmp_path, f, tok


def test_review_outage_resumes_only_review_and_caches(recording, monkeypatch):
    root, f, tok = recording
    event = gate.ot.read(f/'event.json')
    gate.ot.save(f/'event.json', dict(event, status='unavailable', reason='review unavailable'))
    _, records, report = gate.gather(root, tok)
    assert not records and report['pending_reviews'] == [f.name]
    review = Mock(side_effect=lambda root, folder, rows: gate.ot.save(folder/'review.json',gate.ot.read(f/'review.json')))
    monkeypatch.setattr(gate.ot, 'review', review)
    assert len(gate.gather(root, tok, retry=True)[1]) == 1
    assert len(gate.gather(root, tok)[1]) == 1
    review.assert_called_once()
    gate.ot.save(f/'event.json', dict(event, status='rejected', reason='review: wrong'))
    assert not gate.gather(root, tok, retry=True)[1]
    review.assert_called_once()


def test_incomplete_snapshot_not_eligible_for_registration_or_staging(recording):
    root, f, tok = recording
    dest = root/qc.VERSION
    with pytest.raises(ValueError, match='incomplete'):
        gate.assemble(root, dest, tok)
    assert not dest.exists()
    report = gate.assemble(root, dest, tok, preview=True)
    assert not report['complete'] and report['skill_buckets_by_role']['new_demo'] == {'basic':1, 'standard':1}
    assert len(qc.verify(dest, complete=False)) == 2
    req = DatasetRequest(dataset_version=qc.VERSION, schema_version='desktop-sft-v1', sample_count=2,
                         source=(dest/'train.jsonl').as_uri(), output_format=qc.FORMAT)
    with pytest.raises(ValueError, match='incomplete'):
        RegistryStore(None).register_dataset(req)
    launcher = SimpleNamespace(root=root, training_base=lambda run: root)
    run = dict(dataset_source=req.source, dataset_version=qc.VERSION, algorithm='sft', config=dict(output_format=qc.FORMAT))
    with pytest.raises(ValueError, match='incomplete'):
        H800Launcher.stage(launcher, run, root)
    assert not (root/'train.jsonl').exists()


@pytest.mark.parametrize('name', ['train.jsonl','holdout.jsonl','steps.jsonl','sampling.jsonl','evidence.json',
                                  'plan.json','qc.json','image'])
def test_modified_snapshot_rejected_even_after_rehash(recording, name):
    root, _, tok = recording
    dest = root/'preview'
    gate.assemble(root, dest, tok, preview=True)
    if name == 'image':
        next((dest/'images').glob('*.png')).write_bytes(b'changed')
    else:
        target = dest/name
        if name.endswith('jsonl'):
            rows = list(map(json.loads, target.read_text().splitlines()))
            if name == 'train.jsonl':
                rows[-1]['history'] = []
            elif name == 'steps.jsonl':
                rows[0]['thought'] = 'Different.'
            elif name == 'sampling.jsonl':
                rows[0]['weight'] = 2
            else:
                rows.pop()
            target.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        else:
            obj = gate.ot.read(target)
            if name == 'plan.json':
                obj['holdout_seed'] = 0
            elif name == 'qc.json':
                obj['complete'] = True
            else:
                next(iter(obj.values()))['audit']['steps'][0]['label'] = 'wrong'
            gate.ot.save(target, obj)
        manifest = gate.ot.read(dest/'manifest.json')
        manifest['sha256'][name] = qc.sha(target.read_bytes())
        gate.ot.save(dest/'manifest.json', manifest)
    with pytest.raises(ValueError):
        qc.verify(dest, complete=False)


def test_complete_gate_round_trip(recording, monkeypatch):
    # Small synthetic plan for the positive path; never lower production thresholds.
    root, _, tok = recording
    plan = gate.ot.read(root/'plan.json')
    plan['cases'] = [c for c in plan['cases'] if c['skill'] == 'shipment']
    plan['quota'] = 1
    gate.ot.save(root/'plan.json', plan)
    monkeypatch.setattr(qc, 'LIMITS', {'shipment': 18})
    monkeypatch.setattr(qc, 'PLAN_SHA', qc.digest(plan))
    dest = root/qc.VERSION
    preview = root/'all-preview'
    assert not gate.assemble(root, preview, tok, preview=True)['complete']
    with pytest.raises(ValueError, match='incomplete'):
        qc.verify(preview)
    report = gate.assemble(root, dest, tok)
    assert report['complete'] and len(report['added']) == 1
    assert len(qc.verify(dest)) == 2
    assert report['added'][0]['thought_rewrites'] == 0
    assert report['selection'] == 'raw-v1'


def test_refill_skips_passed_seeds_and_preserves_limits(recording):
    from scripts import refill_osworld_teacher as refill
    root, _, tok = recording
    plan = gate.ot.read(root/'plan.json')
    spec = refill.revision(plan)
    assert gate.ot.digest(spec) == qc.REFILL_SHA
    gate.ot.save(root/qc.REFILL/'plan.json', spec)
    assert gate.gather(root, tok)[2]['refill'] == spec
    passed = [dict(skill='invoice', seed=i, steps=10, status='accepted') for i in range(5)]
    passed.append(dict(skill='variance', seed=0, steps=10, status='accepted'))
    failures = [dict(skill='update-manifest',seed=0,status='rejected')]
    todo = {c.skill:(c.seed,m) for c,m in refill.choices(plan, passed, failures)}
    assert todo == {'update-manifest': (0,gate.ot.BACKUP), 'clean-roster': (0,gate.ot.PRIMARY),
                    'variance': (1,gate.ot.PRIMARY)}
    gate.ot.save(root/qc.REFILL/'plan.json', dict(spec, guidance='changed'))
    with pytest.raises(ValueError, match='unexpected refill'):
        gate.gather(root, tok)


def test_extension_split_quota_and_retry_budget(recording):
    from scripts import extend_osworld_teacher as ext
    root, _, tok = recording
    plan = gate.ot.read(root/'plan.json')
    spec = ext.revision(plan)
    extra = qc.extension_cases(plan, spec)
    assert len(extra) == 24 and {s for _, _, s in extra} == set(range(9, 17))
    with pytest.raises(ValueError):
        ext.Case('vs_code', 'clean-roster', plan['holdout_seed'])
    assert all(ext.Case(*key).goal == item['goal'] for key, item in extra.items())
    for key in extra:
        if key[1] == 'invoice':
            sheet = ext.Case(*key).workbook().active
            assert all(sheet[f'C{i}'].value > 0 and sheet[f'D{i}'].value is None for i in range(2, 6))
    accepted = [dict(skill=k, seed=i) for k, n in [('invoice', 2), ('clean-roster', 3), ('update-manifest', 5)]
                for i in range(n)]
    accepted.append(dict(skill='invoice', seed=9))
    events = [dict(skill='invoice', seed=s) for s in [9, 10, 10, 11]]
    assert [(c.skill, c.seed, m) for c, m in ext.choices(plan, spec, accepted, events)] == [
        ('invoice', 11, gate.ot.BACKUP), ('invoice', 12, gate.ot.PRIMARY),
        ('clean-roster', 9, gate.ot.PRIMARY), ('clean-roster', 10, gate.ot.PRIMARY)]
    gate.ot.save(root/qc.REFILL/'plan.json', ext.refill.revision(plan))
    gate.ot.save(root/qc.EXTENSION/'plan.json', spec)
    assert gate.gather(root, tok)[2]['extension'] == spec
    spec['cases'][0]['seed'] = plan['holdout_seed']
    gate.ot.save(root/qc.EXTENSION/'plan.json', spec)
    with pytest.raises(ValueError, match='unexpected extension plan'):
        gate.gather(root, tok)


def test_extension_requires_own_revision_and_approved_task(recording):
    from scripts import extend_osworld_teacher as ext
    root, folder, tok = recording
    plan = gate.ot.read(root/'plan.json')
    gate.ot.save(root/qc.REFILL/'plan.json', ext.refill.revision(plan))
    gate.ot.save(root/qc.EXTENSION/'plan.json', ext.revision(plan))
    dest = root/'preview'
    gate.assemble(root, dest, tok, preview=True)
    ep = json.loads((dest/'episodes.jsonl').read_bytes())
    ep['revision'] = qc.EXTENSION
    (dest/'episodes.jsonl').write_text(json.dumps(ep)+'\n')
    manifest = gate.ot.read(dest/'manifest.json')
    manifest['sha256']['episodes.jsonl'] = qc.sha((dest/'episodes.jsonl').read_bytes())
    gate.ot.save(dest/'manifest.json', manifest)
    with pytest.raises(ValueError, match='case, split'):
        qc.verify(dest, complete=False)
    event = gate.ot.read(folder/'event.json')
    gate.ot.save(folder/'event.json', dict(event, domain='libreoffice_calc', skill='invoice', seed=9))
    with pytest.raises(ValueError, match='attempt binding'):
        gate.gather(root, tok)


def test_merged_release_binds_manifest_rows_and_frames(recording, monkeypatch):
    root, _, tok = recording
    dest = root/qc.MERGED
    gate.assemble(root, dest, tok, preview=True)
    assert qc.guarded(qc.MERGED)
    req = DatasetRequest(dataset_version=qc.MERGED, schema_version='desktop-sft-v1', sample_count=2,
                         source=(dest/'train.jsonl').as_uri(), output_format=qc.FORMAT)
    with pytest.raises(ValueError, match='unapproved merged manifest'):
        RegistryStore(None).register_dataset(req)
    # Use the small fixture as a pinned test release instead of requiring production data.
    monkeypatch.setattr(qc, 'MERGED_MANIFEST', qc.sha((dest/'manifest.json').read_bytes()))
    assert len(qc.verify_release(qc.MERGED, dest)) == 2
    with pytest.raises(ValueError, match='image root'):
        qc.verify_release(qc.MERGED, dest, image_root=root)
    frame = next((dest/'images').glob('*.png'))
    frame.write_bytes(b'changed')
    with pytest.raises(ValueError, match='merged image checksum'):
        qc.verify_release(qc.MERGED, dest)
    (dest/'train.jsonl').write_text('')
    with pytest.raises(ValueError, match='checksum: train'):
        qc.verify_release(qc.MERGED, dest)


def test_v1_unaffected():
    assert not qc.guarded('osworld-teacher-clean-v1-49')
    assert not qc.guarded(None)
    assert qc.guarded(qc.VERSION)
