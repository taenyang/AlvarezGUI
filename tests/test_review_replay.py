from pathlib import Path
import sys
from unittest.mock import patch

with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1] / 'scripts'), *sys.path]):
    from scripts.review_replay import inspect_steps, review_page, route_key, triage


def step(i, action, *, target=True, changed=True):
    return dict(step_id=i, step_uid=f'ep:{i}', actor='teacher', decision=dict(action=action, thought='Tap save'),
                outcome=dict(screen_changed=changed), observation=dict(path='some frame.png'),
                supervision=dict(eligible=target, kind='demonstration' if target else 'mistake'))


def test_step_flags_respect_executed_history_and_skipped_targets(tmp_path):
    tap = dict(type='tap', x=321, y=312)
    steps = [step(0, tap), step(1, dict(type='back'), target=False), step(2, tap, changed=False),
             step(3, tap), step(4, dict(type='wait'), changed=False)]
    rows = inspect_steps(steps, 'MarkorMergeNotes', tmp_path)
    assert not rows[1]['target'] and not rows[1]['flags']
    assert 'after_mistake' in rows[2]['skills']
    assert rows[2]['flags'] == ['no_visual_change']
    assert not rows[4]['flags']
    steps[4] = step(4, tap)
    rows = inspect_steps(steps, 'MarkorMergeNotes', tmp_path)
    assert [s['step_id'] for s in rows if 'repeated_action' in s['flags']] == [2, 3, 4]


def test_route_grouping_does_not_merge_tasks_or_remove_episodes(tmp_path):
    steps = [step(0, {'type': 'text', 'text': '<script>'})]
    key = route_key('task', steps)
    assert key == route_key('task', [step(0, {'type': 'text', 'text': 'other'})])
    assert key != route_key('other', steps)
    records = {str(i): dict(task='task', episode_id=str(i), targets=1, executed=1, budget=3,
                            prior_status='review', prior_alerts=[], route=key, slack=2 if i < 2 else 0,
                            exclusion='excluded' if i == 3 else None, replayable=i != 3) for i in range(4)}
    details = {eid: inspect_steps(steps, 'task', tmp_path) for eid in records}
    stats = triage(records, details)
    assert stats['targets'] == 3 and stats['repeated_routes'] == 1
    assert stats['prior_review'] == {'B': 2, 'C': 1, 'D': 1}
    assert records['0']['route_count_in_pool'] == 3
    page = ''.join(review_page(tmp_path, records, details))
    assert '<script>' not in page and '&lt;script&gt;' in page and 'some%20frame.png' in page
