"""Evaluation accounting must not need a live database or a model service."""
from pathlib import Path
import shutil
import subprocess
from unittest.mock import MagicMock

import pytest

from alvarezgui.console_store import ConsoleStore, _latest_attempts, summarize_trials


def step(*, invalid=False, checks=None, truncated=None, warnings=None):
    output = {'output_format': 'android-tool-v7', 'invalid': invalid}
    if checks is not None:
        output['v7_audit'] = dict(revision='audit-v2', checks=checks, truncated=truncated,
                                  warnings=warnings or [], rejection='test' if invalid else None)
    return {'model_output': output}


def trial(*steps, outcome='success', seed=0):
    return dict(outcome=outcome, task_type='android_world', app_image='task', seed=seed,
                policy_version='model', latencies_ms=[], reward_total=0, steps=len(steps),
                model_steps=len(steps), step_records=list(steps))


def test_count_recorded_and_legacy_rejections_once():
    old = trial(step(), outcome='invalid_output')  # Rejected reply not recorded.
    new = trial(step(), step(invalid=True), outcome='invalid_output', seed=1)
    for t in (old, new):
        s = summarize_trials([t])
        assert s['output_attempts'] == 2 and s['invalid_outputs'] == s['execution_rejections'] == 1
        assert s['format_rate'] == 0.5 and 'v7_audit' not in s
    assert summarize_trials([trial(outcome='invalid_output')])['format_rate'] == 0
    assert summarize_trials([trial()])['format_rate'] is None
    runtime = trial(dict(step(), reward={'invalid_action': True}), outcome='invalid_output')
    assert summarize_trials([runtime])['format_rate'] == 0


def test_partial_audits_and_nonblocking_decision_warning():
    warning = step(checks=dict(tool=True, arguments=True, decision=False, memory=True),
                   warnings=['observed_target_length'], truncated=False)
    bad = step(checks=dict(tool=False), invalid=True, truncated=True)
    no_memory_check = step(checks=dict(tool=True, arguments=False), invalid=True)
    end = step(checks=dict(tool=True, arguments=True, decision=True, memory=True, terminal=False), invalid=True)
    s = summarize_trials([trial(warning, bad, outcome='invalid_output'),
                          trial(no_memory_check, outcome='invalid_output', seed=1),
                          trial(step(), end, outcome='invalid_output', seed=2)])
    assert s['output_attempts'] == 5 and s['execution_rejections'] == 3 and s['format_rate'] == 2/5
    audit = s['v7_audit']
    assert audit['audited'] == 4
    assert audit['tool'] == dict(count=3, checked=4, rate=3/4)
    assert audit['arguments'] == dict(count=2, checked=3, rate=2/3)
    assert audit['decision'] == dict(count=1, checked=2, rate=0.5)
    assert audit['memory'] == dict(count=2, checked=2, rate=1)
    assert audit['terminal'] == dict(count=0, checked=1, rate=0)
    assert audit['truncated'] == dict(count=1, checked=2, rate=0.5)
    assert summarize_trials([trial(warning)])['format_rate'] == 1


def test_only_latest_scored_attempts_and_known_results_contribute():
    bad = step(invalid=True, checks=dict(tool=False), truncated=True)
    trials = [trial(bad, outcome='invalid_output'), trial(step(checks={'tool': True, 'decision': None}))]
    trials.extend(trial(bad, outcome=status, seed=i) for i, status in enumerate(
        ('running', 'queued', 'error', 'canceled'), start=1))
    s = summarize_trials(_latest_attempts(trials))
    assert s['scored'] == s['output_attempts'] == 1 and s['execution_rejections'] == 0
    assert s['v7_audit']['tool']['rate'] == 1
    for name in ('arguments', 'decision', 'memory', 'terminal', 'truncated'):
        assert s['v7_audit'][name] == dict(count=0, checked=0, rate=None)


def test_console_detail_aggregates_before_discarding_raw_steps():
    conn = MagicMock()
    spec = dict(task_type='android_world', app_image='task')
    conn.execute.return_value.fetchone.return_value = dict(model_versions=['m'], task_set=[spec])
    conn.execute.return_value.fetchall.side_effect = [
        [dict(**spec, task_id='t', episode_id='e', policy_version='m', seed=0, status='FAILED',
              runtime_backend='firecracker', actual_runtime_backend='firecracker',
              result={'error': 'model service returned HTTP 422: invalid android-tool-v7 output'})],
        [dict(step(invalid=True, checks={'tool': False}), episode_id='e', step_id=0)],
    ]
    ev = ConsoleStore(conn).get_evaluation('eval')
    summary = ev['summary'][0]
    assert summary['v7_audit']['tool']['rate'] == 0 and summary['format_rate'] == 0
    assert summary['tasks'][0]['v7_audit'] == summary['v7_audit']
    assert not {'step_records', '_output_counts'} & ev['trials'][0].keys()


@pytest.mark.skipif(not shutil.which('node'), reason='Node required for console checks')
def test_console_displays_only_measured_audits():
    app = (Path(__file__).parents[1] / 'src/alvarezgui/console/app.js').read_text()
    script = app[app.index('function outputRate('):app.index('function evalSummary(')] + '''
const assert = require('node:assert/strict');
const fmt = {num:n=>String(n)}, h = (...items)=>items;
let columns;
const table = cols=>{columns=cols;};
assert.equal(v7AuditTable({summary:[{model_version:'old'}]}), null);
const row = {output_attempts:4,v7_audit:{revision:'audit-v2',audited:3,tool:{count:2,checked:2},
  truncated:{count:0,checked:1}}};
v7AuditTable({summary:[row]});
const values = columns.slice(1).map(col=>col.render(row));
assert.deepEqual(values, ['75%（3/4）','100%（2/2）','–','–','–','–','0%（0/1）']);
'''
    subprocess.run(['node', '-e', script], check=True)
