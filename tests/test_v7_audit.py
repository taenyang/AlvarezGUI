"""Evaluation-only verbosity warnings and hard V7 rejection boundaries."""
import io
import json
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError

import pytest

from alvarezgui import native_tools as nt, working_memory as wm
from alvarezgui.model import InferenceRequest, InferenceResponse, InvalidActionOutputError
from alvarezgui.model_http import HttpModelService
from alvarezgui.model_service import parse_served_action
from alvarezgui.policy_output import policy_instruction
from alvarezgui.v7_audit import DecisionAudit
from tests.test_native_tools import turn, terminal
from tests.test_v6_consumer import step, store_with, worker_for


def request(fmt, memory=None):
    return InferenceRequest(request_id='a', model_version='student', image_uri='fake://test',
                            instruction='Save file', action_space=nt.SPACES[fmt], memory=memory or {})


def serve(raw, audit, fmt=nt.ANDROID, *, memory=None, limit=1, evaluation=True):
    tokens = SimpleNamespace(encode=lambda text, **kwargs: [1] * (limit if text == raw else 1))
    return parse_served_action(raw, fmt, request(fmt, memory), wm.PATCH, tokens,
                               evaluation=evaluation, audit=audit)[0]


@pytest.mark.parametrize('fmt', nt.SPACES)
def test_length_is_warning_only_across_service_worker_history_and_next_prompt(fmt):
    raw = nt.render(turn(x=3, y=9)).replace('Save.', 'x ' * 65).replace('"Save"', '"' + 'y' * 121 + '"')
    audit = DecisionAudit(truncated=False)
    action = serve(raw, audit, fmt)
    assert (action['x'], action['y']) == (3, 9)
    assert audit.checks == dict(tool=True, arguments=True, decision=False, memory=True)
    assert set(audit.warnings) == {'target_name_too_long', 'thought_too_long'}
    with pytest.raises(ValueError):
        serve(raw, DecisionAudit(), fmt, evaluation=False)
    worker, context = worker_for(fmt, 0)
    worker.model_service.infer.side_effect = lambda req: InferenceResponse(
        request_id=req.request_id, model_version=req.model_version, raw_output=raw, output_format=fmt,
        action=action, latency_ms=2, v7_audit=audit.report())
    done, out = worker._next_action(context, {'image_uri':'fake://test'}, 'sid', 'lease')
    assert 'v7_audit' not in done and out['v7_audit'] == audit.report()
    saved = dict(step(0, fmt), action=done, transition=out['transition'])
    history, _ = store_with([saved]).transition_history('episode', 1, fmt)
    prompt = policy_instruction('Save file', fmt, history, memory=out['memory_after'], memory_profile=wm.PATCH)
    assert 'y' * 121 in prompt and 'thought_too_long' not in prompt


def test_rejections_are_separate_and_unchecked_is_not_success():
    raw = nt.render(turn(x=1, y=9))
    for bad, stage, kwargs in [
        (raw + raw, 'tool', {}), (raw[:-8], 'tool', {}),
        (raw.replace('=tap>', '=invented>'), 'tool', {}),
        (nt.render(turn(x=1000, y=9)), 'arguments', {}), (nt.render(turn(x=1)), 'arguments', {}),
        (raw.replace('"blocker"', '"unknown_key"'), 'memory', {}),
        (raw.replace('"Editor"', '" "'), 'decision', {}),
        (raw.replace('"previous_outcome":"unknown"', '"previous_outcome":"success"'), 'decision', {}),
        (terminal(), 'terminal', {'memory': {'subgoal': 'unfinished'}}),
        (raw, 'budget', {'limit': 513}),
    ]:
        audit = DecisionAudit()
        with pytest.raises(ValueError):
            serve(bad, audit, **kwargs)
        report = audit.report(rejected=True)
        assert report['rejection'] == stage and report['truncated'] is None
        if stage != 'budget':
            assert report['checks'][stage] is False
    audit = DecisionAudit()
    serve(terminal(), audit)
    assert audit.checks['terminal'] is True


def test_rejected_response_preserves_backend_truncation_evidence():
    audit = DecisionAudit(truncated=True).report(rejected=True)
    body = json.dumps(dict(detail='invalid android-tool-v7 output', raw_output='partial',
                           output_format=nt.ANDROID, v7_audit=audit)).encode()
    with patch('alvarezgui.model_http.urlopen', side_effect=HTTPError('http://unused', 422, '', {}, io.BytesIO(body))):
        with pytest.raises(InvalidActionOutputError) as err:
            HttpModelService('http://unused').infer(request(nt.ANDROID))
    assert err.value.v7_audit == audit and err.value.raw_output == 'partial'
