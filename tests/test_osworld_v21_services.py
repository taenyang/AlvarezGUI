"""Only synthetic service data; no official release or credentials required."""
import json
from urllib.request import Request, build_opener, ProxyHandler

import pytest

from scripts import check_osworld_v21_services as services


def test_worker_roles_are_task_specific(tmp_path):
    from alvarezgui.node_agent.osworld_v2_services import verify_worker_services
    scripted, user, judge = (tmp_path / name for name in ('scripted.py', 'user.py', 'judge.py'))
    scripted.write_text("class T:\n    user_simulator = {'type': 'scripted'}\n")
    user.write_text("class T:\n    user_simulator = {'type': 'llm', 'knowledge': 'test'}\n")
    judge.write_text('def evaluate():\n    from desktop_env.evaluators.model_client import generate_text\n')
    assert verify_worker_services([scripted], {}) == set()
    env = {'OPENAI_API_KEY': 'not-a-role-key'}
    for role, path in [('user', user), ('judge', judge)]:
        prefix, field = services.ROLES[role]
        with pytest.raises(ValueError, match=prefix + 'PROVIDER'):
            verify_worker_services([path], env)
        env.update({prefix + 'PROVIDER': 'openai_compatible', prefix + field: 'fixture',
                    prefix + 'BASE_URL': 'https://example.org/' + role, prefix + 'API_KEY': 'test-only'})
        assert verify_worker_services([path], env) == {role}
    assert verify_worker_services([scripted, user, judge], env) == {'user', 'judge'}
    with pytest.raises(ValueError, match='synthetic'):
        verify_worker_services([judge], {**env, 'OSWORLD_EVAL_MODEL_API_KEY': 'synthetic-fake'})
    user.write_text('user_simulator = unknown()')
    with pytest.raises(ValueError, match='simulator'):
        verify_worker_services([user], env)


def test_grading_failure_is_local_to_one_concurrent_episode():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from types import SimpleNamespace
    from alvarezgui.node_agent.osworld_v2_services import checked_grading
    from alvarezgui.node_agent.runtime import RuntimeOperationError

    def generate_text(fail):
        if fail:
            raise TimeoutError
        return 'NO'

    client = SimpleNamespace(generate_text=generate_text, generate_chat=lambda: 'ok')
    barrier = Barrier(2, timeout=5)

    def grade(fail):
        with checked_grading(client):
            barrier.wait()
            try:
                generate_text(fail)
            except TimeoutError:
                pass
            client.generate_chat()
            barrier.wait()
        return 0

    with ThreadPoolExecutor(2) as pool:
        failed = pool.submit(grade, True)
        healthy = pool.submit(grade, False)
        assert healthy.result() == 0
        with pytest.raises(RuntimeOperationError, match='grading service'):
            failed.result()
    with checked_grading(client):
        assert generate_text(False) == 'NO'


def test_grading_monitor_rejects_client_replacement_and_releases_on_exception():
    from types import SimpleNamespace
    from alvarezgui.node_agent.osworld_v2_services import checked_grading
    from alvarezgui.node_agent.runtime import RuntimeOperationError

    client = SimpleNamespace(generate_text=lambda: 'ok', generate_chat=lambda: 'ok')
    other = SimpleNamespace(generate_text=lambda: '', generate_chat=client.generate_chat)
    with pytest.raises(TimeoutError):
        with checked_grading(client):
            with pytest.raises(RuntimeOperationError, match='client changed'):
                with checked_grading(other):
                    pytest.fail('unmonitored client entered grading')
            raise TimeoutError
    with pytest.raises(RuntimeOperationError, match='grading service'):
        with checked_grading(other):
            other.generate_text()


def test_loopback_roles_and_explicit_settings():
    opener = build_opener(ProxyHandler({}))
    with services.loopback() as env:
        for key in env:
            with pytest.raises(ValueError, match=key):
                services.settings({**env, key: '', 'OPENAI_API_KEY': 'never-fallback'})
        for url in ('https://foo:bar@example.com', 'http://example.com', 'https://example.com?key=x'):
            with pytest.raises(ValueError, match='endpoint'):
                services.settings({**env, 'OSWORLD_USER_SIM_BASE_URL': url})
        for role, (prefix, field) in services.ROLES.items():
            messages = ([{'role': 'system', 'content': 'PLUM'}, {'role': 'user', 'content': 'label'}]
                        if role == 'user' else [{'role': 'user', 'content': [
                            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AAAA'}}]}])
            data = json.dumps({'messages': messages, 'model': env[prefix + field]}).encode()
            request = Request(env[prefix + 'BASE_URL'] + '/chat/completions', data,
                              {'Authorization': 'Bearer ' + env[prefix + 'API_KEY']})
            with opener.open(request, timeout=3) as reply:
                assert json.load(reply)['choices'][0]['message']['content'] == ('PLUM' if role == 'user' else 'RED')
