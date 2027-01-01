"""Dedicated service prerequisites for pinned OSWorld V2.1 tasks."""
import ast
from contextlib import contextmanager
from contextvars import ContextVar
import sys
from threading import Lock
from urllib.parse import urlsplit

from alvarezgui.node_agent.runtime import RuntimeOperationError


ROLES = {'user': ('OSWORLD_USER_SIM_', 'MODEL'), 'judge': ('OSWORLD_EVAL_MODEL_', 'NAME')}


def settings(env, roles=('user', 'judge')):
    """Do not let the official simulator fall back to the evaluator or a global key."""
    result = {}
    for role in roles:
        prefix, model = ROLES[role]
        for field in ('PROVIDER', model, 'BASE_URL', 'API_KEY'):
            key = prefix + field
            value = env.get(key, '').strip()
            if not value:
                raise ValueError('missing ' + key)
            result[key] = value
        if result[prefix + 'PROVIDER'] not in ('openai', 'openai_compatible'):
            raise ValueError('OSWorld V2.1 service checks require OpenAI-compatible chat completions')
        url = urlsplit(result[prefix + 'BASE_URL'])
        if (not url.hostname or url.username is not None or url.query or url.fragment or
                not (url.scheme == 'https' or (url.scheme == 'http' and url.hostname in ('127.0.0.1', '::1')))):
            raise ValueError('expected explicit HTTPS or loopback endpoint for ' + prefix)
    return result


def required_roles(path):
    """Inspect the verified V2.1 source, including imports inside grading functions."""
    roles = set()
    for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
        if isinstance(node, ast.ImportFrom) and node.module == 'desktop_env.evaluators.model_client':
            roles.add('judge')
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'user_simulator'
                                                 for t in node.targets):
            value = node.value
            if not isinstance(value, ast.Dict):
                raise ValueError('unexpected simulator configuration')
            kinds = [v.value for k, v in zip(value.keys, value.values)
                     if isinstance(k, ast.Constant) and k.value == 'type' and isinstance(v, ast.Constant)]
            if kinds == ['llm']:
                roles.add('user')
            elif kinds != ['scripted']:
                raise ValueError('unexpected simulator type')
    return roles


# The pinned tasks call the synchronous client directly, sometimes through an
# imported alias, and several catch exceptions and return a numeric score. Track
# only entry/usable return counts. Never retain prompts, replies or exceptions.
_active = ContextVar('ow21_grading', default=None)
_lock = Lock()
_users = 0
_monitored = None
_tool = 3  # Unreserved CPython 3.12 monitoring slot, not the profiler or coverage slot.


def _entered(code, offset):
    counts = _active.get()
    if counts is not None:
        counts[0] += 1


def _returned(code, offset, value):
    counts = _active.get()
    if (counts is not None and isinstance(value, str) and value.strip()
            and not value.lstrip().startswith('[refusal]:')):
        counts[1] += 1


@contextmanager
def checked_grading(client):
    """Share instrumentation across simultaneous grades, not their outcomes."""
    global _users, _monitored
    mon = sys.monitoring
    codes = (client.generate_text.__code__, client.generate_chat.__code__)
    with _lock:
        if _users and any(a is not b for a, b in zip(codes, _monitored)):
            raise RuntimeOperationError('OSWorld 2.1 grading client changed during evaluation')
        if not _users:
            mon.use_tool_id(_tool, 'osworld-v21-grading')
            try:
                mon.register_callback(_tool, mon.events.PY_START, _entered)
                mon.register_callback(_tool, mon.events.PY_RETURN, _returned)
                for code in codes:
                    mon.set_local_events(_tool, code, mon.events.PY_START | mon.events.PY_RETURN)
            except BaseException:
                _stop_monitoring(codes)
                raise
            _monitored = codes
        _users += 1
    counts = [0, 0]
    token = _active.set(counts)
    try:
        yield
        if counts[0] != counts[1]:
            raise RuntimeOperationError('OSWorld 2.1 grading service did not return a usable response')
    finally:
        _active.reset(token)
        with _lock:
            _users -= 1
            if not _users:
                _monitored = None
                _stop_monitoring(codes)


def _stop_monitoring(codes):
    mon = sys.monitoring
    for code in codes:
        mon.set_local_events(_tool, code, 0)
    mon.register_callback(_tool, mon.events.PY_RETURN, None)
    mon.register_callback(_tool, mon.events.PY_START, None)
    mon.free_tool_id(_tool)


def verify_worker_services(paths, env):
    roles = set().union(*(required_roles(path) for path in paths))
    fields = settings(env, sorted(roles))
    for role in roles:
        if fields[ROLES[role][0] + 'API_KEY'].startswith('synthetic-'):
            raise ValueError('synthetic services cannot be used by a worker')
    return roles
