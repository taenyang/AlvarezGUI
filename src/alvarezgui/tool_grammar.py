"""Shared XGrammar constraint for Qwen native GUI turns. Semantic checks still run after sampling."""
from functools import lru_cache
import json

from alvarezgui import native_tools as nt, transition as tr, working_memory as wm


def literal(value):
    return json.dumps(value, ensure_ascii=False)


def enum(values):
    return ' | '.join(literal(literal(v)) for v in values)


def _literal_text_rules():
    # A free .* could consume the end of a parameter and continue into a second call.
    # Match ordinary text (including '<', HTML and newlines), stopping at control tags.
    tags = ('|', 'tool_call>', '/tool_call>', 'function=', '/function>', 'parameter=',
            '/parameter>', 'think>', '/think>')
    prefixes = sorted({tag[:i] for tag in tags for i in range(len(tag))})
    branches = []
    for prefix in prefixes:
        forbidden = sorted({t[len(prefix)] for t in tags if t.startswith(prefix) and len(t) > len(prefix)})
        branches.append(f'{literal(prefix)} [^<{"".join(forbidden)}]')
    # Between successive '<' characters, a tag prefix is harmless if it ends early.
    return ['plain ::= ' + ' | '.join(branches),
            'partial ::= ' + ' | '.join(map(literal, prefixes)),
            'segment ::= partial | plain [^<]*',
            'text ::= [^<]+ | [^<]* ("<" segment)+']


@lru_cache(maxsize=10)
def grammar(fmt, allow_open_app, first, answer_required=False, allow_ask_user=False):
    # Keep metadata compact and ordered. Tool arguments are literal strings, NOT JSON strings.
    normal = [o for o in tr.OUTCOMES if o not in nt.FAIL_OUTCOMES]
    branch = 'normal' if first else '(normal | failed)'
    rules = [
        r'root ::= "{\"observation\":{\"app\":" string ",\"previous_outcome\":" '
        + branch + r' "</function>\n</tool_call>"',
        'normal ::= outcome state (intent call | terminal)',
        'failed ::= failure_outcome state (recovery intent call | terminal)',
        'failure_outcome ::= ' + enum(nt.FAIL_OUTCOMES),
        r'state ::= ",\"observed_target\":" observed "},\"memory\":{" (entry ("," entry)*)? "},\"thought\":" string',
        r'string ::= "\"" ([^"\\\x00-\x1f] | "\\" (["\\/bfnrt] | "u" hex hex hex hex))+ "\""',
        'hex ::= [0-9a-fA-F]',
        'entry ::= slot ":" (string | "null")',
        'slot ::= ' + enum(sorted(wm.TOOL_SLOTS)),
        r'recovery ::= ",\"recovery\":{\"failure\":" failure ",\"strategy\":" strategy "}"',
        'failure ::= ' + enum(nt.FAILURES),
        'strategy ::= ' + enum(nt.STRATEGIES),
        r'intent ::= ",\"intent\":{\"target\":{\"role\":" role ",\"name\":" string "},\"expected_effect\":" string "}}\n\n<tool_call>\n"',
        r'verified ::= ",\"verification\":{\"satisfied\":[" string ("," string)* "],\"remaining\":[]}}\n\n<tool_call>\n"',
        r'blocked ::= ",\"verification\":{\"blocked_by\":" string "}}\n\n<tool_call>\n"',
        'role ::= ' + enum(tr.ROLES),
        'outcome ::= ' + enum(('unknown',) if first else normal),
        'observed ::= ' + (enum(('unknown',)) if first else 'string'),
        'coord ::= "0" | [1-9] [0-9]? [0-9]?',
        'dy ::= "0" | "-"? ("100" | [1-9] [0-9]?)',
        'swipe_ms ::= [1-9] [0-9]{0,3} | [1-5] [0-9]{4} | "60000"',
        'wait_ms ::= [1-9] [0-9]{0,4} | "1" [01] [0-9]{4} | "120000"',
        'long_press_ms ::= [5-9] [0-9]{2} | [1-9] [0-9]{3} | "10000"',
        'app_name ::= [A-Za-z0-9] [A-Za-z0-9_.: -]*',
        r'keys ::= "[" key (", " key){0,3} "]"',
        r'key ::= "\"" [A-Za-z0-9_+-]{1,32} "\""',
        *_literal_text_rules(),
    ]
    calls, terminal = [], []
    for tool in nt.definitions(fmt, allow_open_app, answer_required, allow_ask_user):
        fn = tool['function']
        name = fn['name']
        parts = [literal(f'<function={name}>\n')]
        for key in fn['parameters']['properties']:
            if key in ('x', 'y', 'x1', 'y1', 'x2', 'y2'):
                rule = 'coord'
            elif key == 'duration_ms':
                rule = name + '_ms'
            elif key in ('text', 'reason', 'answer', 'question'):
                rule = 'text'
            else:
                rule = key
            part = f'{literal(f"<parameter={key}>\n")} {rule} ' + literal('\n</parameter>\n')
            parts.append(part if key in fn['parameters']['required'] else f'({part})?')
        if name in ('finish', 'infeasible'):
            evidence = 'verified' if name == 'finish' else 'blocked'
            terminal.append(' '.join([evidence, *parts]))
        else:
            calls.append(' '.join(parts))
    rules.append('terminal ::= ' + ' | '.join(terminal))
    rules.append('call ::= ' + ' | '.join(calls))
    return '\n'.join(rules) + '\n'
