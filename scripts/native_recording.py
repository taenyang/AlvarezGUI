"""Native recorder utilities. No converted labels, batch jobs or legacy dataset dependency."""
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values
from alvarezgui.action import scale_action_to_screen
from alvarezgui.osworld_quality import require
from alvarezgui.osworld_rsi import read, save
from alvarezgui.rsi_policy import POLICY
from alvarezgui.rsi_strategy import Strategy
from alvarezgui.tool_review import digest

VAR = Path(__file__).resolve().parents[1] / 'var'
TEACHERS = (Strategy().primary, Strategy().fallback)
REVIEWER = POLICY['visual_review']['teacher']
STABILITY = '''Visible now does NOT mean stable. Check for partial rendering, loading, redraw artifacts,
unpainted tiles, missing elements, stale previews, canvas/thumbnail conflicts and inconsistent geometry.
Do not treat transient blank or checkerboard regions as real background/transparency. Do not infer exact
pixel measurements or permanent absence from incomplete rendering. If in doubt, reject the disputed fact.
Never treat absence of screen change during a wait as proof of failure.'''


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, expected):
    blob = path.read_bytes()
    require(sha(blob) == expected, 'source checksum mismatch: ' + path.name)
    return blob


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), 'duplicate annotation field')
    return obj


def pixels(action, size):
    scaled = scale_action_to_screen(action, *size)
    return {k:scaled[k] for k in ('x','y','x1','y1','x2','y2') if k in scaled}


def gateway(models, parts, parser):
    import rsi_round as rr
    model, value, _ = rr.ask_models(models, lambda m:rr.to_content(m,parts), parser)
    if not model or value is None:
        raise ConnectionError('teacher unavailable')
    return model, value


def cached(path, key, models, parts, parser, ask):
    if path.exists():
        entry = read(path)
        model, value = entry['model'], entry['value']
        require(model in models and entry['key']==key and entry['checksum']==digest([key,model,value])
                and parser(compact(value))==value, 'changed decision cache')
        return model, value
    model, value = ask(models, parts(), parser)
    require(model in models, 'unexpected decision model')
    save(path, dict(key=key,model=model,value=value,checksum=digest([key,model,value])))
    return model, value


def configure():
    cfg=dotenv_values(VAR/'platform.env')
    url=urlsplit(cfg.get('TEACHER_GATEWAY') or '')
    require(url.hostname and sha(url.hostname.encode())=='1af3e64f047095e88753d2f673d6acaac94e397871f07f01f1fdd694cd3627f2' and url.hostname.endswith(('.baidu.com','.baidu-int.com','.internal'))
            and url.scheme in ('http','https') and not url.username and cfg.get('TEACHER_API_KEY'), 'unapproved gateway')
    for key in ('TEACHER_GATEWAY','TEACHER_API_KEY'):
        os.environ[key]=cfg[key]
