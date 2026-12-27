"""Read-only console evidence for RSI visual review, separate from training rows."""
import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from pathlib import Path


def issue_counts(steps):
    return dict(Counter(step['label'] for step in steps if step['label'] not in ('keep', 'recovery')))


def _source_digest(rows, frames):
    # Bind notes, goals, actions, memory, and the exact screenshots, not local filenames.
    data = [({k: v for k, v in row.items() if k != 'image'}, sha)
            for row, sha in zip(rows, frames, strict=True)]
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def save_evidence(cache: Path, rows, frames, steps) -> str:
    payload = json.dumps({'source': _source_digest(rows, frames), 'steps': steps}, ensure_ascii=False).encode()
    key = hashlib.sha256(payload).hexdigest()
    cache.mkdir(mode=0o700, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as tmp:
        tmp.write(payload)
    os.replace(tmp.name, cache / f'evidence-{key}.json')
    return key


def episode_evidence(work: Path, rows: list[dict], key: str) -> dict[int, dict]:
    """Never attach a previous attempt's explanations to a changed recording."""
    if not re.fullmatch('[0-9a-f]{64}', key):
        return {}
    root = (work / 'recording').resolve()
    path = work / 'visual-review' / f'evidence-{key}.json'
    try:
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != key:
            return {}
        report = json.loads(payload)
        frames = []
        for row in rows:
            image = Path(row['image']).resolve(strict=True)
            if not image.is_relative_to(root):
                return {}
            frames.append(hashlib.sha256(image.read_bytes()).hexdigest())
        if report['source'] != _source_digest(rows, frames):
            return {}
        return {step['id']: {'label': step['label'], 'evidence': step['evidence']} for step in report['steps']}
    except (OSError, ValueError, KeyError, TypeError):
        return {}
