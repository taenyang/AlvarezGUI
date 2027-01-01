"""V4 refill isolation, caret replay and quota regression tests."""

from collections import Counter
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from alvarezgui import osworld_v4_release as release
from scripts import refill_osworld_v4 as refill


def _png(width=0, y=316):
    image = Image.new("RGB", (1920, 1080), "white")
    if width:
        image.paste((0, 0, 0), (1118, y, 1118 + width, y + 75))
    buf = BytesIO()
    image.save(buf, "PNG")
    return buf.getvalue()


def test_reobserve_is_bounded_never_accepts_a_stale_frame():
    before, caret, change = _png(), _png(1), _png(2)
    case = refill.tasks.Case("libreoffice_impress", "agenda-refresh", 11)
    assert not refill.ot.stable(before, caret, case)
    fetch = Mock(side_effect=[caret, before])
    assert refill.tasks.reobserve(before, caret, fetch, lambda _: None) == before and fetch.call_count == 2
    fetch = Mock(return_value=caret)
    assert refill.tasks.reobserve(before, caret, fetch, lambda _: None) == caret and fetch.call_count == 6
    fetch = Mock(return_value=change)
    assert refill.tasks.reobserve(before, caret, fetch, lambda _: None) == change and fetch.call_count == 1
    assert not refill.ot.stable(before, change, case)
    for bad in [change, _png(1, 600)]:
        assert refill.tasks.reobserve(before, bad, lambda: pytest.fail("unexpected retry")) == bad


def test_quota_is_remaining_not_per_wave():
    options = refill.choices([])
    assert Counter(c.skill for c, _ in options) == refill.QUOTAS
    assert len({c.skill for c, _ in options[:6]}) == 6
    assert len({c.goal for c, _ in options}) == 25
    assert all(c.seed > 10 and c.seed != refill.WAVE.holdout for c, _ in options)
    events = [
        dict(skill="shift-roster", seed=11, status="accepted"),
        dict(skill="shift-roster", seed=12, status="rejected"),
        dict(skill="dispatch-register", seed=11, status="accepted"),
    ]
    opts = refill.choices(events)
    assert not any(c.skill == "dispatch-register" for c, _ in opts)
    assert [(c.seed, m) for c, m in opts if c.skill == "shift-roster"] == [
        (12, refill.ot.BACKUP),
        (13, refill.ot.PRIMARY),
        (14, refill.ot.PRIMARY),
    ]
    opts = refill.choices(events + [events[1]])
    assert [c.seed for c, _ in opts if c.skill == "shift-roster"] == [13, 14, 15]
    assert not refill.choices([dict(skill=c.skill, seed=c.seed, status="accepted") for c, _ in options])
    with pytest.raises(ValueError):
        refill.tasks.Case("multi_apps", "shift-roster", 10)
    with pytest.raises(ValueError):
        refill.tasks.Case("multi_apps", "stock-audit", 15)


def test_refill_plan_pin_and_no_holdout_overlap(monkeypatch):
    monkeypatch.setattr(refill.batch.ow, "instruction", lambda *a, **kw: "not a training goal")
    monkeypatch.setattr(refill.ot, "TEACH", refill.ot.TEACH + refill.runner.GUIDANCE + refill.tasks.GUIDANCE)
    monkeypatch.setattr(refill.ot, "REVIEW", refill.ot.REVIEW + refill.runner.REVIEW_GUIDANCE)
    plan = refill.batch.plan(SimpleNamespace(tasks_dir=None), refill.WAVE)
    assert refill.ot.digest(plan) == release.PLANS[release.REFILL]
    assert plan["holdout_seed"] == 31 and plan["train_seeds"] == list(range(11, 31))
    assert len(plan["cases"]) == 126


def test_outline_requires_exact_difference_and_preserves_validation(monkeypatch):
    from scripts import outline_osworld_v4 as outline
    from PIL import ImageChops

    before = _png()

    def frame(extra):
        image = Image.open(BytesIO(before)).convert("RGB")
        image.paste((0, 0, 0), (415, 286, 1346, 422))
        image.paste((255, 255, 255), (422, 293, 1339, 415))
        if extra:
            image.putpixel((850, 338), (0, 0, 0))
        buf = BytesIO()
        image.save(buf, "PNG")
        return buf.getvalue()

    border = frame(False)
    assert not outline.title_flicker(before, border)
    diff = ImageChops.difference(Image.open(BytesIO(before)), Image.open(BytesIO(border)))
    monkeypatch.setattr(outline, "OUTLINE", outline.ot.sha(diff.tobytes()))
    assert outline.title_flicker(before, border)
    assert not outline.title_flicker(before, frame(True))
    assert not outline.ot.stable(before, border, outline.Case("libreoffice_impress", "trim-briefing", 14))
    with pytest.raises(ValueError):
        outline.Case("libreoffice_impress", "trim-briefing", 11)
    with pytest.raises(ValueError):
        outline.Case("libreoffice_impress", "agenda-refresh", 14)
