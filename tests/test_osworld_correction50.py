from collections import Counter
from itertools import combinations

import pytest

from scripts import osworld_correction50 as run

c = run.compiler


@pytest.mark.parametrize('domain', c.OPS)
def test_office_transfer_controls(domain):
    for ops in combinations(c.OPS[domain], 2):
        case = c.Case(domain, ops, 1)
        c.self_check(case)
        assert case.fixture() == case.fixture()
        assert c.Case(domain, ops[::-1], 1).key == case.key
        assert case.goal != c.Case(domain, ops, 6).goal
    with pytest.raises(ValueError):
        c.Case(domain, ('unapproved', 'delete'), 1)


def test_cohort_rejects_holdout_and_tampered_candidate():
    ops = c.OPS[c.FILES][:2]
    variants = [c.Case(c.FILES, ops, i) for i in range(7)]
    group = dict(domain=c.FILES, skill=variants[0].skill, rank=0, operations=ops, cases=list(map(run.spec, variants)))
    plan = dict(skills=[group])
    assert len(run.candidates(plan)) == 6 and variants[-1].key not in run.candidates(plan)
    group['cases'][-1]['split'] = 'train'
    with pytest.raises(ValueError, match='variant drift'):
        run.candidates(plan)


def test_cohort_selects_breadth_first_without_overshooting():
    cases = {}
    for d in c.OPS:
        for pair in combinations(c.OPS[d], 2):
            for seed in range(6):
                case = c.Case(d, pair, seed)
                cases[case.key] = case
    log = []
    while work := run.choose(cases, log, 4):
        assert len({case.skill for case, _ in work}) == len(work)
        log.extend(dict(key=case.key, status='accepted') for case, _ in work)
    assert len(log) == 50
    assert max(Counter(cases[e['key']].skill for e in log).values()) <= 4
    with pytest.raises(ValueError, match='duplicate'):
        run.choose(cases, log+[log[0]], 4)


def test_cohort_retry_and_pending_review_not_charged():
    cases = [c.Case(c.MULTI, c.OPS[c.MULTI][:2], i) for i in (0, 1)]
    by_key = {x.key:x for x in cases}
    rejected = dict(key=cases[0].key, status='rejected')
    assert run.choose(by_key, [rejected], 3) == [(cases[0],run.ot.BACKUP)]
    assert run.choose(by_key, [rejected]*2, 3) == [(cases[1],run.ot.PRIMARY)]
    assert run.choose(by_key, [dict(rejected,status='pending_review')], 3) == []
    assert run.choose(by_key, [dict(rejected,status='unavailable')], 3) == [(cases[0],run.ot.PRIMARY)]
