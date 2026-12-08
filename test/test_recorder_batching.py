'''Packing recorder groups into runs under a memory budget (veneer.recorder_batching), and its
use by SourceExtractor._plan_batches. No Veneer needed.'''
import json
import os

import veneer.extract_config as ec
import veneer.recorder_batching as rb


def _g(*labels):
    return [{'label': l, 'recorder': {'RecordingVariable': l}} for l in labels]


GROUPS = [_g('functions'), _g('Quick_Flow'), _g('Slow_Flow'), _g('Sed network', 'Sed generation'), _g('new')]
COSTS = {'functions': 2_000, 'Quick_Flow': 600_000, 'Slow_Flow': 600_000, 'Sed network|Sed generation': 30_000}


def test_capacity_matches_measured_fitzroy_run():
    # 585,871 series over 13,514 days took a 9.9 GiB model to 73 GiB
    days = 13_514
    assert rb.estimated_bytes(585_871, 10 * rb.GB, days) / rb.GB == pytest_approx(73, 1)
    cap = rb.series_capacity(100 * rb.GB, 10 * rb.GB, days)
    assert 650_000 < cap < 750_000


def pytest_approx(v, tol):
    class _A:
        def __eq__(self, other):
            return abs(other - v) <= tol
    return _A()


def test_first_fit_decreasing_with_unknown_groups_alone():
    plan = rb.plan_batches(GROUPS, COSTS, capacity=650_000)
    keys = [k for _, k, _ in plan]
    assert keys == [['Quick_Flow', 'Sed network|Sed generation', 'functions'], ['Slow_Flow'], ['new']]
    assert [s for _, _, s in plan] == [632_000, 600_000, None]
    assert [r['label'] for r in plan[0][0]] == ['Quick_Flow', 'Sed network', 'Sed generation', 'functions']


def test_oversized_group_still_runs():
    plan = rb.plan_batches(GROUPS[:3], COSTS, capacity=100_000)
    assert sorted(k for _, ks, _ in plan for k in ks) == ['Quick_Flow', 'Slow_Flow', 'functions']
    assert len(plan) == 3


def test_everything_in_one_run_when_it_fits():
    assert len(rb.plan_batches(GROUPS[:4], COSTS, capacity=10**7)) == 1


def test_update_costs(tmp_path):
    fn = str(tmp_path / 'm.json')
    rb.update_costs(fn, ['a'], 100)
    rb.update_costs(fn, ['a', 'b'], 150)                  # b is the remainder
    assert rb.read_costs(fn) == {'a': 100, 'b': 50}
    rb.update_costs(fn, ['a', 'b'], 300)                  # more than estimated: scale up
    assert rb.read_costs(fn) == {'a': 200, 'b': 100}
    rb.update_costs(fn, ['a', 'b'], 30)                   # less: keep the larger estimate
    assert rb.read_costs(fn) == {'a': 200, 'b': 100}
    rb.update_costs(fn, ['x', 'y'], 30)                   # two unknown: can't apportion
    assert rb.read_costs(fn) == {'a': 200, 'b': 100}


def test_read_costs_missing_or_corrupt(tmp_path):
    assert rb.read_costs(str(tmp_path / 'none.json')) == {}
    bad = tmp_path / 'bad.json'
    bad.write_text('{not json')
    assert rb.read_costs(str(bad)) == {}


class _Extractor(ec.SourceExtractor):
    def __init__(self, dest, budget_gb=None, costs=None):
        super().__init__(None, dest, progress=lambda *a: None)
        self.memory_budget = budget_gb and budget_gb * rb.GB
        self.recorder_costs_fn = os.path.join(dest, 'costs.json')
        if costs:
            rb.write_costs(self.recorder_costs_fn, costs)

    def _veneer_memory(self):
        return 10 * rb.GB, 10 * rb.GB


def _labels(batches):
    return [[r['label'] for r in b] for b in batches]


def test_plan_without_budget_is_one_group_per_run(tmp_path):
    ex = _Extractor(str(tmp_path), costs=COSTS)
    batches, keys = ex._plan_batches(GROUPS, '01/07/1986', '30/06/2023', 0)
    assert _labels(batches) == [[r['label'] for r in g] for g in GROUPS]


def test_plan_with_budget_packs_and_is_saved(tmp_path):
    ex = _Extractor(str(tmp_path), budget_gb=100, costs=COSTS)
    batches, keys = ex._plan_batches(GROUPS, '01/07/1986', '30/06/2023', 0)
    assert keys == [['Quick_Flow', 'Sed network|Sed generation', 'functions'], ['Slow_Flow'], ['new']]
    saved = json.load(open(tmp_path / ec.RECORDER_BATCHES_FN))
    assert saved['batches'] == keys and saved['days'] == 13_514


def test_continuing_keeps_finished_batches_and_replans_the_rest(tmp_path):
    ex = _Extractor(str(tmp_path), budget_gb=100, costs=COSTS)
    ex._plan_batches(GROUPS, '01/07/1986', '30/06/2023', 0)
    # Resume at batch 2 (index 1) with a bigger budget: Slow_Flow and 'new' re-planned
    rb.update_costs(ex.recorder_costs_fn, ['new'], 5)
    ex.memory_budget = 1000 * rb.GB
    batches, keys = ex._plan_batches(GROUPS, '01/07/1986', '30/06/2023', 1)
    assert keys == [['Quick_Flow', 'Sed network|Sed generation', 'functions'], ['Slow_Flow', 'new']]
    assert _labels(batches)[1] == ['Slow_Flow', 'new']


def test_continuing_a_run_without_a_saved_plan_keeps_one_group_per_run(tmp_path):
    ex = _Extractor(str(tmp_path), budget_gb=100, costs=COSTS)
    batches, keys = ex._plan_batches(GROUPS, '01/07/1986', '30/06/2023', 3)
    assert len(batches) == len(GROUPS)
