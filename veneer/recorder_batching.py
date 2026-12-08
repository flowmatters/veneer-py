'''Packing recorder groups into as few simulation runs as a memory budget allows.

When extracting results (veneer.extract_config), each run records some groups of recorders.
Source allocates storage for every recorded series as the run starts, one double per series per
timestep, so a run's memory is close to

    memory of the loaded model + ~8.6 bytes x days x series recorded

(measured on a Fitzroy model: 585,871 series over 13,514 days added 63 GiB as the run started,
8.55 bytes per value: a double plus a little).

The series a group records are counted as the results of a run ("Got N results"), not the
columns written out: a recorder can match far more series than are retrieved (eg Quick Flow
records ~24 series for each one kept). Those counts depend on the model, not the run, so they are
kept per model in a costs file and reused. A group never run before has no count; it is run on
its own, as before, and its count is recorded for next time.
'''
import json
import os
from datetime import datetime

BYTES_PER_VALUE = 8.6
# Allowance on top of the estimate, for what the estimate leaves out (eg the run's own working
# memory, retrieving results)
MEMORY_MARGIN = 1.15
GB = 2**30

def group_key(group):
    '''Identifies a group of recorders (a list of {'label':...} dicts) across runs. A recorder's
    'key', if any, replaces its label: a new key when a recorder changes what it records.'''
    return '|'.join(r.get('key',r['label']) for r in group)

def series_capacity(budget_bytes, base_bytes, days, margin=MEMORY_MARGIN):
    '''Series a run can record within budget_bytes, with the model itself taking base_bytes.'''
    available = budget_bytes - base_bytes * margin
    per_series = BYTES_PER_VALUE * max(days, 1) * margin
    return max(int(available // per_series), 0)

def estimated_bytes(series, base_bytes, days):
    return base_bytes + BYTES_PER_VALUE * max(days, 1) * series

def plan_batches(groups, costs, capacity):
    '''Pack groups (lists of recorders) into batches (lists of recorders) recording at most
    capacity series each, by first fit decreasing on costs ({group_key: series}).

    A group without a cost, or bigger than capacity alone, gets a batch of its own. Batches with
    known costs come first, largest first; then the others in their original order.

    Returns [(batch, [group keys], estimated series or None)].'''
    known = [(costs[group_key(g)], g) for g in groups if group_key(g) in costs]
    unknown = [g for g in groups if group_key(g) not in costs]
    bins = []  # [series, [groups]]
    for series, g in sorted(known, key=lambda sg: -sg[0]):
        for b in bins:
            if b[0] + series <= capacity:
                b[0] += series
                b[1].append(g)
                break
        else:
            bins.append([series, [g]])
    plan = [([r for g in gs for r in g], [group_key(g) for g in gs], series) for series, gs in bins]
    plan += [(list(g), [group_key(g)], None) for g in unknown]
    return plan

def read_costs(fn):
    '''{group key: series} from a costs file (missing or unreadable: {}).'''
    try:
        with open(fn, 'r') as fp:
            return {k: v['series'] for k, v in json.load(fp).get('groups', {}).items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}

def update_costs(fn, keys, series, costs=None):
    '''Record that a run of the groups `keys` recorded `series` series in all.

    One group: its count, exactly. Several: if all but one are known, the remainder goes to that
    one; otherwise, if the total exceeds the estimate, the known counts are scaled up to match
    (estimates only ever err on the large side). Returns the updated {group key: series}.'''
    costs = dict(read_costs(fn) if costs is None else costs)
    unknown = [k for k in keys if k not in costs]
    if len(keys) == 1:
        costs[keys[0]] = series
    elif len(unknown) == 1:
        costs[unknown[0]] = max(series - sum(costs[k] for k in keys if k in costs), 0)
    elif not unknown:
        estimate = sum(costs[k] for k in keys)
        if estimate and series > estimate:
            for k in keys:
                costs[k] = int(round(costs[k] * series / estimate))
    else:
        return costs
    write_costs(fn, costs)
    return costs

def write_costs(fn, costs):
    os.makedirs(os.path.dirname(os.path.abspath(fn)), exist_ok=True)
    stamp = datetime.now().isoformat(timespec='seconds')
    tmp = fn + '.tmp'
    with open(tmp, 'w') as fp:
        json.dump({'groups': {k: {'series': int(v), 'updated': stamp} for k, v in costs.items()}},
                  fp, indent=1)
    os.replace(tmp, fn)

def process_memory_bytes(pid):
    '''(current, peak) memory of a process: private bytes and peak working set on Windows, RSS
    elsewhere. (None, None) if it can't be read.'''
    try:
        import psutil
        info = psutil.Process(pid).memory_info()
    except Exception:
        return None, None
    current = getattr(info, 'private', None) or info.rss
    peak = getattr(info, 'peak_wset', None) or info.rss
    return current, peak
