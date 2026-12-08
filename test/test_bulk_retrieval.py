'''veneer.Veneer.retrieve_multiple_time_series with bulk=True against a stub Veneer: the same
frame as a request per series, whatever the group sizes and date windows.'''
import re
from datetime import datetime, timedelta

import pandas as pd

import veneer
from veneer.general import Veneer

START, DAYS = datetime(1987, 1, 1), 1000


def _value(url, day):
    return (hash(url) % 1000) + day / 1000.0


class _Stub(Veneer):
    def __init__(self):
        super().__init__(port=1)
        self.requests = []

    def retrieve_json(self, url, allow_status=None, session=None):
        self.requests.append(url)
        path, _, query = url.partition('?')
        q = dict(kv.split('=') for kv in query.split('&')) if query else {}
        m = re.match(r'^/runs/1/location/([^/]+)/element/([^/]+)/variable/([^/]+)$', path)
        loc, el, var = m.groups()
        urls = [r['TimeSeriesUrl'] for r in RESULTS
                if (loc == '__all__' or r['TimeSeriesUrl'] == path)
                and r['RecordingElement'] == el and r['RecordingVariable'] == var]
        frm = datetime.strptime(q['from'], '%Y-%m-%d') if 'from' in q else START
        to = datetime.strptime(q['to'], '%Y-%m-%d') if 'to' in q else START + timedelta(days=DAYS - 1)
        days = range((frm - START).days, (to - START).days + 1)
        fmt = '%m/%d/%Y %H:%M:%S'
        if q.get('content') or loc == '__all__':
            return {'TimeSeries': [{'SingleURL': u, 'Name': u.split('/')[3], 'Units': 'kg',
                                    'StartDate': frm.strftime(fmt), 'EndDate': to.strftime(fmt), 'TimeStep': 'Daily',
                                    'Values': [] if q.get('content') == 'headers' else [_value(u, d) for d in days]}
                                   for u in urls]}
        u = urls[0]
        return {'Name': u.split('/')[3], 'Units': 'kg',
                'Events': [{'Date': (START + timedelta(days=d)).strftime(fmt), 'Value': _value(u, d)} for d in days]}


def _r(loc, el, var):
    return {'NetworkElement': loc, 'RecordingElement': el, 'RecordingVariable': var, 'TimeSeriesName': f'{loc}:{var}',
            'TimeSeriesUrl': f'/runs/1/location/{loc}/element/{el}/variable/{var}'}


RESULTS = [_r(f'SC {i}', 'Constituents', 'Constituents@N@Total Flow Mass') for i in range(25)] + \
          [_r(f'fn{i}', 'Functions', f'$f{i}') for i in range(3)] + \
          [_r('SC 1', 'Constituents', 'Constituents@N@Total Flow Mass'),     # Repeated: reused
           _r('SC 1', 'Constituents', 'Constituents@N@Stored Mass')]         # Same name: column 'SC 1 1'


def test_bulk_matches_one_request_per_series():
    for crit in ({'RecordingElement': 'Constituents'}, {'RecordingElement': 'Functions'}, {}):
        seq, bulk = _Stub(), _Stub()
        bulk.BULK_VALUES_PER_REQUEST = 4000  # 25 series: windows of 160 days
        a = seq.retrieve_multiple_time_series(run_data={'Results': RESULTS}, criteria=crit,
                                              name_fn=veneer.name_for_location)
        b = bulk.retrieve_multiple_time_series(run_data={'Results': RESULTS}, criteria=crit,
                                               name_fn=veneer.name_for_location, bulk=True, parallel=4)
        assert list(a.columns) == list(b.columns)
        assert pd.DataFrame(a).equals(pd.DataFrame(b))
        assert len(bulk.requests) < len(seq.requests) or len(seq.requests) <= 3
