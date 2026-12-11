from datetime import datetime, timezone
from unittest.mock import Mock

import pytest
from cesard.search import ASFArchive, asf, asf_select
from spatialist.vector import bbox


@pytest.mark.parametrize(
    'extent',
    [
        {'xmin': 10, 'xmax': 10.5, 'ymin': 50, 'ymax': 50.5},
        {'xmin': 177.5, 'xmax': -174.5, 'ymin': 50, 'ymax': 53},
    ],
    ids=[
        'regular',
        'antimeridian',
    ],
)
def test_asf_antimeridian(extent):
    with bbox(extent, 4326) as box:
        with ASFArchive() as db:
            scenes = db.select(sensor='S1A', product='GRD', vectorobject=box,
                               mindate='2025-01-01', maxdate='2025-01-31',
                               return_value='ASF')
    assert len(scenes) == 14



@pytest.fixture
def asf_search_mock(monkeypatch):
    def feature(datatake, start, stop, product='GRDH', level='GRD_HD'):
        filename = f'S1B_IW_{product}_1SDV_{start}_{stop}_003095_{datatake}_9906.zip'
        return {
            'geometry': {
                'type': 'Polygon',
                'coordinates': [[[10, 50], [11, 50], [11, 51], [10, 51], [10, 50]]],
            },
            'properties': {
                'url': f'https://example.com/{filename}',
                'fileName': filename,
                'beamModeType': 'IW',
                'flightDirection': 'ASCENDING',
                'orbit': 3095,
                'pathNumber': 87,
                'polarization': 'VV+VH',
                'processingLevel': level,
                'platform': 'Sentinel-1B',
                'startTime': start,
                'stopTime': stop,
            },
        }

    features = [
        feature('00543A', '20161124T032008', '20161124T032033'),
        feature('00543B', '20161124T032033', '20161124T032058'),
        feature('00543A', '20161124T031943', '20161124T032008', product='RAW_', level='RAW'),
    ]
    search = Mock()
    search.return_value.geojson.return_value = {'features': features}
    monkeypatch.setattr(asf, 'search', search)
    return search


@pytest.mark.parametrize(
    'datatake, patterns, expected',
    [
        (21562, ['S1?_*_00543A_????*'], ['00543A']),
        ('00543a', ['S1?_*_00543A_????*'], ['00543A']),
        ('0x543a', ['S1?_*_00543A_????*'], ['00543A']),
        ([21562, 21563], ['S1?_*_00543A_????*', 'S1?_*_00543B_????*'], ['00543A', '00543B']),
        ([21562, '543b'], ['S1?_*_00543A_????*', 'S1?_*_00543B_????*'], ['00543A', '00543B']),
        ('003095', ['S1?_*_003095_????*'], []),
    ],
)
def test_asf_select_datatake(asf_search_mock, datatake, patterns, expected):
    assert asf_select(frameNumber=datatake, return_value='frameNumber') == expected
    asf_search_mock.assert_called_once_with(platform=None, processingLevel=None, beamMode=None,
                                           start=None, end=None, cmr_keywords=None,
                                           granule_list=patterns)


def test_asf_select_empty_datatakes(asf_search_mock):
    assert asf_select(frameNumber=[]) == []
    asf_search_mock.assert_not_called()


@pytest.mark.parametrize('datatake', [-1, 0x1000000, True, 1.5, '', '12*', '0x', '1000000',
                                    [21562, None]])
def test_asf_select_invalid_datatake(asf_search_mock, datatake):
    with pytest.raises(ValueError, match='invalid Sentinel-1 datatake ID'):
        asf_select(frameNumber=datatake)
    asf_search_mock.assert_not_called()


@pytest.mark.parametrize(
    'dates, expected',
    [
        ({'mindate': '2016-11-24T03:20:09'}, ['00543B']),
        ({'maxdate': '2016-11-24T03:20:57'}, ['00543A']),
        ({'maxdate': '2016-11-24T03:20:57', 'date_strict': False}, ['00543A', '00543B']),
    ],
)
def test_asf_select_datatakes_with_one_date(asf_search_mock, dates, expected):
    assert asf_select(frameNumber=[21562, 21563], return_value='frameNumber', **dates) == expected


def test_asf_archive_select_datatake_with_constraints(asf_search_mock):
    extent = {'xmin': 10, 'xmax': 10.5, 'ymin': 50, 'ymax': 50.5}
    with bbox(extent, 4326) as box, ASFArchive() as db:
        scenes = db.select('S1B', 'GRD', 'IW', '2016-11-24', '2016-11-25', box, True,
                           'frameNumber', 21562)
    assert scenes == ['00543A']
    asf_search_mock.assert_called_once()
    params = asf_search_mock.call_args.kwargs
    cmr_keywords = params.pop('cmr_keywords')
    assert params == {
        'platform': 'Sentinel-1B',
        'processingLevel': ['GRD_HD', 'GRD_MD', 'GRD_MS', 'GRD_HS', 'GRD_FD'],
        'beamMode': 'IW',
        'start': datetime(2016, 11, 24, tzinfo=timezone.utc),
        'end': datetime(2016, 11, 25, tzinfo=timezone.utc),
        'granule_list': ['S1?_*_00543A_????*'],
    }
    assert len(cmr_keywords) == 1
    assert cmr_keywords[0][0] == 'polygon[]'
