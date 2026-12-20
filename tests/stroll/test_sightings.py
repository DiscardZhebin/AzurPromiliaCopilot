"""Shiny recall first: grouping the report must never rewrite a protection point or veto a first alert."""
import math
from types import SimpleNamespace

import pytest

from module import notify
from tasks.map.minimap import shiny
from tasks.stroll.progress import StrollProgress
from tasks.stroll.sightings import group_reports, map_reports, record_frame
from tests.stroll.test_shiny_sweep import _make_stroll


def _ray(px, pz, x, z):
    return [px, pz, x, z, (x - px) * 1.4357, (pz - z) * 1.4357, 0.8]


def test_valley_rim_projections():
    # 12-13, 10:07:50 to 10:11:24. First two rays alone are not proof.
    tracks = []
    for t, ray in zip([0, 15, 44, 165, 214], [
        (435.5, -141, 456.7, -176), (448.9, -186.3, 476.3, -211.6), (530.3, -273.9, 505.5, -245.6),
        (398.7, -255.9, 435.2, -238.7), (557.5, -197.3, 520.2, -207.3),
    ]):
        assert record_frame(tracks, [_ray(*ray)], t)
    assert len(group_reports(tracks[:2])) == 2
    group, = group_reports(tracks)
    assert group['ids'] == list(range(5))
    assert group['point'] == pytest.approx((481.4, -217.2), abs=0.5)
    assert len(tracks) == 5


def test_never_join_two_simultaneous_icons_or_parallel_bearings():
    tracks = []
    assert record_frame(tracks, [_ray(0, 0, 40, 0), _ray(0, 0, 40, 9)], 1) == [0, 1]
    assert record_frame(tracks, [_ray(0, 0, 40, 4)], 1.1) == [2]  # ambiguous match
    assert len(group_reports(tracks)) == 3
    tracks = []
    for t in range(5):
        record_frame(tracks, [_ray(0, 15 * t, 40, 15 * t)], 10 * t)
    assert len(group_reports(tracks)) == 5


def test_south_single_direction_not_forced_into_neighbour():
    tracks = []
    for t, ray in enumerate([(-175.2, -700.9, -175, -740.8), (-107.6, -786.6, -140.8, -768),
                             (-101.9, -740, -139.2, -732.5), (-43, -793, -79.6, -781.3)]):
        record_frame(tracks, [_ray(*ray)], t * 10)
    assert len(group_reports(tracks)) == 4


@pytest.fixture
def sweep(tmp_path, monkeypatch):
    main = _make_stroll(tmp_path)
    main.stroll_progress.start(100, False)
    main.minimap.plane = main.stroll_plane_id = 100000
    main.minimap.position = (0., 0.)
    main._test_captures = []
    main.stroll_capture = lambda name, **kw: main._test_captures.append(name) or f'{name}.png'
    main.bigmap_open = lambda: pytest.fail('must not leave the HUD')
    sent = []
    monkeypatch.setattr(notify, 'notify_shiny', lambda cfg, **kw: sent.append(kw) or True)
    scan = shiny.ShinyScan(best=(52, 0, .8, 52), hits=[(52, 0, .8)])
    monkeypatch.setattr(shiny, 'scan_minimap_special', lambda image: scan)
    return main, sent, scan


def test_new_shiny_keeps_one_detection_hud_shot(sweep):
    main, _, _ = sweep

    main.stroll_shiny_look((0, 0))
    assert len(main._test_captures) == 1
    assert main._test_captures[0].endswith('_special_kibo_minimap')
    track = main.stroll_progress.plane(main.stroll_plane_id)['shiny_tracks'][0]
    assert track['minimap_shot'].endswith('.png')

    # The same continuously observed icon must not create another HUD frame.
    main.stroll_shiny_look((1, 0))
    assert len(main._test_captures) == 1


def test_first_alert_per_icon_not_per_census_row(sweep):
    main, sent, scan = sweep
    scan.hits.append((52, 15, .85))
    pid = main.stroll_plane_id
    main.stroll_census.add(pid, 'special_kibo', (36, 0), now=main.stroll_progress.started - 100)
    main.stroll_shiny_look((0, 0))
    assert len(sent) == 2 and all(not call['deduplicate'] for call in sent)
    assert all(not call.get('screenshot') for call in sent)
    assert math.dist(sent[0]['position'], sent[1]['position']) < 20
    assert main.config.StrollSpecialKibo.Value == 2
    main.stroll_progress = StrollProgress(main.stroll_progress.file)
    main.stroll_shiny_look((1, 0))
    main.stroll_kibo_meet((1, 0))
    assert len(sent) == 2 and main.stroll_kibo_guard()
    assert [len(t['samples']) for t in main.stroll_progress.plane(pid)['shiny_tracks']] == [2, 2]
    main.stroll_progress.start(100, False, now=main.stroll_progress.started + 1)
    main.stroll_shiny_look((0, 0))
    assert len(sent) == 4


def test_lost_fix_and_departure_do_not_use_stale_position(sweep):
    main, sent, scan = sweep
    main.ui_goto_main = lambda: True
    main.minimap.update = lambda *a, **kw: SimpleNamespace(position=None)
    main.stroll_shiny_now('before teleport')
    assert len(sent) == 1 and sent[0]['position'] is None
    assert not main.stroll_census.rows(100000) and main.stroll_kibo_guard()
    scan.hits = [(0, -50, .8)]
    main.nav_no_fix()
    assert len(sent) == 2 and not main.stroll_progress.track(100000)
    main.stroll_shiny_look((0, 0))
    assert len(sent) == 3 and sent[-1]['position'] is not None


def test_sample_before_radar_and_on_every_fix(sweep):
    main, sent, scan = sweep
    main.config.Stroll.RadarRefresh = True
    main.config.Stroll.Census = main.config.Stroll.Scan = False
    counts = []
    main.stroll_radar_refresh = lambda: counts.append(len(sent))
    main.nav_fly_track_add((0, 0))
    scan.hits = [(-52, 0, .8)]
    main.nav_track_add((0, 0))
    assert counts == [1, 2]


def test_push_cache_does_not_swallow_neighbours_or_followup_location(monkeypatch):
    sent = []
    monkeypatch.setattr(notify, 'handle_notify', lambda cfg, **kw: sent.append(kw) or True)
    for position in (None, (0, 0), (10, 0)):
        assert notify.notify_shiny('provider: test', label='异色奇波', position=position, deduplicate=False)
    assert len(sent) == 3


def test_blink_keeps_continuation_and_export_keeps_evidence(sweep, tmp_path):
    main, sent, scan = sweep
    scan.hits = [(61, 0, .8)]
    main.stroll_shiny_look((0, 0))
    assert main.stroll_kibo_guard()  # Rim projection outside the 40 m census radius
    scan.hits = []
    main.stroll_shiny_look((0, 0))
    scan.hits = [(62, 0, .85)]
    main.stroll_shiny_look((0, 0))
    assert len(sent) == 1
    data = main.stroll_export_coverage(100000, path=tmp_path / 'coverage.json')['planes']['100000']
    assert data['shiny_count'] == 1  # same protection point
    assert data['sweep_shiny_count'] == 1
    assert [g['ids'] for g in data['sweep_shiny_candidates']] == [[1]]
    assert data['sweep_shiny_reports'][0]['hits'] == 2
    assert 'masked.png' not in str(data)


def test_fast_capture_keeps_pixels_except_uid(tmp_path):
    import cv2
    import numpy as np
    from tasks.stroll.stroll import UID_AREA

    main = _make_stroll(tmp_path)
    main.stroll_capture_dir = lambda name: str(tmp_path)
    image = np.random.default_rng(42).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    main.device.image = image.copy()
    path = main.stroll_capture('special_kibo')
    assert np.array_equal(image, main.device.image)
    x1, y1, x2, y2 = UID_AREA
    image[y1:y2, x1:x2] = 0
    assert np.array_equal(cv2.imread(path)[:, :, ::-1], image)


def test_rim_follows_flying_player_and_expires():
    tracks, active = [], []
    for t in range(4):
        x = t * 12
        fresh = record_frame(tracks, [_ray(x, 0, x + 40, 0)], t, active)
        assert fresh == ([0] if t == 0 else [])
    assert record_frame(tracks, [_ray(36, 0, 76, 0)], 9, active) == [1]
    assert record_frame(tracks, [_ray(36, 0, 36, 40)], 9.5, active) == [2]
    assert record_frame(tracks, [_ray(300, 0, 300, 40)], 10, active) == [3]


def test_one_pass_can_supply_bearings_and_merge_later_revisit():
    tracks = []
    for t, z in enumerate(range(-60, 61, 12)):
        scale = 40 / math.hypot(60, z)
        record_frame(tracks, [_ray(-60, z, -60 + scale * 60, z * (1 - scale))], t)
    assert len(tracks) == 1
    record_frame(tracks, [_ray(0, 70, 0, 30)], 2400)
    group, = group_reports(tracks)
    assert group['fitted'] and group['point'] == pytest.approx((0, 0))
    assert group['ids'] == [0, 1]


def test_capture_map_between_legs_once_and_no_pin_without_fix(sweep):
    main, sent, scan = sweep
    main.stroll_shiny_look(None)
    main.stroll_shiny_maps()
    main.stroll_shiny_look((0, 0))
    main.stroll_shiny_look((1, 0))
    calls = []
    main.stroll_shiny_pin = lambda points: calls.append(points) or {p: 'map.png' for p in points}
    main.stroll_shiny_maps()
    main.stroll_progress = StrollProgress(main.stroll_progress.file)
    main.stroll_shiny_maps()
    assert calls == [[sent[-1]['position']]]
    assert main.stroll_progress.plane(100000)['shiny_tracks'][-1]['map_shot'] == 'map.png'


def test_failed_map_only_retries_once(sweep):
    main, _, _ = sweep
    calls = []
    main.stroll_shiny_pin = lambda points: calls.append(points) or {}
    main.stroll_shiny_look((0, 0))
    for _ in range(3):
        main.stroll_shiny_maps()
    assert len(calls) == 2


def test_resume_reviews_only_old_arrow_shots_and_preserves_ids(sweep, tmp_path):
    import cv2
    import numpy as np

    main, _, scan = sweep
    main.stroll_capture_dir = lambda name: str(tmp_path)
    scan.hits = []
    path = tmp_path / 'old.png'
    cv2.imwrite(str(path), np.zeros((720, 1280, 3), dtype=np.uint8))
    state = main.stroll_progress.plane(100000)
    tracks = state['shiny_tracks'] = []
    for t, x in enumerate((8, 8, 40)):
        record_frame(tracks, [_ray(0, 0, x, 0)], t * 10)
        tracks[-1]['shot'] = 'missing.png' if t == 1 else str(path)
    main.stroll_review_shiny()
    assert [r['ids'] for r in main.stroll_shiny_reports(100000)] == [[1], [2]]
    assert len(tracks) == 3 and path.exists()


def test_close_positions_outweigh_lingering_rim_bearings():
    samples = [_ray(-20, 0, 0, 1), _ray(0, 20, 1, 0), _ray(20, 0, 0, -1)]
    for z in range(40, 171, 10):
        samples.append(_ray(0, z, 1, z - 40))
    track = {'first': 0, 'last': 20, 'samples': samples}
    report, = group_reports([track])
    assert report['fitted'] and report['point'] == pytest.approx((0, 0))


def _fixed_track(t, x=0):
    return {'first': t, 'last': t + 2, 'samples': [
        _ray(x - 20, 0, x, 0), _ray(x, 20, x, 0), _ray(x + 20, 0, x, 0)]}


def test_map_pins_keep_simultaneous_icons_and_ambiguous_bearings_separate():
    tracks = [_fixed_track(0), _fixed_track(0, 4)]
    record_frame(tracks, [_ray(-80, 0, -40, 0)], 10)
    # Ambiguous rim point: do not quietly pick one of two nearby icons.
    assert len(map_reports(tracks)) == 3
    assert len(map_reports([_fixed_track(0), _fixed_track(10, 4)])) == 1
    assert len(map_reports([_fixed_track(0), _fixed_track(10, 10)])) == 2


def test_map_pin_reuses_fit_for_rim_revisits_but_not_opposite_direction(sweep):
    main, _, _ = sweep
    tracks = main.stroll_progress.plane(100000)['shiny_tracks'] = [_fixed_track(0)]
    tracks[0].update(map_shot='existing.png', map_fitted=True)
    for t, x in enumerate([-80, -65, -55], 1):
        record_frame(tracks, [_ray(x, 5, x + 40, 5)], t * 10)
        tracks[-1]['map_pending'] = True
    main.stroll_shiny_maps()  # must not reopen the map for the three rim observations
    assert not any(t.get('map_pending') for t in tracks)
    record_frame(tracks, [_ray(-80, 0, -120, 0)], 50)
    assert len(map_reports(tracks)) == 2


def test_map_pin_upgrade_archives_only_after_success(sweep, tmp_path):
    main, _, _ = sweep
    main.stroll_capture_dir = lambda name: str(tmp_path / ('shiny' if 'special_kibo' in name else 'other'))
    folder = tmp_path / 'shiny'
    folder.mkdir()
    old = folder / '20261214_112424_100000_-40_0_special_kibo_map.png'
    old.write_bytes(b'projection')
    tracks = main.stroll_progress.plane(100000)['shiny_tracks'] = []
    record_frame(tracks, [_ray(-80, 0, -40, 0)], 0)
    tracks[0].update(map_shot=str(old), map_fitted=False)
    tracks.append(dict(_fixed_track(10), map_pending=True))
    main.stroll_shiny_pin = lambda points: {}
    main.stroll_shiny_maps()
    assert old.is_file() and tracks[1]['map_pending']
    new = folder / '20261214_112528_100000_0_0_special_kibo_map.png'
    new.write_bytes(b'fitted')
    main.stroll_shiny_pin = lambda points: {p: str(new) for p in points}
    main.stroll_shiny_maps()
    assert list(folder.iterdir()) == [new]
    assert (tmp_path / 'other' / 'superseded' / old.name).read_bytes() == b'projection'
    assert tracks[1]['map_shot'] == str(new) and tracks[1]['map_fitted']
