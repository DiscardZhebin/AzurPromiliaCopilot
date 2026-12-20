"""
Tests for P0-1b Stroll enhancements:
- 04:00 UTC+8 daily first-wave 5x shiny sweep detection (`stroll_is_first_wave`, `Census` tracking)
- Safe character-slot rotation for 100 m radar refresh (`stroll_radar_refresh`)
- UID-free per-plane coverage & active sighting JSON export (`stroll_export_coverage`)
"""
import json
from datetime import datetime

import numpy as np
import pytest

from module.config.config import Config
from module.config.config_file import ConfigFile
from tasks.combat.team import SIDE_PORTRAITS
from tasks.map.keywords import MapPlane
from tasks.map.route.record import SERVER_TZ
from tasks.stroll.census import Census, hours_since_daily_reset, server_date
from tasks.stroll.progress import StrollProgress
from tasks.stroll.stroll import KIBO_FRESH, Stroll
from tests.sim import SimDevice

VILLAGE = MapPlane.find(200000)


def _ts(year, month, day, hour, minute=0, second=0) -> float:
    return datetime(year, month, day, hour, minute, second, tzinfo=SERVER_TZ).timestamp()


class _StubJoystick:
    def __init__(self, is_down=False, action_point=None):
        self.is_down = is_down
        self.action_point = action_point
        self.taps = []

    def tap(self, point, **kwargs):
        self.taps.append(point)


class _StubMinimap:
    def __init__(self, plane=0, position=None):
        self.plane = plane
        self.position = position


class _StubDevice(SimDevice):
    def __init__(self):
        super().__init__()
        self.image = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.clicks = []

    def click(self, button, **kwargs):
        self.clicks.append(button)

    def click_record_remove(self, button):
        pass


def _make_stroll(tmp_path) -> Stroll:
    config = Config('template', task='Stroll')
    device = _StubDevice()
    stroll = Stroll(config, device=device, task='Stroll')
    stroll.__dict__['stroll_progress'] = StrollProgress(
        ConfigFile('test_account_uid12345', 'stroll', folder=str(tmp_path))
    )
    stroll.__dict__['stroll_census'] = Census(ConfigFile('test_account_uid12345', 'census', folder=str(tmp_path)))
    stroll.__dict__['minimap'] = _StubMinimap()
    stroll.__dict__['joystick'] = _StubJoystick()

    # Safe default HUD state: on page_main, out of combat, grounded, 3-char team (active 1, sides [2, 3])
    stroll.is_in_main = lambda interval=0: True
    stroll.is_auto_fighting = lambda: False
    stroll.is_field_combat = lambda: False
    stroll.is_combo = lambda: False
    stroll.is_flying = lambda: False
    stroll.is_fly_up_visible = lambda: False
    stroll.flight_stamina = lambda: None
    stroll.team_side_slots = lambda: [2, 3]
    stroll.team_active_slot = lambda sides=None: 1
    stroll.team_side_hp = lambda: [0.95, 0.90]
    return stroll


# ---------------------------------------------------------------------------
# 1. 04:00 First-Wave 5x Shiny Sweep Detection & Census Persistence
# ---------------------------------------------------------------------------

class TestFirstWaveDetection:
    def test_server_date_boundary_at_0400_utc8(self):
        assert server_date(_ts(2026, 12, 6, 3, 59, 59)) == '2026-12-05'
        assert server_date(_ts(2026, 12, 6, 4, 0, 0)) == '2026-12-06'
        assert server_date(_ts(2026, 12, 6, 23, 59, 59)) == '2026-12-06'
        assert hours_since_daily_reset(_ts(2026, 12, 6, 4, 30, 0)) == pytest.approx(0.5, abs=1e-4)
        assert hours_since_daily_reset(_ts(2026, 12, 6, 3, 30, 0)) == pytest.approx(23.5, abs=1e-4)

    def test_first_wave_tracks_daily_completion_across_0400_reset(self, tmp_path):
        stroll = _make_stroll(tmp_path)
        t_day1_0405 = _ts(2026, 12, 5, 4, 5)
        t_day1_1000 = _ts(2026, 12, 5, 10, 0)
        t_day2_0359 = _ts(2026, 12, 6, 3, 59)
        t_day2_0400 = _ts(2026, 12, 6, 4, 0)
        t_day2_0900 = _ts(2026, 12, 6, 9, 0)

        # Fresh census: post-04:00 first wave not done yet
        assert stroll.stroll_is_first_wave(now=t_day1_0405) is True

        # Mark completed on day 1 and persist to disk
        assert stroll.stroll_census.mark_first_wave_done(now=t_day1_0405) == '2026-12-05'
        stroll.stroll_census.save()

        # Reload census from disk to verify persistence
        reloaded = Census(ConfigFile('test_account_uid12345', 'census', folder=str(tmp_path)))
        stroll.__dict__['stroll_census'] = reloaded
        assert reloaded.first_wave_date == '2026-12-05'
        assert reloaded.first_wave_at == int(t_day1_0405)

        # Same server day (including 03:59 next calendar day before 04:00 reset) -> already done
        assert stroll.stroll_is_first_wave(now=t_day1_1000) is False
        assert stroll.stroll_is_first_wave(now=t_day2_0359) is False

        # At & after 04:00 reset on day 2 -> new first-wave 5x sweep pending!
        assert stroll.stroll_is_first_wave(now=t_day2_0400) is True
        assert stroll.stroll_is_first_wave(now=t_day2_0900) is True

    def test_first_wave_optional_window_hours(self, tmp_path):
        stroll = _make_stroll(tmp_path)
        assert stroll.stroll_is_first_wave(now=_ts(2026, 12, 6, 6, 0), window_hours=4) is True
        assert stroll.stroll_is_first_wave(now=_ts(2026, 12, 6, 8, 0), window_hours=4) is False

    def test_stroll_run_marks_first_wave_only_when_ground_swept(self, tmp_path, monkeypatch):
        import tasks.stroll.stroll as stroll_module
        from tests.stroll.test_task import FakeStroll

        monkeypatch.setattr(stroll_module, 'image_save', lambda file, image, **kwargs: None)
        monkeypatch.setattr(stroll_module, 'save_image', lambda image, file: None)

        # Case 1: no landings -> nothing swept -> first wave NOT falsely marked done
        cfg1 = Config('template', task='Stroll')
        s_empty = FakeStroll(cfg1, device=SimDevice(), task='Stroll').setup(tmp_path / 'empty', activated=set())
        s_empty.stroll_planes = lambda: [VILLAGE]
        s_empty.stroll_export_coverage = lambda *a, **kw: {}
        assert s_empty.stroll_is_first_wave() is True
        s_empty.run()
        assert s_empty.stroll_is_first_wave() is True

        # Case 2: real village sweep completes -> first wave marked done on Census
        glow_holder = [None]
        monkeypatch.setattr(
            stroll_module,
            'is_scan_fired',
            lambda image: bool(glow_holder[0].glow) and not setattr(glow_holder[0], 'glow', glow_holder[0].glow - 1),
        )
        cfg2 = Config('template', task='Stroll')
        s_full = FakeStroll(cfg2, device=SimDevice(), task='Stroll').setup(tmp_path / 'full')
        glow_holder[0] = s_full
        s_full.stroll_planes = lambda: [VILLAGE]
        exported = []
        s_full.stroll_export_coverage = lambda pid, **kw: exported.append(pid) or {}
        assert s_full.stroll_is_first_wave() is True
        s_full.run()
        assert s_full.stroll_is_first_wave() is False
        assert s_full.stroll_census.first_wave_done() is True
        assert VILLAGE.id in exported


# ---------------------------------------------------------------------------
# 2. Safe Character-Slot 100 m Radar Refresh
# ---------------------------------------------------------------------------

class TestRadarRefresh:
    def test_rotates_non_active_side_portraits_and_respects_cooldown(self, tmp_path):
        stroll = _make_stroll(tmp_path)
        stroll.stroll_scan_at = (100.0, 200.0)

        # First call taps SIDE_PORTRAITS[0] (slot 2) and does not force 集中
        assert stroll.stroll_radar_refresh(now=1000.0) is True
        assert stroll.nav_mount_hud_grace_until == 1001.5
        assert stroll.device.clicks == [SIDE_PORTRAITS[0]]
        assert stroll.stroll_scan_at == (100.0, 200.0)

        # Within the 3 s interval -> skipped
        assert stroll.stroll_radar_refresh(now=1002.9) is False
        assert stroll.nav_mount_hud_grace_until == 1001.5
        assert len(stroll.device.clicks) == 1

        # At 3 s -> rotates to SIDE_PORTRAITS[1] (slot 3)
        assert stroll.stroll_radar_refresh(now=1003.0) is True
        assert stroll.device.clicks == [SIDE_PORTRAITS[0], SIDE_PORTRAITS[1]]

        # Force overrides cooldown (still rotates cleanly)
        assert stroll.stroll_radar_refresh(now=1021.0, force=True) is True
        assert stroll.device.clicks[-1] == SIDE_PORTRAITS[0]
        # Never clicks anything outside SIDE_PORTRAITS (never attack/skill)
        assert all(c in SIDE_PORTRAITS for c in stroll.device.clicks)

    def test_uses_second_finger_joystick_tap_when_joystick_held(self, tmp_path):
        stroll = _make_stroll(tmp_path)
        stroll.joystick.is_down = True
        assert stroll.stroll_radar_refresh(now=1000.0) is True
        assert stroll.device.clicks == []
        assert len(stroll.joystick.taps) == 1
        b = SIDE_PORTRAITS[0].button
        assert stroll.joystick.taps[0] == ((b[0] + b[2]) // 2, (b[1] + b[3]) // 2)

    def test_blocked_when_not_on_page_main_or_no_image(self, tmp_path):
        stroll = _make_stroll(tmp_path)
        stroll.is_in_main = lambda interval=0: False
        assert stroll.stroll_radar_refresh(now=1000.0) is False
        assert stroll.device.clicks == []

        stroll.is_in_main = lambda interval=0: True
        stroll.device.image = None
        assert stroll.stroll_radar_refresh(now=1000.0) is False
        assert stroll.device.clicks == []

    @pytest.mark.parametrize('attr', ['is_auto_fighting', 'is_field_combat', 'is_combo'])
    def test_blocked_during_combat(self, tmp_path, attr):
        stroll = _make_stroll(tmp_path)
        setattr(stroll, attr, lambda: True)
        assert stroll.stroll_radar_refresh(now=1000.0) is False
        assert stroll.device.clicks == []

    def test_blocked_near_protected_shiny_kibo(self, tmp_path):
        stroll = _make_stroll(tmp_path)
        stroll.stroll_plane_id = VILLAGE.id
        stroll.minimap.plane = VILLAGE.id
        stroll.minimap.position = (100.0, 100.0)
        stroll.stroll_census.add(VILLAGE.id, 'special_kibo', (110.0, 100.0))
        assert stroll.stroll_radar_refresh(now=1000.0) is False
        assert stroll.device.clicks == []

    def test_flight_takeoff_and_low_stamina_do_not_block(self, tmp_path):
        s = _make_stroll(tmp_path)
        s._nav_takeoff = True
        s._nav_dismounting = True
        s.joystick.action_point = (1070, 410)
        s.nav_flying = False
        s.is_flying = lambda: True
        s.is_fly_up_visible = lambda: True
        s.flight_stamina = lambda: 0.15
        assert s.stroll_radar_refresh(now=1000.0) is True
        assert len(s.device.clicks) == 1

    def test_blocked_when_no_non_active_slot_visible_and_prefers_healthy_side(self, tmp_path):
        s = _make_stroll(tmp_path)
        s.team_side_slots = lambda: [None, None]
        assert s.stroll_radar_refresh(now=1000.0) is False

        # Only active slot shown -> skip
        s.team_side_slots = lambda: [1, None]
        s.team_active_slot = lambda sides=None: 1
        assert s.stroll_radar_refresh(now=1000.0) is False

        # HP is ignored: the downed top slot is still the first in the rotation
        s.team_side_slots = lambda: [2, 3]
        s.team_side_hp = lambda: [None, 0.9]
        assert s.stroll_radar_refresh(now=1000.0) is True
        assert s.device.clicks == [SIDE_PORTRAITS[0]]


# ---------------------------------------------------------------------------
# 3. UID-free Coverage & Sighting JSON Export
# ---------------------------------------------------------------------------

class TestCoverageExport:
    def test_export_coverage_schema_sightings_and_uid_free(self, tmp_path):
        stroll = _make_stroll(tmp_path)
        now = int(_ts(2026, 12, 6, 4, 30))
        out_file = tmp_path / 'coverage.json'

        # Record scans on village + active shiny, active rare, expired shiny, and a chest
        stroll.stroll_progress.start(100.0, True, now=now - 300)
        stroll.stroll_progress.add_scan(VILLAGE.id, (0.0, 0.0), now=now - 120)
        stroll.stroll_progress.add_scan(VILLAGE.id, (40.0, 30.0), now=now - 60)

        stroll.stroll_census.add(VILLAGE.id, 'special_kibo', (12.5, -34.0), now=now - 100)
        stroll.stroll_census.add(VILLAGE.id, 'rare_kibo', (55.0, 22.0), now=now - 50)
        # Expired sighting (> 24h old) and chest must not appear in active shiny/rare sightings
        stroll.stroll_census.add(VILLAGE.id, 'special_kibo', (99.0, 99.0), now=now - KIBO_FRESH - 10)
        stroll.stroll_census.add(VILLAGE.id, 'chest', (5.0, 5.0), now=now - 30)

        payload = stroll.stroll_export_coverage(VILLAGE.id, path=out_file, now=now)
        assert out_file.exists()
        raw_text = out_file.read_text(encoding='utf-8')
        loaded = json.loads(raw_text)
        assert loaded == payload

        # Strictly UID-free: no uid or config name leaked
        assert 'uid' not in raw_text.lower()
        assert 'test_account' not in raw_text

        # Top-level schema & first-wave status
        assert loaded['version'] == 1
        assert loaded['updated_at'] == now
        assert loaded['server_date'] == '2026-12-06'
        assert loaded['first_wave'] == {
            'is_first_wave': True,
            'completed': False,
            'completed_date': '',
            'completed_at': 0,
        }

        # Per-plane coverage & sightings
        plane = loaded['planes'][str(VILLAGE.id)]
        assert plane['plane_id'] == VILLAGE.id
        assert plane['plane_name'] == VILLAGE.cn
        assert 0.0 < plane['coverage_ratio'] <= 1.0
        assert plane['visited_cells_count'] > 0
        assert plane['total_ground_cells'] >= plane['visited_cells_count']
        assert len(plane['visited_cells']) > 0
        assert plane['scans_count'] == 2
        assert plane['shiny_count'] == 1
        assert plane['rare_count'] == 1
        assert len(plane['sightings']) == 2
        assert {s['kind'] for s in plane['sightings']} == {'special_kibo', 'rare_kibo'}
        for s in plane['sightings']:
            assert {'kind', 'label', 'x', 'z', 'first_seen', 'last_seen', 'count'} <= set(s.keys())

        # Export another plane (merges into existing snapshot) after marking first-wave done
        stroll.stroll_census.mark_first_wave_done(now=now)
        merged = stroll.stroll_export_coverage(100000, path=out_file, now=now + 10)
        assert str(VILLAGE.id) in merged['planes']
        assert '100000' in merged['planes']
        assert merged['first_wave']['completed'] is True
        assert merged['first_wave']['is_first_wave'] is False
        assert merged['first_wave']['completed_date'] == '2026-12-06'

    def test_export_coverage_handles_unknown_plane_gracefully(self, tmp_path):
        stroll = _make_stroll(tmp_path)
        out_file = tmp_path / 'coverage_unknown.json'
        payload = stroll.stroll_export_coverage(999999, path=out_file, now=1765000000)
        assert payload['planes']['999999']['coverage_ratio'] == 0.0
        assert payload['planes']['999999']['visited_cells'] == []

    def test_stroll_map_respects_deadline(self, tmp_path):
        import time
        from alasio.base.timer import Timer
        from tasks.map.keywords import MapPlane

        stroll = _make_stroll(tmp_path)
        stroll.stroll_teleports = lambda plane, recheck=False: []
        stroll.stroll_kibo_scan = lambda plane: None
        stroll.stroll_plan = lambda plane, tps: (_ for _ in ()).throw(AssertionError('should stop before planning'))
        plane = MapPlane.find(100000)
        expired = Timer(0).start()
        assert stroll.stroll_map(plane, deadline=expired) is False
        assert stroll.stroll_map(plane, deadline=time.time() - 1.0) is False

    def test_nav_fly_track_add_records_coverage_and_scans_without_polluting_walk_grid(self, tmp_path):
        from types import SimpleNamespace
        stroll = _make_stroll(tmp_path)
        stroll.stroll_plane_id = 100000
        stroll.minimap = SimpleNamespace(plane=100000, position=(10.0, 20.0))
        stroll._nav_track = {}
        stroll.config.Stroll.Scan = True
        stroll.config.Stroll.Census = False
        stroll.config.Stroll.RadarRefresh = False
        scanned = []
        met = []
        stroll.stroll_scan_step = lambda pos: scanned.append(pos)
        stroll.stroll_kibo_meet = lambda pos: met.append(pos)

        stroll.nav_fly_track_add((10.0, 20.0))
        stroll.nav_fly_track_add((45.0, 60.0))

        # Aerial fixes record stroll coverage, trigger 100m scan & shiny guard, and NEVER pollute WalkGrid
        assert scanned == [(10.0, 20.0), (45.0, 60.0)]
        assert met == [(10.0, 20.0), (45.0, 60.0)]
        assert len(stroll.stroll_progress.plane(100000)['track']) >= 1
        assert stroll._nav_track == {}
