"""
全图逛街 (Stroll): a tool that sweeps every map the account can reach once, a disc of R metres (集中's range, 100 m)
carried over all of its ground, then turns itself off. Interrupted, the next run goes on where it stopped.

Per map (planner.py, ground.py):
1. The account's teleports of the map are read on the big map (activated ones stay so, locked ones until the daily
   reset): its landings, and its fog (a region opens with its 星脉节点).
2. The plan covers the ground the landings' parts reach outside the fog; what it cannot reach is listed with why.
   The character rides along the lanes; with 集中 on it is used every SCAN_STEP metres on the way (a tap with the
   second finger while the joystick is held, the glow of the button confirms it), with 集中 off the disc is carried
   along as it is. Fights on the way are FieldCombat's (only what attacks: nothing is sought), dialogs and popups go
   to the standard handling, nothing is gathered or opened. Special and rare kibo (稀有 / 珍迹, the owner's rule) are
   never attacked. 稀有奇波 is read from the minimap on each navigation frame; it is not drawn on the big map.
   珍迹奇波 is optional (Stroll.RareScan): the big map is opened for it when a map starts and every KIBO_RESCAN
   seconds. Each one is logged and recorded in the census, and within PROTECTED_M of one a fight does not stop
   the walk, it rides on.
3. After every leg the progress is saved (ConfigFile 'stroll'): legs done, where 集中 was used, the fixes walked,
   the points not reached. A point the walk does not get to (stuck, no way, a lost fight) is logged with a masked
   capture, the leg goes on from its next point; when the plan is through, what the first round missed is planned
   once more, away from the points that failed.
4. What was swept is counted from the fixes and scans the run really got, reported against the plan, and shown on
   the dashboard as the swept share of the map's ground.

SRC's PlannerScan and ALAS's tools (one-shot tasks of the 工具 menu) are the model: run() does the job once; the
scheduler path is the switch: on, it runs at the next chance and turns itself off when the sweep is complete.
"""
import json
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np

from alasio.base.image.imfile import image_save
from alasio.base.scheduler.task_entry import alasio_task
from alasio.base.timer import Timer, getnow
from alasio.ext import env
from alasio.ext.cache import cached_property
from alasio.logger import logger

from assets.stroll.asset import STROLL_SCAN
from module.config.config_file import ConfigFile
from tasks.chest.indicator import chest_indicators, indicator_position
from tasks.combat.field import FieldCombat, FieldWorldGuard
from tasks.combat.team import SIDE_PORTRAITS
from tasks.map.control.state import NavState
from tasks.map.control.waypoint import GotoController
from tasks.map.keywords import MapPlane, Teleport
from tasks.map.resource.resource import distance
from tasks.map.route.objects import load_objects
from tasks.map.route.planner import RouteStop, route_points
from tasks.map.world.world import World
from tasks.stroll.census import (
    CENSUS_MERGE, CENSUS_SNAP, KIBO_KINDS, PROTECTED_KINDS, PROTECTED_M, Census,
    hours_since_daily_reset, server_date,
)
from tasks.stroll.draw import draw_plan, save_image
from tasks.stroll.ground import (
    REASONS, account_reach, fogged_regions, gate_name, map_ground, plane_landings, region_gate, star_nodes)
from tasks.stroll.planner import SCAN_STEP, StrollPlan, plan_key, plan_stroll
from tasks.stroll.progress import LEG_DONE, REPLAN, StrollProgress
from tasks.stroll.scan import SCAN_BUTTON, is_scan_fired
from tasks.stroll.sightings import group_reports, map_reports, record_frame

# Maps with walk grids, in the order they are swept
STROLL_PLANES = (100000, 101000, 200000)
# Dashboard record of each map: the swept share of its ground in percent
STROLL_DASHBOARD = {100000: 'StrollValley', 101000: 'StrollCity', 200000: 'StrollVillage'}
# "UID:xxxxxxxxxxx" at the bottom left of every page, blacked out in the captures of failed legs (as
# dev_tools/collect.py does for the golden tests)
UID_AREA = (100, 694, 240, 720)
# Lossless but fast: do not block the navigation loop for high-compression PNG encoding.
CAPTURE_PNG = [cv2.IMWRITE_PNG_COMPRESSION, 1]
# Results of a leg besides LEG_DONE
LEG_LOCKED = 'locked'
# Metres a chest indicator reaches (world_entity_tips: 30 on the ground, 40 in the air)
CENSUS_RANGE = 40
# Seconds a sighting keeps the ground around it free of fights: a 异色 kibo stays up to a day (its pami letter lasts
# 86400 s), a 珍迹 one until the Monday / Thursday refresh
KIBO_FRESH = 86400
# What the owner calls them in the log
KIBO_NAMES = {'special_kibo': '异色奇波', 'rare_kibo': '珍迹奇波'}


def data_chest(plane, position):
    """
    Returns:
        tuple[int, tuple]: Object id and position of the chest of the map data within CENSUS_SNAP metres of a position,
            0 and the position if none
    """
    best, best_distance = None, CENSUS_SNAP
    for row in load_objects(plane).rows('chest'):
        d = math.hypot(row[0] - position[0], row[1] - position[1])
        if d <= best_distance:
            best, best_distance = row, d
    if best is None:
        return 0, position
    return int(best[3]), (float(best[0]), float(best[1]))


class Stroll(FieldWorldGuard, FieldCombat, World):
    # Metres from the end of a leg that count as arrived
    STROLL_ARRIVE = 6.
    # Seconds a tap of 集中 waits for the glow of the button, taps of one scan at most
    SCAN_CONFIRM = 1.2
    SCAN_TRIES = 3
    # Progress is saved every this many scans during a leg too
    SCAN_SAVE = 10
    # A walk on from the leg before starts with the planned way when the character is this close to where it starts
    STROLL_REJOIN = 30.
    # Points of a leg not reached before the leg is given up
    STROLL_LEG_FAILURES = 3
    # Local trouble spots for this sweep only, not permanent obstacles on the walk grid.
    STROLL_STUCK_RADIUS = 18.
    # Big map checks of a map that could not be read in a row before its other teleports are left unread
    STROLL_UNREAD = 2
    # Seconds between two looks for chest indicators on a walk, a look is about 40 ms
    CENSUS_LOOK = 2.
    # Seconds between two looks for 珍迹奇波 on the big map during a map, when RareScan is on
    KIBO_RESCAN = 1800
    # Only throttle negative diagnostic lines, not the HUD checks themselves.
    SHINY_LOOK = 1.0
    _shiny_guard_until = 0.
    # Minimum seconds between safe character-slot rotations to refresh the 100 m radar scan CD
    RADAR_REFRESH_CD = 3.0
    # Optional cap on hours after 04:00 UTC+8 for the first-wave window; None = eligible until completed today
    FIRST_WAVE_WINDOW_HOURS = None

    @cached_property
    def stroll_progress(self):
        return StrollProgress(ConfigFile(self.config, 'stroll'))

    @cached_property
    def stroll_census(self):
        return Census(ConfigFile(self.config, 'census'))

    @cached_property
    def stroll_census_timer(self):
        return Timer(self.CENSUS_LOOK)

    @cached_property
    def stroll_shiny_timer(self):
        return Timer(self.SHINY_LOOK)

    # Where 集中 was last used (confirmed), None if not yet in this run
    stroll_scan_at = None
    # A tap of 集中 waiting for its glow: (time, position, tries), None if none
    stroll_scan_tap = None
    # The leg before failed: the next one starts from a landing, walking on from a stuck spot gets stuck again
    stroll_trapped = False
    # Last safe character-slot rotation time & rotating side-portrait index for 100 m radar refresh
    _stroll_radar_at = 0.0
    _stroll_radar_index = 0

    @cached_property
    def stroll_teleport_failed(self):
        # Teleports that did not teleport in this run: not read again in it, whatever the big map shows
        return set()
    # Plane whose fixes go to the track, 0 while none is swept
    stroll_plane_id = 0

    """
    Options
    """

    @property
    def stroll_radius(self):
        return float(self.config.Stroll.Radius)

    @property
    def stroll_scan(self):
        return bool(self.config.Stroll.Scan)

    @property
    def stroll_census_on(self):
        return bool(self.config.Stroll.Census)

    @property
    def stroll_radar_refresh_on(self):
        return bool(getattr(self.config.Stroll, 'RadarRefresh', False))

    @property
    def stroll_rare_scan(self):
        # 珍迹奇波 on the big map. Off by default: 稀有奇波 is the minimap look, not this scan.
        return bool(getattr(self.config.Stroll, 'RareScan', False))

    def stroll_is_first_wave(self, now=None, window_hours=None):
        """
        Identify whether the high-value post-04:00 UTC+8 daily first-wave (5x shiny rate) sweep
        window is currently pending for today (tracked on `Census`).

        Args:
            now (float | None): Unix timestamp (defaults to `time.time()`)
            window_hours (float | None): Optional max hours after 04:00 UTC+8; None keeps the
                first-wave window open until today's sweep completes

        Returns:
            bool: True if today's post-04:00 first-wave 5x sweep has not yet been completed
        """
        if self.stroll_census.first_wave_done(now=now):
            return False
        limit = self.FIRST_WAVE_WINDOW_HOURS if window_hours is None else window_hours
        if limit is not None and hours_since_daily_reset(now=now) >= float(limit):
            return False
        return True

    def stroll_radar_refresh(self, cooldown=None, now=None, force=False):
        """
        Rotate in a benched party member on a fixed interval.

        Called on every position fix while strolling. A swap actually happens only when
        RADAR_REFRESH_CD has elapsed, and only two situations skip it: combat, and standing
        within PROTECTED_M of a special or rare kibo already on the census. HP, flight and
        stamina are not checked. Does not press 集中.

        Never clicks attack, skill, or ultimate.

        Returns:
            bool: True if a non-active party slot was tapped, False if skipped
        """
        ts = time.time() if now is None else float(now)
        cd = self.RADAR_REFRESH_CD if cooldown is None else float(cooldown)
        if not force and self._stroll_radar_at and (ts - self._stroll_radar_at) < cd:
            return False
        if self.device.image is None:
            return False
        if not self.is_in_main():
            return False
        if self.is_auto_fighting() or self.is_field_combat() or self.is_combo():
            return False
        if self.stroll_kibo_guard():
            return False

        sides = self.team_side_slots()
        active = self.team_active_slot(sides)
        candidates = [
            i for i, slot in enumerate(sides[:len(SIDE_PORTRAITS)])
            if slot is not None and (active is None or slot != active)
        ]
        if not candidates:
            return False
        start = self._stroll_radar_index % len(SIDE_PORTRAITS)
        chosen = min(candidates, key=lambda i: (i - start) % len(SIDE_PORTRAITS))
        portrait = SIDE_PORTRAITS[chosen]
        if getattr(self.joystick, 'is_down', False):
            b = portrait.button
            self.joystick.tap(((b[0] + b[2]) // 2, (b[1] + b[3]) // 2))
        else:
            self.device.click(portrait)
            self.device.click_record_remove(portrait)
        self._stroll_radar_index = (chosen + 1) % len(SIDE_PORTRAITS)
        self._stroll_radar_at = ts
        self.nav_mount_hud_grace_until = ts + 1.5
        logger.info(f'Stroll: radar refresh tapped slot {sides[chosen]} (side {chosen}, active={active})')
        return True

    def stroll_export_coverage(self, plane_id, path=None, now=None, heatmap_cell_m=20.0):
        """
        Write a clean, UID-free JSON snapshot (`log/stroll/coverage.json` or `path`) containing
        per-plane visited cells / coverage ratio, active shiny & rare sightings (coordinates +
        timestamps), and daily 04:00 first-wave status for dashboard / heatmap visualization.

        Args:
            plane_id (int | MapPlane): Map plane id or MapPlane instance
            path (str | os.PathLike | None): Custom JSON output path (defaults to `log/stroll/coverage.json`)
            now (float | None): Unix timestamp (defaults to `time.time()`)
            heatmap_cell_m (float): Grid bin size in metres for `visited_cells` heatmap coordinates

        Returns:
            dict: The exported snapshot payload
        """
        ts = int(time.time() if now is None else now)
        pid = plane_id.id if isinstance(plane_id, MapPlane) else int(plane_id)
        plane = MapPlane.instances.get(pid)
        out_path = os.fspath(path) if path is not None else os.path.join(
            str(env.PROJECT_ROOT), 'log', 'stroll', 'coverage.json'
        )

        existing_planes = {}
        if os.path.exists(out_path):
            try:
                with open(out_path, encoding='utf-8') as f:
                    prev = json.load(f)
                if isinstance(prev, dict) and isinstance(prev.get('planes'), dict):
                    existing_planes = dict(prev['planes'])
            except Exception:
                existing_planes = {}

        progress = self.stroll_progress
        radius, scan = self.stroll_radius, self.stroll_scan
        try:
            ground = map_ground(pid)
            swept = progress.swept(pid, radius, scan)
            visited_mask = swept & ground.ground
            visited_count = int(np.count_nonzero(visited_mask))
            total_count = int(np.count_nonzero(ground.ground))
            coverage_ratio = float(visited_count / total_count) if total_count else 1.0
            step = max(1, int(round(float(heatmap_cell_m) / ground.cell))) if heatmap_cell_m else 1
            h, w = visited_mask.shape
            bh, bw = -(-h // step), -(-w // step)
            if step == 1:
                binned = visited_mask
            else:
                padded = np.zeros((bh * step, bw * step), bool)
                padded[:h, :w] = visited_mask
                binned = padded.reshape(bh, step, bw, step).any(axis=(1, 3))
            ys, xs = np.nonzero(binned)
            visited_cells = [[int(x), int(y)] for x, y in zip(xs.tolist(), ys.tolist())]
            cell_size_m = float(ground.cell)
            eff_heatmap_m = float(ground.cell * step)
            heatmap_shape = [int(bh), int(bw)]
            origin = [float(ground.origin[0]), float(ground.origin[1])]
        except FileNotFoundError:
            visited_count = 0
            total_count = 0
            coverage_ratio = 0.0
            visited_cells = []
            cell_size_m = 0.0
            eff_heatmap_m = float(heatmap_cell_m or 0.0)
            heatmap_shape = [0, 0]
            origin = [0.0, 0.0]

        census = self.stroll_census
        since = ts - KIBO_FRESH
        sightings = []
        for kind in PROTECTED_KINDS:
            for row in census.rows(pid, kind, since=since):
                sightings.append({
                    'kind': row[0],
                    'label': KIBO_NAMES.get(row[0], row[0]),
                    'x': float(row[1]),
                    'z': float(row[2]),
                    'first_seen': int(row[3]),
                    'last_seen': int(row[4]),
                    'count': int(row[5]),
                })
        sightings.sort(key=lambda s: (-s['last_seen'], s['kind'], s['x'], s['z']))

        # Keep the original 24 h protection-point counts for older readers. Sweep report IDs match
        # the log and link to the first observation; do not expose screenshot paths or config names.
        candidates = self.stroll_shiny_reports(pid)
        reports = []
        for index, track in enumerate(progress.planes.get(pid, {}).get('shiny_tracks', []), start=1):
            px, pz, x, z, dx, dy, score = track['samples'][0]
            reports.append({
                'id': index, 'first_seen': track['first'], 'last_seen': track['last'],
                'player': [px, pz] if px is not None else None, 'projection': [x, z] if x is not None else None,
                'offset_px': [dx, dy], 'score': score, 'hits': len(track['samples']),
            })
        existing_planes[str(pid)] = {
            'plane_id': pid,
            'plane_name': plane.cn if plane is not None else str(pid),
            'radius': float(radius),
            'scan_mode': bool(scan),
            'coverage_ratio': round(coverage_ratio, 6),
            'visited_cells_count': visited_count,
            'total_ground_cells': total_count,
            'cell_size_m': cell_size_m,
            'heatmap_cell_m': eff_heatmap_m,
            'heatmap_shape': heatmap_shape,
            'origin': origin,
            'visited_cells': visited_cells,
            'scans_count': len(progress.scans(pid)),
            'sightings': sightings,
            'sweep_shiny_count': len(candidates),
            'sweep_shiny_candidates': [{'point': c['point'], 'ids': [i + 1 for i in c['ids']]} for c in candidates],
            'sweep_shiny_reports': reports,
            'shiny_count': sum(1 for s in sightings if s['kind'] == 'special_kibo'),
            'rare_count': sum(1 for s in sightings if s['kind'] == 'rare_kibo'),
            'updated_at': ts,
        }

        payload = {
            'version': 1,
            'updated_at': ts,
            'server_date': server_date(ts),
            'first_wave': {
                'is_first_wave': bool(self.stroll_is_first_wave(now=ts)),
                'completed': bool(census.first_wave_done(now=ts)),
                'completed_date': census.first_wave_date,
                'completed_at': int(census.first_wave_at),
            },
            'planes': dict(sorted(existing_planes.items())),
        }

        parent = os.path.dirname(os.path.abspath(out_path))
        os.makedirs(parent, exist_ok=True)
        tmp_path = f'{out_path}.tmp'
        with open(tmp_path, 'w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, out_path)
        return payload

    def stroll_planes(self):
        """
        Returns:
            list[MapPlane]: Maps of the sweep: every map with a walk grid, or the one chosen
        """
        chosen = self.config.Stroll.Maps
        if chosen == 'all':
            return [MapPlane.find(p) for p in STROLL_PLANES]
        return [MapPlane.find(chosen)]

    """
    The account's teleports
    """

    def stroll_teleports(self, plane, recheck=False):
        """
        Teleports of the account landing on a map, read on the big map where not known yet: activated ones stay so,
        locked ones count until the daily reset. A teleport read as locked is read again, the second read counts (a
        name misread on the world map, an icon covered: live 12-04, five activated nodes read locked once). The
        星脉节点 first (they tell the fog), then the others, but not those landing under fog (nothing to walk from
        there); a map whose big map can not be read twice in a row is not read further, its unknown teleports are left
        out for this run.

        Args:
            recheck (bool): Read the locked ones again too: the end of a round, before what is left is planned

        Returns:
            list[Teleport]: Activated teleports landing on the map
        """
        progress = self.stroll_progress
        ground = map_ground(plane)
        teleports = plane_landings(plane, Teleport.instances.values())
        nodes = set(star_nodes(plane).values())
        teleports.sort(key=lambda t: (t not in nodes, t.id))
        out = []
        unread = 0
        for teleport in teleports:
            if teleport not in nodes:
                fogged = fogged_regions(plane, out)
                i, j = ground.cell_of(*teleport.landing)
                if ground.contains(i, j) and ground.region[j, i] in fogged:
                    continue
            known = progress.teleport_known(teleport)
            if recheck and known is False and teleport not in self.stroll_teleport_failed:
                known = None
                self.teleport_locked.discard(teleport)
            if known is None and teleport not in self.teleport_locked and unread < self.STROLL_UNREAD:
                known = self.teleport_activated(teleport)
                if known is False:
                    known = self.teleport_activated(teleport)
                if known is None:
                    unread += 1
                else:
                    unread = 0
                    progress.set_teleport(teleport, known)
            if known:
                out.append(teleport)
                self.teleport_locked.discard(teleport)
            else:
                # Not for the fallbacks of the walk either (teleport_nearest, world_goto)
                self.teleport_locked.add(teleport)
        progress.save()
        logger.attr('StrollTeleports', f'{plane.cn}: {[t.cn for t in out]}')
        return out

    """
    Plan
    """

    def stroll_plan(self, plane, teleports):
        """
        The plan of a map for this round: the stored one if its key still holds, else a new one for what is left.

        Returns:
            StrollPlan:
        """
        progress = self.stroll_progress
        state = progress.plane(plane.id)
        radius, scan = self.stroll_radius, self.stroll_scan
        stored = progress.plan(plane.id)
        landings = plane_landings(plane, teleports)
        key = plan_key(plane, radius, scan, landings, fogged_regions(plane, teleports))
        if stored is not None and state['key'] == key:
            return stored
        swept = progress.swept(plane.id, radius, scan)
        here = self.minimap.position if self.minimap.plane == plane.id else None
        logger.info(f'Stroll: plan {plane.cn}, round {state["round"]}')
        plan = plan_stroll(plane, teleports, radius=radius, scan=scan, swept=swept, avoid=progress.failed(plane.id),
                           start=here)
        logger.attr('StrollPlan', plan.summary())
        progress.set_plan(plane.id, plan)
        progress.save()
        self.stroll_image(plane, plan, teleports, 'plan')
        return plan

    """
    Walk
    """

    def _stroll_on_position(self, position):
        """Record swept coverage, pulse 100 m 集中 radar, census nearby chests, and guard protected shinies."""
        if self.stroll_plane_id and position is not None and self.minimap.plane == self.stroll_plane_id:
            self.stroll_shiny_look(position)
            self.stroll_progress.add_fix(self.stroll_plane_id, position)
            if self.stroll_radar_refresh_on:
                self.stroll_radar_refresh()
            if self.stroll_scan:
                self.stroll_scan_step(position)
            if self.stroll_census_on and self.stroll_census_timer.reached():
                self.stroll_census_timer.reset()
                self.stroll_census_look(position)
            self.stroll_kibo_meet(position)

    def nav_no_fix(self):
        if self.stroll_plane_id:
            self.stroll_shiny_look(None)

    def nav_track_add(self, position):
        # Every fix of a walk: the walk grid learns it (MapControl), the sweep counts it and uses 集中 on the way
        super().nav_track_add(position)
        self._stroll_on_position(position)

    def nav_fly_track_add(self, position):
        # Every fix of a flight: record aerial sweep coverage and pulse 100 m 集中 radar without polluting WalkGrid
        super().nav_fly_track_add(position)
        self._stroll_on_position(position)

    """
    Special kibo (异色 / 珍迹): never attacked, recorded (the owner's rule)
    """

    @cached_property
    def stroll_kibo_timer(self):
        return Timer(self.KIBO_RESCAN)

    # Census row of the protected kibo a fight was last let go for, to log it once
    stroll_kibo_guarded = None

    @cached_property
    def stroll_kibo_met(self):
        # Census rows of the protected kibo passed in this run, captured once each
        return set()

    def stroll_kibo_scan(self, plane):
        """
        珍迹奇波 on the big map, into the census, when RareScan is on. 稀有奇波 is not drawn there
        (stroll_shiny_look reads it from the minimap). A new one is logged and the map is brought to it
        for a capture (UID masked); nothing is fought around it (stroll_kibo_guard).

        Pages:
            in: Any
            out: page_main
        """
        if not self.stroll_rare_scan:
            return
        census = self.stroll_census
        since = time.time() - KIBO_FRESH
        # All the icons: a marker is named by the one it matches best, a kibo icon alone would name other markers
        for marker in self.bigmap_scan(plane):
            kind = KIBO_KINDS.get(marker.kind.id) if marker.kind is not None else None
            if kind is None or marker.position is None:
                continue
            x, z = marker.position
            if census.near(plane.id, marker.position, (kind,), CENSUS_MERGE, since=since) is None:
                logger.warning(f'发现{KIBO_NAMES[kind]} at ({x:.0f}, {z:.0f}) on {plane.cn} '
                               f'({marker.kind.cn} marker, {marker.similarity:.2f}), never attacked')
                shot = ''
                if self.bigmap_goto(marker.position, prior=self.view) is not None:
                    shot = self.stroll_capture(f'{plane.id}_{x:.0f}_{z:.0f}_{kind}') or ''
                from module.notify import notify_shiny
                notify_shiny(
                    self.config,
                    label=KIBO_NAMES[kind],
                    plane=plane.cn,
                    position=marker.position,
                    action='大地图已标定位置并留存打码截图，40 米内零攻击保护',
                    screenshot=shot,
                )
            census.add(plane.id, kind, marker.position)
        census.save()
        self.stroll_kibo_timer.reset()
        self.stroll_kibo_dashboard()
        self.ui_goto_main()

    def stroll_shiny_look(self, position, *, departing=False):
        """Check the existing frame before any tap. A missing fix must not veto an alert."""
        from tasks.map.minimap.shiny import scan_minimap_special
        from tasks.map.resource.resource import load_map
        from module.notify import notify_shiny

        scan = scan_minimap_special(self.device.image)
        if scan.hits or departing or self.stroll_shiny_timer.reached():
            self.stroll_shiny_timer.reset()
            self._log_shiny_scan(scan)
        pid = self.stroll_plane_id
        progress = self.stroll_progress
        if not scan.hits:
            # A blink (cloud compression / radar pulse) need not end the sighting.
            # record_frame checks elapsed time, motion and one-to-one identity on return.
            return
        plane = MapPlane.find(pid)
        plane_name = plane.cn if plane is not None else str(pid)
        now = time.time()
        samples = []
        try:
            # Never use the last cached fix for a new screenshot before teleporting.
            if departing and self.minimap.plane == pid:
                position = self.minimap.update(self.device.image, rotation=False).position
            if position is not None:
                mp = load_map(pid)
                u, v = mp.world_to_image(*position[:2])
                for dx, dy, score in scan.hits:
                    x, z = mp.image_to_world(u + dx, v + dy)
                    samples.append([float(a) for a in (*position[:2], x, z, dx, dy, score)])
        except Exception as error:
            logger.warning(f'异色奇波定位失败，仍然记录并提醒: {error}')
            samples = []
        if not samples:
            samples = [[None] * 4 + list(hit) for hit in scan.hits]
        # The outermost HUD projections can be just beyond the 40 m census guard.
        self._shiny_guard_until = max(self._shiny_guard_until, now + (10 if samples[0][0] is None else 2))
        state = progress.plane(pid)
        if 'shiny_tracks' not in state:
            # An older version may already have reported some icons before a resume.
            rows = self.stroll_census.rows(pid, 'special_kibo', since=progress.started)
            state['shiny_legacy'] = [r[1:3] for r in rows]
            state['shiny_arrow_mask'] = True
        tracks = state.setdefault('shiny_tracks', [])
        fresh = record_frame(tracks, samples, now, state.setdefault('shiny_active', []))
        for sample in samples:
            if sample[0] is not None:
                self.stroll_census.add(pid, 'special_kibo', sample[2:4], now=now)
        if not fresh:
            return
        # Keep the alert immediate, retain one HUD/minimap frame for each new icon,
        # and save only a marked big map between legs. The HUD shot is the frame
        # that produced the detection, so it preserves the minimap evidence used
        # during later threshold/debugging work.
        for i in fresh:
            track = tracks[i]
            px, pz, x, z, dx, dy, score = track['samples'][0]
            if not track.get('minimap_shot'):
                if x is not None:
                    shot_name = f'{pid}_{x:.0f}_{z:.0f}_special_kibo_minimap'
                else:
                    shot_name = f'{pid}_unlocated_{i + 1}_special_kibo_minimap'
                track['minimap_shot'] = self.stroll_capture(shot_name) or ''
            if x is not None:
                track['map_pending'] = True
            where = f'玩家 ({px:.0f}, {pz:.0f})，图标投影 ({x:.0f}, {z:.0f})' if x is not None else '未定位，暂无法标图'
            detail = f'{where}，小地图偏移 ({dx:.0f}, {dy:.0f}) px，贴边图标只表示方向'
            logger.warning(f'发现异色奇波 #{i + 1} {plane_name} {detail}，匹配 {score:.2f}')
            notify_shiny(self.config, label='异色奇波', plane=plane_name if x is not None else '',
                         position=(x, z) if x is not None else None, action=detail,
                         deduplicate=False)
        self.stroll_census.save()
        progress.save()
        self.stroll_kibo_dashboard()

    def stroll_shiny_maps(self):
        """Batch pending map shots between legs, never while the joystick is held."""
        state = self.stroll_progress.plane(self.stroll_plane_id)
        tracks = state.get('shiny_tracks', [])
        if not any(t.get('map_pending') for t in tracks):
            return
        pending = {}
        superseded = set()
        for report in map_reports(tracks):
            members = [tracks[i] for i in report['ids']]
            queue = [t for t in members if t.get('map_pending')]
            if not queue:
                continue
            saved = [t for t in members if t.get('map_shot')]
            best = next((t for t in saved if t.get('map_fitted')), None)
            if not best and saved and not report['fitted']:
                best = saved[0]
            if best:
                # Later passes can join two previously independent pins.
                for track in saved:
                    if track['map_shot'] != best['map_shot']:
                        superseded.add(track.pop('map_shot'))
                        track.pop('map_fitted', None)
                for track in queue:
                    track.pop('map_pending')
                continue
            point = tuple(report['point'])
            pending.setdefault(point, []).append((members, queue, report['fitted']))
        if pending:
            shots = self.stroll_shiny_pin(list(pending))
            for point, groups in pending.items():
                for members, queue, fitted in groups:
                    shot = shots.get(point)
                    if shot:
                        # Keep the original projection until the better photo succeeds.
                        for track in members:
                            if track.get('map_shot'):
                                superseded.add(track.pop('map_shot'))
                                track.pop('map_fitted', None)
                        queue[0].update(map_shot=shot, map_fitted=fitted)
                    for track in queue:
                        if not shot and not track.get('map_retry'):
                            track['map_retry'] = True
                        else:
                            track.pop('map_pending')
        self.stroll_progress.save()
        superseded.difference_update(t.get('map_shot') for t in tracks)
        for path in superseded:
            self._archive_shiny_map(path)

    def _archive_shiny_map(self, path):
        """Only retire this map's own superseded photos; never overwrite a backup."""
        photo = Path(path)
        if (photo.parent != Path(self.stroll_capture_dir('special_kibo'))
                or not photo.match(f'????????_??????_{self.stroll_plane_id}_*_*_special_kibo_map.png')
                or not photo.is_file() or photo.is_symlink()):
            return
        backup = Path(self.stroll_capture_dir('other')) / 'superseded' / photo.name
        try:
            backup.parent.mkdir(parents=True, exist_ok=True)
            if not backup.exists():
                photo.rename(backup)
        except OSError as error:
            logger.warning(f'旧版定位截图归档失败，保留原图: {error}')

    def stroll_shiny_pin(self, positions):
        """
        Centre the big map on each new 稀有奇波 and save that view with a mark at the coordinate.
        The game draws no icon for it. Returns to the world HUD either way.

        Args:
            positions (list[tuple[float, float]]): World (x, z)

        Returns:
            dict[tuple[float, float], str]: Saved file per position that made it onto the map
        """
        from tasks.map.bigmap.bigmap import BigmapUnavailable

        shots = {}
        try:
            self.bigmap_open()
        except BigmapUnavailable as error:
            logger.warning(f'稀有奇波大地图没打开: {error}')
            self.ui_goto_main()
            return shots
        try:
            prior = None
            for x, z in positions:
                # A view left from an earlier map is not where this one is open.
                point = self.bigmap_goto((x, z), prior=prior)
                prior = self.view
                if point is None:
                    logger.warning(f'稀有奇波大地图没对上 ({x:.0f}, {z:.0f})')
                    continue
                name = f'{self.stroll_plane_id}_{x:.0f}_{z:.0f}_special_kibo_map'
                try:
                    shots[(x, z)] = self.stroll_capture(name, mark=point) or ''
                except OSError as error:
                    logger.warning(f'稀有奇波大地图截图失败: {error}')
                    continue
                logger.info(f'稀有奇波大地图: ({x:.0f}, {z:.0f}) 标记在屏幕 ({point[0]:.0f}, {point[1]:.0f})')
        finally:
            self.ui_goto_main()
        return shots

    def _log_shiny_scan(self, scan):
        """One line per look, so a test next to a 稀有奇波 shows the score even when it is rejected."""
        from tasks.map.minimap.shiny import SHINY_GOLD, SHINY_PRECISION, SHINY_RECALL

        if scan.reason == 'no_image':
            logger.info('稀有奇波检查: 没有画面')
            return
        if scan.reason == 'bad_size':
            w, h = scan.shape
            logger.info(f'稀有奇波检查: 画面 {w}x{h}，不是 1280x720，小地图对不上')
            return
        if scan.reason == 'crop' or scan.best is None:
            logger.info('稀有奇波检查: 小地图区域超出画面')
            return
        dx, dy, recall, distance = scan.best
        where = (f'紫色身体 {recall:.2f}，黄色底座 {scan.gold:.2f}，纯净 {scan.precision:.2f}，'
                 f'距中心 {distance:.0f}px (dx={dx:.0f}, dy={dy:.0f})')
        if scan.hits:
            logger.info(f'稀有奇波检查: 通过 {len(scan.hits)} 个 (dx, dy, 紫色身体) {scan.hits}')
            return
        if recall < SHINY_RECALL:
            why = f'紫色身体未到 {SHINY_RECALL:.2f}'
        elif scan.gold < SHINY_GOLD:
            why = f'没有黄色底座（需要 {SHINY_GOLD:.2f}）'
        elif scan.precision < SHINY_PRECISION:
            why = f'周围紫色太杂（纯净需要 {SHINY_PRECISION:.2f}）'
        else:
            why = '未通过'
        logger.info(f'稀有奇波检查: {where}，{why}')

    def stroll_kibo_meet(self, position):
        """Notify on approach without saving another picture of an already mapped marker."""
        row = self.stroll_census.near(self.stroll_plane_id, position, ('rare_kibo',), PROTECTED_M,
                                      since=time.time() - KIBO_FRESH)
        if row is None or id(row) in self.stroll_kibo_met:
            return
        self.stroll_kibo_met.add(id(row))
        logger.info(f'Stroll: passing the {KIBO_NAMES[row[0]]} at ({row[1]:.0f}, {row[2]:.0f})')
        from module.notify import notify_shiny
        plane_obj = MapPlane.find(self.stroll_plane_id)
        notify_shiny(
            self.config,
            label=KIBO_NAMES[row[0]],
            plane=plane_obj.cn if plane_obj is not None else str(self.stroll_plane_id),
            position=(row[1], row[2]),
            action='巡图经过目标附近，已零攻击绕行保护',
        )

    def stroll_review_shiny(self):
        """On a mid-sweep upgrade, recheck old arrow-area shots once. Preserve all raw IDs and guards."""
        from tasks.map.minimap.shiny import scan_minimap_special
        from tasks.map.resource.const import ARROW_RADIUS

        folder = self.stroll_capture_dir('special_kibo')
        for pid, state in self.stroll_progress.planes.items():
            if state.get('shiny_arrow_mask'):
                continue
            excluded = 0
            for track in state.get('shiny_tracks', []):
                # Only review tracks confined to the arrow edge. A missing screenshot,
                # a surviving icon or any fix away from the arrow keeps the candidate.
                if any(math.hypot(*s[4:6]) > ARROW_RADIUS + 5 for s in track['samples']):
                    continue
                path = os.path.join(folder, os.path.basename(track.get('shot', '')))
                if not os.path.isfile(path):
                    continue
                image = cv2.imread(path)
                if image is None:
                    continue
                scan = scan_minimap_special(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                if not scan.reason and not scan.hits:
                    track['arrow_only'] = True
                    excluded += 1
            state['shiny_arrow_mask'] = True
            if excluded:
                logger.info(f'异色奇波复核 {pid}: 排除玩家箭头误报 {excluded} 段，原始截图和记录保留')

    def stroll_shiny_reports(self, pid):
        progress = self.stroll_progress
        state = progress.planes.get(pid, {})
        if 'shiny_tracks' not in state:
            rows = self.stroll_census.rows(pid, 'special_kibo', since=progress.started)
            return [{'point': r[1:3], 'ids': []} for r in rows]
        legacy = [{'point': p, 'ids': []} for p in state.get('shiny_legacy', [])]
        return legacy + group_reports(state['shiny_tracks'])

    def stroll_kibo_dashboard(self):
        """Count sweep candidates, not the denser set of fight-protection points."""
        census, progress = self.stroll_census, self.stroll_progress
        count = sum(len(self.stroll_shiny_reports(pid)) + len(census.rows(pid, 'rare_kibo', since=progress.started))
                    for pid in census.planes.keys() | progress.planes.keys())
        self.config.StrollSpecialKibo.set(count)

    def stroll_kibo_guard(self):
        """
        Returns:
            bool: If a special or rare kibo was seen within PROTECTED_M of the character in the last KIBO_FRESH
                seconds: nothing is fought here, the walk rides on, away
        """
        if self.stroll_plane_id and time.time() < self._shiny_guard_until:
            return True
        position = self.minimap.position
        if not self.stroll_plane_id or self.minimap.plane != self.stroll_plane_id or position is None:
            return False
        row = self.stroll_census.near(self.stroll_plane_id, position, PROTECTED_KINDS, PROTECTED_M,
                                      since=time.time() - KIBO_FRESH)
        if row is None:
            return False
        if row is not self.stroll_kibo_guarded:
            self.stroll_kibo_guarded = row
            logger.warning(f'Stroll: a fight within {PROTECTED_M:.0f} m of the {KIBO_NAMES[row[0]]} at '
                           f'({row[1]:.0f}, {row[2]:.0f}), no attack: ride on')
        return True

    def is_world_combat(self):
        # Next to a special kibo a fight does not stop the walk: it rides on, away, and the input hands the control
        # back from native auto battle
        return super().is_world_combat() and not self.stroll_kibo_guard()

    def handle_walk_combat(self):
        # Next to a special kibo nothing is fought: the walk flees as one without field combat does, on while HP
        # lasts, else it ends and the leg goes on from its next point
        if self.stroll_kibo_guard():
            return NavState.handle_walk_combat(self)
        return super().handle_walk_combat()

    def stroll_census_look(self, position):
        """
        Chest indicators of the world HUD: where the chests are (distance under the indicator, bearing on screen with
        the camera of the view cone), into the census for the Chest task; a chest of the map data near the estimate
        is that chest. Nothing is opened here.
        """
        camera = self.minimap.result.camera
        if camera is None:
            return
        for indicator in chest_indicators(self):
            if indicator.distance > CENSUS_RANGE:
                # The indicator shows within 30 m on the ground, 40 m in the air: a longer one is misread
                continue
            chest = indicator_position(indicator, position, camera + GotoController.CONE_OFFSET)
            if chest is None:
                continue
            ref, chest = data_chest(self.stroll_plane_id, chest)
            if self.stroll_census.add(self.stroll_plane_id, 'chest', chest, ref=ref):
                logger.info(f'Stroll census: chest at ({chest[0]:.1f}, {chest[1]:.1f}), {indicator}'
                            f'{f", object {ref}" if ref else ", not in the data"}')

    def stroll_scan_step(self, position):
        """
        集中 every SCAN_STEP metres walked: tapped with the second finger while the joystick is held, confirmed by the
        glow of the button in the next frames, tapped again if it does not glow. A frame of the walk, it never waits.

        Args:
            position (tuple[float, float]): The fix of this frame
        """
        tap = self.stroll_scan_tap
        tries = 0
        if tap is not None:
            tapped, at, tries = tap
            if is_scan_fired(self.device.image):
                self.stroll_scan_tap = None
                self.stroll_scan_at = at
                progress = self.stroll_progress
                progress.add_scan(self.stroll_plane_id, at)
                count = len(progress.plane(self.stroll_plane_id)['scans'])
                logger.info(f'Stroll: 集中 at ({at[0]:.1f}, {at[1]:.1f}), tap {tries}, scan {count}')
                if count % self.SCAN_SAVE == 0:
                    progress.save()
                return
            if time.time() - tapped < self.SCAN_CONFIRM:
                return
            if tries >= self.SCAN_TRIES:
                logger.warning(f'Stroll: 集中 did not glow after {tries} taps at ({at[0]:.1f}, {at[1]:.1f})')
                self.stroll_scan_tap = None
                self.stroll_scan_at = at
                return
        elif self.stroll_scan_at is not None and distance(position, self.stroll_scan_at) < SCAN_STEP:
            return
        if not self.appear(STROLL_SCAN):
            # Covered, or no button here
            return
        self.joystick.tap(SCAN_BUTTON)
        self.stroll_scan_tap = (time.time(), tuple(position), tries + 1)

    def stroll_here(self, plane):
        """
        Returns:
            tuple[float, float] | None: Where the character is on the map, None if elsewhere or unknown
        """
        found = self.world_position()
        if found is None or found[0].id != plane.id:
            return None
        return found[1]

    def stroll_walk(self, plane, via, position):
        """
        Walk through via points to a position.

        Returns:
            str: 'arrive', or why not: 'stuck', 'timeout', 'lost', 'unreachable'
        """
        stop = RouteStop(position=tuple(position[:2]), kind='stroll')
        return self.route_walk(list(via), stop, threshold=self.STROLL_ARRIVE)

    def stroll_shiny_now(self, reason):
        """
        One minimap look before the big map opens. Teleport and world goto leave the world HUD, so a 稀有奇波
        on screen would otherwise never be checked.

        Args:
            reason (str): Why this look is happening, written on the log line
        """
        if not self.stroll_plane_id:
            return
        logger.info(f'稀有奇波检查: {reason}，先看小地图')
        self.ui_goto_main()
        self.device.screenshot()
        self.stroll_shiny_look(None, departing=True)

    def stroll_join(self, plane, leg):
        """
        Get to where a leg's way starts: its teleport, or the end of the leg before (where the character should be).

        Returns:
            list | str: The via points to the first stop from here, LEG_LOCKED if the teleport is not activated,
                'lost' if the character is not found on the map
        """
        # Look while the world HUD is still up. A teleport opens the big map and the icon is gone.
        self.stroll_shiny_now('离开当前地点前')
        if leg.teleport:
            teleport = Teleport.instances[leg.teleport]
            if not self.teleport(teleport):
                self.stroll_progress.set_teleport(teleport, False)
                self.stroll_teleport_failed.add(teleport)
                return LEG_LOCKED
            self.map_init(teleport.arrival_plane, teleport.landing)
            self.stroll_progress.break_track(plane.id)
            return list(leg.stops[0].via)
        if self.stroll_trapped:
            teleport = self.teleport_nearest(plane, leg.start)
            if teleport is None:
                return 'lost'
            self.map_init(teleport.arrival_plane, teleport.landing)
            self.stroll_progress.break_track(plane.id)
            walk = self.nav_walk(plane)
            return route_points(walk, None, teleport.landing, leg.start).points[:-1] if walk is not None else []
        here = self.stroll_here(plane)
        if here is not None and leg.origin is not None and math.dist(here, leg.origin) <= self.STROLL_REJOIN:
            return list(leg.stops[0].via)
        # Not where the leg's way starts (a run resumed, a map changed): the World way, walk if close or teleport to
        # the landing nearest to the start
        if not self.world_goto(plane, leg.start, threshold=self.STROLL_ARRIVE):
            return 'lost'
        return []

    def _stroll_via(self, start, via, stop, failed):
        """Replace a previously failed ground approach with a short flight to its exit.

        Only mesh via points can be removed, never a sweep stop. The controller checks the
        actual flight path again and can replan on the ground if takeoff is refused.
        """
        if not via or not failed or start is None or not self.nav_fly_allowed():
            return list(via)
        points = [*via, stop]
        kept = []
        i = 0
        while i < len(via):
            point = points[i]
            # Never detach a jump or pad that we're keeping from its intended landing.
            if not kept or getattr(kept[-1], 'kind', None) not in self.LINK_HOLD:
                spot = next((p for p in failed if distance(point, p) <= self.STROLL_STUCK_RADIUS), None)
                if spot is not None:
                    j = i + 1
                    while j < len(via) and distance(points[j], spot) <= self.STROLL_STUCK_RADIUS:
                        j += 1
                    entry, exit_point = kept[-1] if kept else start, points[j]
                    if (getattr(exit_point, 'kind', None) not in self.LINK_HOLD
                            and self.FLY_RESUME_MIN <= distance(entry, exit_point) <= 65.
                            and self._should_fly_shortcut(entry, exit_point, None)):
                        logger.info(f'Stroll: fly past previous stuck spot {spot}, bypass {j - i} ground points')
                        if j < len(via):
                            kept.append(exit_point)  # Adjacent trouble spots must not merge into one long shortcut.
                        i = j + 1
                        continue
            kept.append(point)
            i += 1
        return kept

    def stroll_leg(self, plane, leg):
        """
        Walk a leg: its teleport or the way on, then along its points in one walk (the mount stays on, 集中 on the way).
        A point the walk does not get to is left, the walk goes on to the next point from where it stands.

        Returns:
            str: LEG_DONE, LEG_LOCKED (its teleport is not activated: plan again), or why the leg was given up
        """
        via = self.stroll_join(plane, leg)
        if isinstance(via, str):
            return via
        stops = leg.stops
        k, failures = 0, []
        while k < len(stops):
            failed = self.stroll_progress.failed(plane.id)
            points = self._stroll_via(self.minimap.position, via, stops[k].position, failed) + [stops[k].position]
            for stop in stops[k + 1:]:
                points += self._stroll_via(points[-1], stop.via, stop.position, failed) + [stop.position]
            result = self.stroll_walk(plane, points[:-1], points[-1])
            if result == 'arrive':
                return LEG_DONE
            here = self.minimap.position
            self.stroll_failed(plane, here or stops[k].position, result)
            if result == 'lost' or here is None:
                return result
            if any(distance(here, p) <= self.STROLL_STUCK_RADIUS for p in failures):
                logger.info(f'Stroll: stuck twice near {here}, rejoin next leg by teleport')
                return result
            failures.append(here)
            if len(failures) >= self.STROLL_LEG_FAILURES:
                return result
            # On from the point after the one nearest to where the walk stopped, the walk plans its way there
            nearest = min(range(k, len(stops)), key=lambda n: distance(here, stops[n].position))
            k, via = nearest + 1, []
            # The last stop itself failed. Do not count it as reached or walk on from a false origin.
            if k == len(stops):
                return result
        return LEG_DONE

    def stroll_failed(self, plane, position, result):
        """A stop not reached: remembered (no new stop near it this sweep), logged with a capture, UID masked"""
        logger.warning(f'Stroll: {plane.cn} ({position[0]:.0f}, {position[1]:.0f}) not reached: {result}')
        self.stroll_progress.add_failed(plane.id, position)
        self.stroll_capture(f'{plane.id}_{position[0]:.0f}_{position[1]:.0f}_{result}')

    @staticmethod
    def stroll_capture_dir(name):
        """
        log/stroll/shiny for a 稀有/珍迹 find, log/stroll/other for stuck, plan and run shots.
        """
        shiny = 'special_kibo' in name or 'rare_kibo' in name
        return os.path.join(str(env.PROJECT_ROOT), 'log', 'stroll', 'shiny' if shiny else 'other')

    def stroll_capture(self, name, mark=None):
        """
        The screenshot to log/stroll/shiny or log/stroll/other, the UID masked.

        Args:
            mark (tuple[float, float] | None): Screen pixel to ring. Used on a big-map shot of a 稀有奇波,
                which the game itself does not mark.
        """
        image = self.device.image
        if image is None:
            return ''
        image = image.copy()
        x1, y1, x2, y2 = UID_AREA
        image[y1:y2, x1:x2] = 0
        if mark is not None:
            self._mark_map_point(image, mark)
        file = os.path.join(self.stroll_capture_dir(name), f'{time.strftime("%Y%m%d_%H%M%S")}_{name}.png')
        os.makedirs(os.path.dirname(file), exist_ok=True)
        image_save(file, image, encode=CAPTURE_PNG)
        return file

    @staticmethod
    def _mark_map_point(image, point):
        """A ring and cross on a saved big-map shot. The array is RGB."""
        x, y = int(round(point[0])), int(round(point[1]))
        height, width = image.shape[:2]
        if not (0 <= x < width and 0 <= y < height):
            return
        pink, gold = (255, 70, 190), (255, 220, 60)
        cv2.circle(image, (x, y), 22, pink, 3)
        cv2.line(image, (x - 30, y), (x + 30, y), pink, 2)
        cv2.line(image, (x, y - 30), (x, y + 30), pink, 2)
        cv2.circle(image, (x, y), 5, gold, -1)

    """
    A map
    """

    @staticmethod
    def _deadline_reached(deadline) -> bool:
        if deadline is None:
            return False
        return deadline.reached() if isinstance(deadline, Timer) else time.time() >= deadline

    def _stroll_reach_share(self, plane, teleports):
        """Part of the ground within reach of the account's landings that this sweep has actually flown."""
        radius, scan = self.stroll_radius, self.stroll_scan
        swept = self.stroll_progress.swept(plane.id, radius, scan)
        ground = map_ground(plane)
        reach = account_reach(plane, teleports)
        in_reach = ground.ground & ground.within(reach.walkable, radius)
        return ground.share(swept, in_reach)

    def stroll_map(self, plane, deadline=None, initial_scan=True):
        """
        Sweep a map: its rounds, leg by leg from where the last run stopped.

        Args:
            plane (MapPlane): Plane to sweep
            deadline (Timer | float | None): Optional wall-clock deadline; returns False cleanly when reached
            initial_scan (bool): Run an upfront full-bigmap shiny scan before walking legs

        Returns:
            bool: If the map is done (False if stopped early at deadline)
        """
        progress = self.stroll_progress
        logger.hr(f'Stroll {plane.cn}', level=1)
        teleports = self.stroll_teleports(plane)
        if teleports and initial_scan:
            self.stroll_kibo_scan(plane)
        self.stroll_plane_id = plane.id
        self.nav_keep_mounted = True
        self.nav_fly_low_cruise = True
        logger.info('Stroll: stay mounted, cruise 25m above the ground, cap 40m, '
                    'lookahead 18m; a 100m sphere still reaches the lanes')
        try:
            while not progress.is_done(plane.id):
                if self._deadline_reached(deadline):
                    logger.info(f'Stroll {plane.cn}: deadline reached, stopping cleanly')
                    return False
                plan = self.stroll_plan(plane, teleports)
                index = progress.next_leg(plane.id)
                while index < len(plan.legs):
                    if self._deadline_reached(deadline):
                        logger.info(f'Stroll {plane.cn}: deadline reached before leg {index + 1}/{len(plan.legs)}')
                        return False
                    leg = plan.legs[index]
                    logger.hr(f'Stroll {plane.cn} leg {index + 1}/{len(plan.legs)}', level=2)
                    started = time.time()
                    result = self.stroll_leg(plane, leg)
                    self.stroll_trapped = result not in (LEG_DONE, LEG_LOCKED)
                    progress.add_seconds(plane.id, time.time() - started)
                    progress.set_leg(plane.id, index, result)
                    progress.save()
                    self.stroll_census.save()
                    logger.attr('StrollLeg', f'{index + 1}/{len(plan.legs)} {result}, swept '
                                             f'{progress.share(plane.id, self.stroll_radius, self.stroll_scan):.1%}')
                    if result == LEG_LOCKED:
                        # A landing of the plan is not activated: plan what is left without it
                        teleports = [t for t in teleports if t.id != leg.teleport]
                        break
                    self.stroll_shiny_maps()
                    self.stroll_dashboard(plane)
                    if getattr(self.config, 'task', '') and self.config.task_switched():
                        self.config.task_stop()
                    if self.stroll_kibo_timer.reached():
                        self.stroll_kibo_scan(plane)
                    index += 1
                else:
                    # The plan is through. Teleports read locked are read again: a misread, or a node activated during
                    # the sweep, opens ground; then the plan for what is left takes it in, in the same round
                    before = {t.id for t in teleports}
                    teleports = self.stroll_teleports(plane, recheck=True)
                    if {t.id for t in teleports} - before:
                        logger.info(f'Stroll {plane.cn}: more teleports activated, plan what is left with them')
                        continue
                    state = progress.plane(plane.id)
                    reached = self._stroll_reach_share(plane, teleports)
                    # Two rounds used to stop at ~76% of the ground that can be reached. One more pass, once.
                    if state['round'] >= REPLAN and reached < 0.90 and not state.get('extra_round'):
                        state['extra_round'] = True
                        state['plan'] = None
                        state['key'] = ''
                        state['legs'] = {}
                        progress.save()
                        logger.info(
                            f'Stroll {plane.cn}: reachable coverage {reached:.0%}, '
                            f'not done, one more round'
                        )
                        continue
                    progress.next_round(plane.id)
                    progress.save()
                    if progress.plane(plane.id)['round'] == REPLAN:
                        logger.info(f'Stroll {plane.cn}: plan what the first round missed')
        finally:
            self.nav_keep_mounted = False
            self.nav_fly_low_cruise = False
            self.nav_mount_hud_grace_until = 0.
            self.stroll_plane_id = 0
        self.stroll_report(plane, teleports)
        return True

    def stroll_dashboard(self, plane):
        record = STROLL_DASHBOARD.get(plane.id)
        if record is None:
            return
        share = self.stroll_progress.share(plane.id, self.stroll_radius, self.stroll_scan)
        group = getattr(self.config, record)
        with self.config.batch_set():
            group.Value = round(float(share) * 100, 2)
            group.Time = getnow()

    def stroll_report(self, plane, teleports):
        """Log what was planned and what was swept, why the rest was not, write the image of the run"""
        progress = self.stroll_progress
        state = progress.plane(plane.id)
        ground = map_ground(plane)
        radius, scan = self.stroll_radius, self.stroll_scan
        swept = progress.swept(plane.id, radius, scan)
        reach = account_reach(plane, teleports)
        gaps = ground.gaps(swept, reach.walkable, reach.fogged, radius, gated=reach.gated)
        areas = {reason: round(sum(g.area for g in gaps if g.reason == reason)) for reason in REASONS}
        logger.hr(f'Stroll report {plane.cn}', level=2)
        logger.attr('StrollPlanned', state.get('planned', {}))
        in_reach = ground.ground & ground.within(reach.walkable, radius)
        logger.attr('StrollSwept', f'{ground.share(swept):.2%} of the ground, {ground.share(swept, in_reach):.2%} '
                                   f'of what is in reach, {len(progress.scans(plane.id))} scans, '
                                   f'{state["seconds"] / 60:.1f} min walking, legs done {state.get("done", 0)}, '
                                   f'given up {state.get("given_up", 0)}, points not reached {len(state["failed"])}')
        logger.attr('StrollGaps', areas)
        census, started = self.stroll_census, progress.started
        rare = census.rows(plane.id, 'rare_kibo', since=started)
        reports = self.stroll_shiny_reports(plane.id)
        tracks = state.get('shiny_tracks', [])
        logger.attr('StrollCensus', f'异色候选 {len(reports)} 组（本轮新记录 {len(tracks)} 段，'
                                    f'{sum(len(t["samples"]) for t in tracks)} 次命中），珍迹 {len(rare)}，'
                                    f'宝箱 {len(census.rows(plane.id, "chest"))}，奇波零攻击')
        for report in reports:
            ids = [i + 1 for i in report['ids']]
            point = report['point']
            where = f'({point[0]:.0f}, {point[1]:.0f})' if point else '未定位，无大地图标记'
            source = '多方向估计' if report.get('fitted') else '图标投影' if ids else '旧版记录'
            logger.info(f'异色奇波 {source} {where}，原始记录 {ids}')
        for kind, x, z, *_ in rare:
            logger.info(f'{KIBO_NAMES[kind]} at ({x:.0f}, {z:.0f})')
        self.stroll_kibo_dashboard()
        nodes = star_nodes(plane)
        for region in sorted(reach.fogged):
            area = ground.area((ground.region == region) & ground.ground & ~swept)
            node = nodes.get(region)
            if not area or node is None:
                continue
            name = node.region.cn if node.region else region
            gate = region_gate(region)
            if gate is not None:
                logger.info(f'Stroll: {name} is under fog ({area / 1e6:.2f} km2) and closed by a wall until '
                            f'{gate_name(gate)} (main story); then activate {node.cn}, a sweep after it covers it')
            else:
                logger.info(f'Stroll: {name} is under fog ({area / 1e6:.2f} km2): activate {node.cn} first (Explore '
                            f'does it), a sweep after it covers it')
        for gate in reach.gates:
            inside = ground.reduce(ground.fine_polygons([gate.footprint])) & ground.ground & ~swept
            if inside.any():
                logger.info(f'Stroll: {gate.kind} {gate.id} is not walked ({ground.area(inside):.0f} m2 not swept), '
                            f'it stands until {gate_name(gate)}')
        for gap in gaps[:10]:
            logger.info(f'Stroll gap: {gap}')
        self.stroll_dashboard(plane)
        try:
            self.stroll_export_coverage(plane.id)
        except Exception as e:
            logger.warning(f'Stroll coverage export: {e}')
        plan = progress.plan(plane.id) or StrollPlan(plane=plane.id, radius=radius, scan=scan)
        self.stroll_image(plane, plan, teleports, 'run', swept=swept, track=progress.track(plane.id),
                          scans=progress.scans(plane.id))

    def stroll_image(self, plane, plan, teleports, kind, **kwargs):
        """Debug image of a plan or a run, log/stroll/other/<time>_<plane>_<kind>.png"""
        try:
            image = draw_plan(plan, teleports, **kwargs)
        except Exception as e:
            logger.warning(f'Stroll image: {e}')
            return
        name = time.strftime('%Y%m%d_%H%M%S')
        folder = self.stroll_capture_dir(f'{plane.id}_{kind}')
        save_image(image, os.path.join(folder, f'{name}_{plane.id}_{kind}.png'))

    @alasio_task('Stroll')
    def run(self):
        progress = self.stroll_progress
        now = time.time()
        if progress.running and progress.needs_daily_reset(now):
            previous_day = server_date(progress.started)
            current_day = server_date(now)
            logger.info(
                f'Stroll: unfinished sweep is from server day {previous_day}, '
                f'new day is {current_day} (04:00 UTC+8); reset daily coverage'
            )
            progress.start(self.stroll_radius, self.stroll_scan, now=now)
            self.config.StrollSpecialKibo.set(0)
            with self.config.batch_set():
                for name in STROLL_DASHBOARD.values():
                    group = getattr(self.config, name)
                    group.Value = 0
                    group.Time = getnow()
        elif not progress.running:
            logger.info('Stroll: a new sweep')
            progress.start(self.stroll_radius, self.stroll_scan)
            self.config.StrollSpecialKibo.set(0)
        else:
            self.stroll_review_shiny()
            self.stroll_kibo_dashboard()
        if self.stroll_is_first_wave():
            logger.info('Stroll: 04:00 first-wave 5x shiny sweep active')
        progress.radius, progress.scan = self.stroll_radius, self.stroll_scan
        progress.save()
        record = self.world_teleports_load()
        planes = self.stroll_planes()
        for plane in planes:
            if progress.is_done(plane.id):
                continue
            self.stroll_map(plane)
            self.world_teleports_save(record)
        progress.finish()
        progress.save()
        swept_any = any(progress.scans(p.id) or progress.track(p.id) for p in planes)
        if swept_any and self.stroll_is_first_wave():
            self.stroll_census.mark_first_wave_done()
            self.stroll_census.save()
            if planes:
                try:
                    self.stroll_export_coverage(planes[-1].id)
                except Exception as e:
                    logger.warning(f'Stroll coverage export: {e}')
        logger.info('Stroll: the sweep is complete, the tool turns itself off')
        self.config.Scheduler.Enable = False
        self.ui_goto_main()
