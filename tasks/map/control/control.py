"""
Walk on the world HUD with the minimap and the joystick, in world metres. SRC MapControl, for 2 to 5 frames
per second: every frame the minimap gives the position, GotoController (waypoint.py) decides, the joystick acts.

    self.map_init(100000, position=teleport.landing)
    self.goto(Waypoint((-220.0, -596.6)), Waypoint((-208.4, -598.7)).walk())

On top of the straight walk:
- a straight line the walk grid finds blocked (lakes, cliffs, out of the map) is walked through the via points of
  the grid, and a walk that gets stuck on something the grid does not know marks it and goes around;
- a long walk rides the mount and gets off before the end;
- the positions walked are given to the walk grid (`WalkGrid.learn()`), saved per config.
"""
import math
import time
from dataclasses import replace

import cv2
import numpy as np

from alasio.base.timer import Timer
from alasio.ext.cache import cached_property
from alasio.logger import logger

from module.base.button import ClickButton
from module.config.config_file import ConfigFile
from tasks.map.control.joystick import Joystick
from tasks.map.control.snack import MountSnackMixin
from tasks.map.control.state import MOUNT_BUTTON, NavState
from tasks.map.control.waypoint import DeadReckoning, FlyMotion, GotoController, MotionModel, Waypoint, ensure_waypoints
from tasks.map.keywords import MapRegion, WorldGate, closed_gates
from tasks.map.minimap.minimap import MinimapTracker, annulus_corr
from tasks.map.resource.resource import angle_diff, bearing, distance
from tasks.map.route.roads import load_roads
from tasks.map.route.walk import (
    BLOCKED,
    LAND,
    OBSTACLE,
    ROAD,
    ROAD_OBSTACLE_PERSIST,
    STEEP,
    WATER,
    WalkGrid,
    WalkPath,
    load_walk,
)
from tasks.story.progress import story_condition

FIGHT_LOCKON = ClickButton((819, 519, 843, 543), name='FIGHT_LOCKON')

# Stroll cruise, taken from ok-kibo's height band and kept low enough that a 100 m sphere still
# reaches the ground. Footprint radius is sqrt(100^2 - h^2): 25 m -> 97 m, the 40 m cap -> 92 m.
# Planned lanes still overlap down to about 89 m (h ~= 46 m). Above that a flat 100 m disc would
# mark ground the sphere missed. Other tasks do not use these.
FLY_LOW_CLEARANCE = 25.
FLY_LOW_LOOKAHEAD = 18.
FLY_LOW_CLIMB_GAP = 8.
FLY_LOW_DESCEND_GAP = 5.
FLY_LOW_RISE_CAP = 10.
FLY_LOW_WALL_CAP = 6.
FLY_LOW_MAX_AGL = 40.
FLY_LOW_HOVER_RATE = 7.
# ok-kibo: holding forward climbs about 1.5x a hover climb. Booking the slow rate keeps FLY_UP
# held after the mount is already above the band, which is how a cruise walks up to 100 m+.
FLY_LOW_FORWARD_GAIN = 1.5
# ok-kibo: descend does not start for ~0.9 s. Booking those seconds made the estimate fall while
# the mount was still high, so the next correction climbed again.
FLY_LOW_DESCENT_LAG = 0.9
FLY_SCAN_RADIUS = 100.


def fly_low_desired(local, ahead, end_y=None, distance_to_target=math.inf, lookahead=FLY_LOW_LOOKAHEAD,
                    clearance=FLY_LOW_CLEARANCE, max_agl=FLY_LOW_MAX_AGL):
    """
    Absolute world height for a low cruise.

    A rise inside the short lookahead is followed. A waypoint that is still farther than that
    lookahead does not lift the whole leg up to its plateau. The result is never more than
    `max_agl` above the ground under the character, so the scan sphere still covers the lanes.
    """
    if local is None and ahead is None:
        return None
    ground = ahead if ahead is not None else local
    if end_y is not None and distance_to_target <= lookahead:
        ground = max(float(ground), float(end_y))
    desired = float(ground) + float(clearance)
    if local is not None:
        desired = min(desired, float(local) + float(max_agl))
    return desired


def fly_low_vertical(est, desired, climb_gap=FLY_LOW_CLIMB_GAP, descend_gap=FLY_LOW_DESCEND_GAP):
    """
    `'up'`, `'down'`, or `'level'`.

    Climb only once well under the band and descend as soon as the estimate is a little over it.
    The previous 4 m / 8 m gaps did the opposite and stayed high.
    """
    if est is None or desired is None:
        return 'level'
    if est < desired - climb_gap:
        return 'up'
    if est > desired + descend_gap:
        return 'down'
    return 'level'


def fly_low_book(est, ground, dt, climbing, descending, descend_held, hover_rate=FLY_LOW_HOVER_RATE,
                 gain=FLY_LOW_FORWARD_GAIN, descent_rate=6.5, lag=FLY_LOW_DESCENT_LAG, dt_cap=0.45):
    """
    Next `(est_y, descend_held)`.

    Forward climb is booked at `gain` times the hover rate, so the hold is released once the mount
    should already be in the band. Descent during its lag is not booked.
    """
    dt = max(0., min(float(dt), float(dt_cap)))
    est = float(est)
    descend_held = float(descend_held)
    if climbing:
        est += dt * hover_rate * gain
        descend_held = 0.
    elif descending:
        descend_held += dt
        book = max(0., min(dt, descend_held - lag))
        est -= book * descent_rate
    else:
        descend_held = 0.
    if ground is not None:
        est = max(float(ground), est)
    return est, descend_held


def ground_footprint(height, radius=FLY_SCAN_RADIUS):
    """
    Metres of ground a sphere of `radius` still reaches from `height` above that ground.

    Unknown or non-positive height keeps the full radius (the old flat disc). At or above the
    radius the sphere does not touch the ground.
    """
    if height is None or height <= 0:
        return float(radius)
    if height >= radius:
        return 0.
    return math.sqrt(radius * radius - height * height)


class MountMotion(MotionModel):
    """
    Ground mount motion model: varies widely by player kibo species, speed IV (`mount_speed.json`: 0.92-1.10x)
    and DNA rider speed buffs (`PET_RIDEREXTRASPEED`: +0-20%). `ADAPTIVE_SPEED = True` lets `GotoController`
    converge online to the active mount's real speed while keeping generous `SPEED_MAX` / `TRAVEL_SPEED_MAX`.
    """
    WALK_SPEED = 7.9
    RUN_SPEED = 7.9
    COAST_RUN = 2.
    COAST_WALK = 2.
    INPUT_LAG = 0.1
    JUMP = False
    SPEED_MAX = 22.
    TRAVEL_SPEED_MAX = 18.
    ADAPTIVE_SPEED = True


class MapControl(MountSnackMixin, NavState):
    # Seconds between two screenshots while walking, the loop is about 0.3 s with ADB screenshots
    GOTO_SCREENSHOT_INTERVAL = 0.1
    # Ride when the walk left is at least this long, get off this far from the end. On foot with the dash a walk
    # is faster up to here: bench 12-04, the same 41 walks, 161.8 against 116.3 m per walking minute riding from
    # 50 m (50-80 m: 161 against 95-101, 80-120 m: 188 against 127-141; mounting, dismounting and refused rides
    # cost more than the mount gains), 40 against 39 arrived. Longer legs are not on the bench, riding stays for them
    # (before the dash: riding from 50 m arrived more often than on foot, 11 of 27 against 6 of 25)
    MOUNT_DISTANCE = 150.
    DISMOUNT_DISTANCE = 10.
    # Seconds to wait for the mount to show up or to go away, and for the button to show at all
    MOUNT_TIMEOUT = 5.
    MOUNT_ABSENT = 1.5
    # The HUD refused to ride here (nav soak: 5 of 13 tries, all next to where a walk got stuck or a gatherable):
    # no new try this close
    MOUNT_REFUSED_DISTANCE = 15.
    # A stuck walk marks what is ahead as blocked and goes around, this many times per waypoint
    REPLAN_MAX = 3
    # From this way around on, once, the roads (the game's walking paths) when they lead there with at least
    # ROAD_DETOUR_MIN metres on them and at most ROAD_DETOUR_EXTRA metres longer than the straight line: the walk
    # grid did not see what stopped the walk twice (nav soak: 13 of 41 stuck spots have a road of 20 m+ to the
    # target)
    # Metres round a target where standing reaches it, nav_reaches(): the gatherables of the bench arrive within
    # 3.5 m, the big ones within 5 m
    NAV_REACH_METRES = 3.5
    ROAD_DETOUR = 2
    ROAD_DETOUR_MIN = 20.
    ROAD_DETOUR_EXTRA = 100.
    # Directions a stuck walk steps back to, from its heading: straight back, then the sides with a dash. The way
    # back is not always free: the follower kibo trails right behind the character (nav soak: it stood behind
    # the character at the spots where back alone did not move)
    BACK_OFF = (180., 90., -90.)
    BACK_OFF_MOVED = 0.5
    # Metres ahead of the character that a stuck walk marks as blocked, and to its sides: a wall is wider
    # than one cell of the grid (4 m)
    OBSTACLE_AHEAD = (2., 4.5)
    OBSTACLE_SIDE = (-4., 0., 4.)
    # An obstacle of an earlier run is only trusted when walks got stuck on it this many times
    OBSTACLE_PERSIST = 2
    ROAD_OBSTACLE_PERSIST = ROAD_OBSTACLE_PERSIST
    # Outer-annulus minimap freeze & target-lock hijack thresholds
    MINIMAP_FREEZE_CORR = 0.93
    MINIMAP_FREEZE_DIFF = 0.35
    LOCKON_GOLD_SHARE = 0.30
    SKIP_VIA_MAX = 8.0
    SKIP_VIA_LAT = 6.0
    # Save the learned walk grid after this many metres walked, fixes closer than TRACK_STEP to the last one kept
    # are not part of the track
    LEARN_SAVE_METRES = 200.
    TRACK_STEP = 1.5
    # Links between parts of the navigation mesh: a via point with a kind (a LinkPoint of the route planner) is
    # where the walk leaves its part for the next point. 'jump' / 'gap': reach the take-off within LINK_TAKEOFF m,
    # run at the landing and jump, LINK_JUMPS taps LINK_JUMP_GAP seconds apart (the second in the air is the double
    # jump, higher and farther; the mesh's links assume up to 1.5 m up, 2.5 m across); 'drop': run on over the
    # edge; 'step': walk on, the stall jump does the rest.
    # Seconds the joystick is held towards the landing. A link worked when the character got LINK_ACROSS of the
    # way across; one that did not is a stuck walk there, marked so the plan stops using it
    LINK_TAKEOFF = 1.
    DROP_TAKEOFF = 1.6
    PAD_TAKEOFF = 3.0
    PAD_CROSS = 6.
    LINK_JUMPS = {'jump': 2, 'gap': 2}
    LINK_JUMP_GAP = 0.35
    LINK_HOLD = {'jump': 1.0, 'gap': 1.0, 'drop': 1.2, 'pad': 8.0}
    LINK_ACROSS = 0.8
    # Seconds at most at a walk towards the landing before a jump, until the player's arrow is this close to it;
    # at most this long for her to stand after
    LINK_TURN = 1.
    LINK_FACING = 20.
    LINK_SETTLE = 0.8
    # Metres off the line take-off -> landing that still count as across, an overshoot along it is fine
    LINK_CROSS = 2.
    # On foot, the dash (冲刺) every DASH_INTERVAL seconds while running to a waypoint more than DASH_REMAIN metres
    # away: 78 m in 12.4 s against 20.7 s, 6.3 against 3.75 m/s (dash probe 12-04, 12 dashes a run). A member's dash
    # has 3 charges that come back one a second (skillsub_logic 1000 ms); a swap to the next member gained nothing
    # (5.6 m/s, the swap takes 0.6 s). Not riding (the mount's own, 2 s, the camera swings), not by dead reckoning (it
    # would not know the speed), not to a link's take-off (it has to stop there)
    NAV_DASH = True
    DASH_INTERVAL = 1.
    DASH_REMAIN = 8.
    # Metres ahead on the way to the waypoint that have to be land for a dash, no water, no cliff, nothing blocked: a
    # dash in water dives and overshoots, one at an edge goes over it (bench 12-04 18:24: the two herbs on the island
    # west of 灰石遗迹, reached at 3.1 m without dashes, one ended in the lake below the island's west edge, one under
    # water)
    DASH_AHEAD = 6.
    # Fog of war: without a fix of the minimap the walk goes on by dead reckoning (DeadReckoning). Every
    # RECKON_RELOCATE metres reckoned nav_relocate() bounds the drift; a walk that can not relocate is lost after
    # RECKON_MAX metres. The local search of the minimap goes around the reckoned position, RECKON_RADIUS metres
    # plus RECKON_DRIFT of the metres reckoned
    RECKON_RELOCATE = 20.
    RECKON_MAX = 30.
    # Seconds since the last fix after which it is too old to reckon from: the loop stalled with the joystick held
    # (bench 12-04 23:14, a loaded host: 22 s without a frame, 98 m run past the waypoint, then 90 m "reckoned" at
    # once and the walk lost); the big map tells where she is instead
    RECKON_STALE = 3.
    # Every RECKON_BEACON metres reckoned, nav_beacon_fix() (a tracked node on the world HUD) resets the reckoning
    RECKON_BEACON = 8.
    RECKON_RADIUS = 3.
    RECKON_DRIFT = 0.15
    # Metres between two fixes of a reckoned walk (the big map, a tracked node) under which she made no way: the walk
    # is stuck. Reckoning moves on while she pushes at what the minimap does not show (homeicons, 12-04 09:28 in the
    # homestead: reckoned arrivals and the big map at the same spot five times, until GameTooManyClickError; every
    # RECKON_RELOCATE metres of a longer walk would do the same)
    RELOCATE_STILL = 1.5
    # Walk through the via points of the walk grid where the straight line is bad
    NAV_GRID = True
    # Use the roads and the object obstacles of the walk grid (off: the plain terrain classes, for comparisons)
    NAV_ROADS = True
    # Universal flying mount navigation (roulette-independent triple-jump / HUD-driven flight detection)
    NAV_FLY = True
    # Stop holding FLY_UP when flight stamina drops below this (cruising recovers stamina on hang-fly mounts)
    FLY_STAMINA_CLIMB_MIN = 0.35
    # Emergency gentle descent if stamina drops dangerously low while airborne
    FLY_STAMINA_LAND_MIN = 0.18
    # Resume climb / takeoff once stamina recovers above this
    FLY_STAMINA_RESUME = 0.72
    # Seconds to wait for FLY_DOWN HUD confirmation after jump-to-fly
    FLY_TAKEOFF_TIMEOUT = 1.6
    # Do not retry refused takeoff within this distance
    FLY_REFUSED_DISTANCE = 15.
    # Consecutive refused takeoffs where mount button was available before disabling flight for this session
    # (gracefully handles players with no flying mount equipped without spamming triple-jump)
    FLY_MAX_SESSION_FAILS = 3
    # Overhead (s) of takeoff + landing when comparing aerial ETA vs ground ETA
    FLY_TAKEOFF_OVERHEAD_S = 3.5
    # Fly across water crossings at least this long rather than slow swimming
    FLY_WATER_MIN = 15.
    # Conservative initial cruise speed estimate (m/s) before online measurement adapts to player's mount
    FLY_CRUISE_SPEED_DEFAULT = 4.2
    # Reference effective ground speed (m/s) for ETA comparisons (foot + dash)
    GROUND_SPEED_DEFAULT = 5.5
    # Maximum direct aerial hop distance (m): 400m default, 650m for stamina-free true flying mounts
    FLY_MAX_DIST = 400.
    FLY_MAX_DIST_TRUE = 650.
    # Stroll keeps the scan sphere useful: cruise this far above the ground, and only the next
    # lookahead metres of terrain can pull the flight up. Other tasks leave nav_fly_low_cruise off.
    # The numbers live next to fly_low_desired(); these names stay for the existing call sites.
    FLY_LOW_CLEARANCE = FLY_LOW_CLEARANCE
    FLY_LOW_LOOKAHEAD = FLY_LOW_LOOKAHEAD
    FLY_LOW_MAX_AGL = FLY_LOW_MAX_AGL
    # Minimum remaining distance (m) to trigger mid-air mount dash when ready
    FLY_DASH_REMAIN = 12.
    # Minimum remaining distance (m) to trigger ground mount dash when ready on clear land
    MOUNT_DASH_REMAIN = 20.
    MOUNT_DASH_AHEAD = 10.

    @cached_property
    def minimap(self) -> MinimapTracker:
        return MinimapTracker()

    @cached_property
    def joystick(self) -> Joystick:
        return Joystick(self.device)

    # Camera bearing learnt by the last walk, None if unknown
    map_camera = None
    # Riding is allowed: off for indoor features or when the caller wants to stay on foot
    map_mount = True
    # Stroll sets this: do not get off at the end of a route. Pads, low ceilings and a stuck mount still dismount.
    nav_keep_mounted = False
    # Stroll sets this: fly near the ground and climb only for the terrain just ahead.
    nav_fly_low_cruise = False
    # Party swap animations can temporarily hide both flight and mount buttons on CloudWeb.
    nav_mount_hud_grace_until = 0.
    FLY_RESUME_MIN = 10.
    # Her height (y) and where it was known (nav_height_set), and how far from there it still counts: plans to a
    # target of known height keep to the mesh layers of both ends
    nav_height = None
    nav_height_at = None
    NAV_HEIGHT_NEAR = 8.
    # Riding now, as the last mount_set() saw it
    nav_riding = False
    # Active flight mode (FLY_DOWN visible on HUD)
    nav_flying = False
    # Where the HUD last refused to ride, None if it did not
    nav_mount_refused = None
    # Where takeoff last failed and consecutive failed probes (when mount button was available)
    nav_fly_refused = None
    nav_fly_fails = 0
    # Per-plane flight availability: regional exploration level unlocks free flying independently per map
    _nav_fly_plane_fails = None
    _nav_fly_plane_locked = None
    _nav_fly_plane_confirmed = None
    # Whether tapping MOUNT_BUTTON directly summons an active flying mount (True = 0.5s instant takeoff)
    nav_default_mount_is_flyer = None
    # Online measured horizontal speeds (m/s) adapted per player's mount species / IV / DNA
    nav_fly_speed = None
    nav_mount_speed = None
    # Whether the player's active flying mount has a paraglider stamina bar (moveType=5 glider vs moveType=2/6 flyer)
    nav_fly_has_stamina = None
    # Timestamp of last aerial dismount (guards the ~5 s mount re-summon cooldown)
    nav_fly_land_time = 0.
    # Put the follower kibo away when stuck twice at one spot (nav_follower_away: it is away now, by the walk)
    NAV_FOLLOWER_AWAY = True
    nav_follower_away = False
    _nav_dismounting = False

    def map_init(self, plane, position=None, radius=None):
        """
        Args:
            plane: MapPlane keyword or plane id
            position: (x, z) where the character is, e.g. Teleport.landing, None to search the whole plane
            radius: Metres around `position` to search
        """
        self.minimap.set_plane(plane, position=position, radius=radius)
        self.map_camera = None
        self.nav_fly_refused = None
        if self.nav_fly_low_cruise and self.nav_keep_mounted:
            # A teleport invalidates the previous leg's airborne state and altitude estimate.
            self.nav_flying = self.nav_riding = False
            self._fly_low_est_y = None
            self.nav_mount_hud_grace_until = 0.
        self.nav_learned_load()

    def map_screenshot(self):
        """
        Returns:
            float: Time of the frame
        """
        start = time.time()
        self.device.screenshot()
        return (start + time.time()) / 2

    """
    Walk grid: detours, obstacles, learning
    """

    @cached_property
    def _nav_blocked(self):
        """
        Returns:
            dict: plane -> {(i, j): count} cells found blocked by stuck walks during this run
        """
        return {}

    @cached_property
    def _nav_blocked_flushed(self):
        """
        Returns:
            dict: plane -> {(i, j): count} of this run already added to the saved ones
        """
        return {}

    @cached_property
    def _nav_blocked_saved(self):
        """
        Returns:
            dict: plane -> {(i, j): count} cells found blocked by the earlier runs of this config
        """
        return {}

    @cached_property
    def _nav_blocked_decayed(self):
        return set()

    @cached_property
    def _nav_track(self):
        """
        Returns:
            dict: plane -> list of (x, z) walked since the last save, and the metres of it
        """
        return {}

    @cached_property
    def _nav_learned_planes(self):
        return set()

    @cached_property
    def nav_stats(self):
        """
        Returns:
            dict: Counters of what the walks did: 'jump', 'replan', 'mount', 'dismount'
        """
        return {}

    def _nav_count(self, key):
        self.nav_stats[key] = self.nav_stats.get(key, 0) + 1

    @cached_property
    def nav_story(self):
        """
        Returns:
            callable: condition -> True / False / None as the main story answers it where StoryQuest saved it last
                (config/<config>.story.json, tasks/story/progress.py), built once; StoryQuest drops it when it saves
                a new step
        """
        return story_condition(self.config)

    def nav_condition(self, condition):
        """
        Whether the account meets a condition of the game, e.g. '12045#106019#4' (quest 106019 歧路分途, its graph
        node 4 done), for the world gates (WorldGate.appear / disappear).

        Returns:
            bool | None: None if not known: StoryQuest never read the story, or a condition the story does not tell
        """
        return self.nav_story(condition)

    def nav_gates_closed(self, plane=None):
        """
        The world gates that close ground (air walls, poison boxes) and stand for this account as far as is known
        (closed_gates with nav_condition): one is open only when the account provably took it down or never had it
        put up; the owner, 12-04: the storm wall and the poison close 迹影崖谷 until 歧路分途 / 圣树的职责.

        Returns:
            list[WorldGate]: Of the plane, or of every plane. Plans keep out of them, World does not start there
        """
        planes = [plane] if plane is not None else sorted({gate.plane_id for gate in WorldGate.instances.values()})
        return [gate for p in planes for gate in closed_gates(p, self.nav_condition)]

    def nav_gate_at(self, plane, position):
        """
        Returns:
            WorldGate | None: A gate of nav_gates_closed() closing the ground at a position, None if none does
        """
        for gate in self.nav_gates_closed(plane):
            if gate.covers(float(position[0]), float(position[1])):
                return gate
        return None

    @cached_property
    def _nav_gate_masks(self):
        """
        Returns:
            dict: (plane, gate id) -> bool array of the walk grid's cells of the ground a gate closes
        """
        return {}

    def _nav_gate_mask(self, walk, gate):
        key = (walk.plane, gate.id)
        mask = self._nav_gate_masks.get(key)
        if mask is None:
            import cv2
            polygons = [MapRegion.instances[r].polygon for r in gate.regions if r in MapRegion.instances]
            if gate.footprint:
                polygons.append(gate.footprint)
            mask = np.zeros(walk.classes.shape, dtype=np.uint8)
            for polygon in polygons:
                points = np.array([[(x - walk.origin[0]) / walk.cell, (walk.origin[1] - z) / walk.cell]
                                   for x, z in polygon], dtype=np.int32)
                cv2.fillPoly(mask, [points], 1)
            mask = mask.astype(bool)
            self._nav_gate_masks[key] = mask
        return mask

    def nav_walk(self, plane=None):
        """
        Returns:
            WalkGrid: The walk grid of the plane with the obstacles found by stuck walks and the ground of the closed
                world gates blocked, None if the plane has none
        """
        plane = self.minimap.plane if plane is None else plane
        walk = load_walk(plane) if plane else None
        if walk is None:
            return None
        low = self._stroll_ignores_region_wall()
        blocked = set() if low else self.nav_blocked_cells(walk.plane)
        gates = self.nav_gates_closed(walk.plane)
        if low:
            gates = [gate for gate in gates if gate.footprint or gate.loop]
        if not blocked and not gates and self.NAV_ROADS:
            return walk
        classes = walk.classes.copy()
        walked = walk.walked.copy()
        if not self.NAV_ROADS:
            classes[(classes == ROAD) | (classes == OBSTACLE)] = LAND
        gate_mask = np.zeros_like(classes, dtype=bool)
        for gate in gates:
            mask = self._nav_gate_mask(walk, gate)
            gate_mask |= mask
        learned_only = np.zeros_like(classes, dtype=bool)
        for i, j in blocked:
            if classes[j, i] != BLOCKED and not gate_mask[j, i]:
                learned_only[j, i] = True
            classes[j, i] = BLOCKED
            walked[j, i] = False
        if gate_mask.any():
            classes[gate_mask] = BLOCKED
            walked[gate_mask] = False
        grid = WalkGrid(classes, walk.cell, walk.origin, plane=walk.plane)
        grid.walked = walked
        grid.learned_only_mask = learned_only
        return grid

    def nav_blocked_cells(self, plane):
        """
        Returns:
            set: Cells blocked for the walks of this run: found this run, or found by earlier stuck walks
                (verified ROAD cells require ROAD_OBSTACLE_PERSIST corroboration)
        """
        run_counts = self._nav_blocked.get(plane, {})
        saved_counts = self._nav_blocked_saved.get(plane, {})
        walk = load_walk(plane) if plane else None
        if walk is not None:
            return walk.filter_blocked(run_counts, saved_counts, persist=self.OBSTACLE_PERSIST,
                                       road_persist=self.ROAD_OBSTACLE_PERSIST)
        cells = set(run_counts)
        for cell, count in saved_counts.items():
            if count >= self.OBSTACLE_PERSIST:
                cells.add(cell)
        return cells

    def nav_plan(self, start, end, plane=None, radius=0., heights=None):
        """
        The way from start to end (WalkGrid.plan): the straight line if it is good, the game's navigation mesh to
        within `radius` of end, else the walk grid's A* around lakes, cliffs and the obstacles found by stuck walks.
        A plan that found nothing has no points, never the line to end (outside review 12-03, section 2).

        Args:
            heights: (y of start, y of end) where known, each may be None: the mesh layers nearest them

        Returns:
            WalkPath: .points ending at end or near it, .status, .ok
        """
        walk = self.nav_walk(plane) if self.NAV_GRID else None
        if walk is None:
            return WalkPath([tuple(end)], 'straight')
        return walk.plan(start, end, radius=radius, heights=heights)

    def nav_height_set(self, height, position):
        """
        Her height (y) where the walk knows it: the landing after a teleport, a target of known height she arrived
        at. It counts within NAV_HEIGHT_NEAR metres of where it was set
        """
        self.nav_height = height if height else None
        self.nav_height_at = tuple(position) if position is not None and height else None

    def nav_height_here(self, position):
        """
        Returns:
            float | None: Her height if the walk knows it for this position, else None
        """
        if self.nav_height is None or self.nav_height_at is None or position is None:
            return None
        dist_at = distance(position, self.nav_height_at)
        if dist_at > self.NAV_HEIGHT_NEAR:
            return None
        if dist_at > 3.5 and getattr(self.minimap, 'plane', None):
            walk = self.nav_walk()
            mesh = getattr(walk, 'mesh', None) if walk is not None else None
            if mesh is not None:
                ys = [
                    float(mesh.height(tr, position))
                    for tr in mesh.candidates(position, radius=2.0)
                    if mesh.contains(tr, position)
                ]
                if ys and max(ys) - min(ys) <= 3.5:
                    return ys[0]
        return self.nav_height

    def nav_height_track(self, position):
        """
        Follow her current mesh layer smoothly while walking across slopes and under overhangs, so mid-leg
        replans still know which vertical layer she stands on.
        """
        if self.nav_height is None or self.nav_height_at is None or position is None:
            return
        if distance(position, self.nav_height_at) > self.NAV_HEIGHT_NEAR:
            return
        walk = self.nav_walk()
        mesh = walk.mesh if walk is not None else None
        if mesh is None or mesh.vertex_y is None:
            return
        cands = mesh._candidates(position, 0., height=self.nav_height)
        if cands:
            self.nav_height = mesh.height(cands[0][1], position)
            self.nav_height_at = tuple(position)

    def nav_heights(self, here, waypoint):
        """
        Returns:
            tuple | None: (her height, the waypoint's) for a plan to a waypoint of known height, None to plan in 2D
                as before
        """
        if getattr(waypoint, 'height', None) is None:
            return None
        return self.nav_height_here(here), waypoint.height

    def nav_reaches(self, start, end, plane=None, metres=None, heights=None):
        """
        If the game's navigation mesh has a way from start to somewhere within `metres` of end: the mesh's exact
        directed reachability, through its triangles both ways, over the player's links only the way they go
        (a drop is one way down). The NPC mesh leaves out some steps the player takes: False is no way it knows.

        Args:
            metres: Where standing reaches end, default NAV_REACH_METRES
            heights: (y of start, y of end) where known: the mesh layers nearest them

        Returns:
            bool | None: None if the plane has no mesh or an end is off it
        """
        walk = load_walk(plane or self.minimap.plane)
        mesh = walk.mesh if walk is not None else None
        if mesh is None or start is None or end is None:
            return None
        return mesh.reaches(start, end, radius=self.NAV_REACH_METRES if metres is None else metres, heights=heights)

    def nav_road_path(self, start, end, plane=None):
        """
        Points to walk from start to end over the roads, see ROAD_DETOUR.

        Returns:
            list[tuple] | None: Ending at end, None if no road leads there or it is too long a way round
        """
        plane = plane or self.minimap.plane
        walk = self.nav_walk(plane)
        roads = load_roads(plane)
        # a plane without a road network (the homestead) walks the grid only
        if walk is None or roads is None or not self.NAV_ROADS:
            return None
        route = roads.route(walk, start, end)
        if route is None or route.road < self.ROAD_DETOUR_MIN:
            return None
        length, here = 0., start
        for point in route.points:
            length += distance(here, point)
            here = point
        if length > distance(start, end) + self.ROAD_DETOUR_EXTRA:
            return None
        return [tuple(p) for p in route.points]

    def _stroll_ignores_region_wall(self, gate=None):
        """
        Stroll's low cruise does not treat a quest air wall that is only a region outline as a hard ban.

        迹影崖谷's outline also covers the border teleports (唤雷遗迹, 帝那图姆). Blocking the whole
        region makes every leg from those landings `no_route obstacles` before the character moves.
        A wall with a real footprint or loop still stands. Learned stuck-cells are ignored too:
        one stuck walk was painting thousands of cells that the next leg then refused to cross.
        """
        if not getattr(self, 'nav_fly_low_cruise', False):
            return False
        if gate is None:
            return True
        return not gate.footprint and not gate.loop

    def nav_block(self, position, heading, wide=False):
        """
        Mark the ground ahead of a stuck character as blocked for the rest of the run

        Args:
            position: (x, z)
            heading: Bearing it was going to
            wide: Stuck at the same place again, mark a wider and deeper area
        """
        if self._stroll_ignores_region_wall():
            return
        walk = load_walk(self.minimap.plane)
        if walk is None:
            return
        cells = self._nav_blocked.setdefault(walk.plane, {})
        here = walk.cell_of(*position)
        rad = math.radians(heading)
        forward = (math.sin(rad), math.cos(rad))
        right = (math.cos(rad), -math.sin(rad))
        marked = set()
        near, far = self.OBSTACLE_AHEAD[0], (7. if wide else self.OBSTACLE_AHEAD[-1])
        side = 8. if wide else max(abs(v) for v in self.OBSTACLE_SIDE)
        # The whole area at half a cell, a mark with gaps lets the way around through it on a fine grid
        step = walk.cell / 2
        for ahead in np.arange(near, far + 1e-6, step):
            for offset in np.arange(-side, side + 1e-6, step):
                cell = walk.cell_of(position[0] + ahead * forward[0] + offset * right[0],
                                    position[1] + ahead * forward[1] + offset * right[1])
                if cell != here and walk.contains(*cell):
                    marked.add(cell)
        # One stuck walk counts once per cell
        for cell in marked:
            cells[cell] = cells.get(cell, 0) + 1
        logger.info(f'Obstacle at {position} heading {heading:.0f}, {len(cells)} cells blocked on {walk.plane}')

    def _learned_file(self, plane):
        """
        Returns:
            ConfigFile: config/<config name>.walk_<plane>.json, the cells walked, see WalkGrid.learned()
        """
        return ConfigFile(self.config, f'walk_{plane}')

    def _blocked_file(self, plane):
        """
        Returns:
            ConfigFile: config/<config name>.nav_<plane>.json, the obstacles stuck walks found, with their counts
        """
        return ConfigFile(self.config, f'nav_{plane}')

    def nav_learned_load(self):
        """
        Load the walked cells of this config into the walk grid of the current plane, once per plane
        """
        plane = self.minimap.plane
        if not plane or plane in self._nav_learned_planes:
            return
        self._nav_learned_planes.add(plane)
        walk = load_walk(plane)
        if walk is None:
            return
        count = walk.load_learned(self._learned_file(plane).load())
        if count:
            logger.info(f'Walk grid {plane}: {count} walked cells learned')
        data = self._blocked_file(plane).load()
        cell, origin = float(data.get('cell', walk.cell)), data.get('origin', walk.origin)
        saved = {}
        for i, j, n in data.get('blocked', []):
            # Cells of a grid of another size (4 m before the navigation mesh, 2 m after) as cells of this one
            for c in walk.cells_from([(int(i), int(j))], cell, origin):
                saved[c] = max(saved.get(c, 0), int(n))
        self._nav_blocked_saved[plane] = saved

    def nav_track_add(self, position):
        """
        A fix of the walk, for WalkGrid.learn(). Only where the character got on: a fix within TRACK_STEP of the last
        one kept is the character pushing at a wall, the error of the minimap (1-2 m) would put walked cells into
        the wall (bigmap 12-03: 438 of 5016 learned cells were blocked ones, and the plans went into a canyon)
        """
        plane = self.minimap.plane
        if not plane or position is None:
            return
        track = self._nav_track.setdefault(plane, [[], 0.])
        if track[0]:
            step = distance(track[0][-1], position)
            if step < self.TRACK_STEP:
                return
            track[1] += step
        track[0].append(tuple(position))

    def nav_fly_track_add(self, position):
        """
        A fix while flying on a mount (hook for flight-aware tasks such as `Stroll` to record aerial
        coverage and fire 100 m radar scans without teaching `WalkGrid` that mid-air cells are walkable).
        """
        return None

    def nav_no_fix(self):
        """The HUD may still have useful icons. Never feed a guessed position into track or coverage."""

    def nav_learn(self, force=False):
        """
        Give the walked track to the walk grid, save it when enough was walked
        """
        for plane, track in self._nav_track.items():
            points, metres = track
            if len(points) < 2 or (metres < self.LEARN_SAVE_METRES and not force):
                continue
            walk = load_walk(plane)
            if walk is None:
                continue
            added = walk.learn(points)
            self._learned_file(plane).save(walk.learned())
            logger.info(f'Walk grid {plane}: learned {metres:.0f} m of walking, {added} new cells')
            track[0] = points[-1:]
            track[1] = 0.
        self.nav_blocked_save()

    def nav_blocked_save(self):
        """
        Add the obstacles found this run to the ones of earlier runs and save them; a cell the character walked
        through since is not an obstacle, and unhit ROAD cells decay over clean runs.
        """
        for plane in sorted(set(self._nav_blocked) | set(self._nav_blocked_saved)):
            walk = load_walk(plane)
            if walk is None:
                continue
            cells = self._nav_blocked.get(plane, {})
            saved = self._nav_blocked_saved.setdefault(plane, {})
            flushed = self._nav_blocked_flushed.setdefault(plane, {})
            changed = False
            for cell, count in cells.items():
                new = count - flushed.get(cell, 0)
                if new > 0:
                    saved[cell] = saved.get(cell, 0) + new
                    flushed[cell] = count
                    changed = True
            for cell in list(saved):
                if walk.walked[cell[1], cell[0]] and cell not in cells:
                    del saved[cell]
                    changed = True
            if plane not in self._nav_blocked_decayed:
                if walk.decay_road_obstacles(saved, cells):
                    changed = True
                self._nav_blocked_decayed.add(plane)
            if cells or changed:
                self._blocked_file(plane).save({'plane': plane, 'cell': walk.cell, 'origin': list(walk.origin),
                                                'blocked': [[i, j, n] for (i, j), n in sorted(saved.items())]})

    """
    Mount
    """

    def mount_set(self, ride):
        """
        Get on or off the riding kibo.

        Args:
            ride (bool): True to ride

        Returns:
            bool: If the state is reached, False if the HUD refused (no mount button, a fight, water)

        Pages:
            in: page_main
        """
        logger.info(f'Mount set: {ride}')
        self.joystick.release()
        tapped = 0
        start = time.time()
        absent = None
        while time.time() - start < self.MOUNT_TIMEOUT:
            self.device.screenshot()
            now = time.time()
            if not self.is_in_main():
                if self.ui_additional():
                    continue
                continue
            if not self.is_mount_available():
                # Right after a teleport the button shows up a moment later than the HUD
                absent = absent or now
                if now - absent >= self.MOUNT_ABSENT:
                    logger.info('No mount button here')
                    self.nav_riding = False
                    return False
                continue
            absent = None
            if self.is_mounted() == ride:
                if ride and self._nav_should_feed_mount():
                    self.ensure_mount_fed()
                    if not self.is_mounted():
                        tapped = 0
                        start = time.time()
                        continue
                if tapped:
                    self._nav_count('mount' if ride else 'dismount')
                self.nav_riding = ride
                # A player may bind a flying mount as their default mount button: detect directly from HUD,
                # but treat low-hover on flight-locked maps (`FLY_UP` red 🚫) as ground mount (`MountMotion`).
                self.nav_flying = bool(ride and self.is_flying() and not self.is_fly_up_locked())
                self._nav_sync_speed_max(FlyMotion if self.nav_flying else (MountMotion if ride else MotionModel))
                if ride:
                    self.nav_mount_refused = None
                return True
            if tapped < 2 and now - start >= tapped * 2.5:
                self.joystick.tap(MOUNT_BUTTON)
                tapped += 1
        logger.warning(f'Mount set {ride}: no change on the HUD')
        if ride:
            self.nav_mount_refused = self.minimap.position
            self._nav_count('mount_refused')
        return False

    def ensure_on_foot(self) -> bool:
        """
        Reliably dismount from any active flying or ground mount to foot before world interactions
        (`景观点`, `建造增效设施`, `奇波解谜`, `宝箱`, `强敌`), since mounted state hides world build/photo prompts.
        Safe no-op when already on foot.
        """
        dev = getattr(self, 'device', None)
        if dev is None or not hasattr(dev, 'stuck_record_add'):
            return not bool(getattr(self, 'nav_riding', False))
        img = getattr(dev, 'image', None)
        if img is None and hasattr(dev, 'screenshot'):
            img = dev.screenshot()
        if not isinstance(getattr(img, 'ndim', None), int):
            return not bool(getattr(self, 'nav_riding', False))
        if self.is_flying():
            self.fly_land(dismount=True)
            return not self.is_mounted()
        if getattr(self, 'nav_riding', False) or self.is_mounted():
            return self.mount_set(False)
        return True

    def nav_mount_allowed(self):
        """
        Returns:
            bool: If a ride is worth a try here: allowed, and not right where the HUD refused it
        """
        if not self.map_mount:
            return False
        here, refused = self.minimap.position, self.nav_mount_refused
        return here is None or refused is None or distance(here, refused) >= self.MOUNT_REFUSED_DISTANCE

    def _nav_sync_speed_max(self, motion):
        setter = getattr(self.minimap, 'set_speed_max', None)
        if callable(setter):
            setter(getattr(motion, 'SPEED_MAX', None))

    def _nav_record_speed(self, motion, controller):
        est = getattr(controller, 'speed_est', None)
        if est is None or est < 1.2:
            return
        if motion is FlyMotion:
            self.nav_fly_speed = est if self.nav_fly_speed is None else 0.65 * self.nav_fly_speed + 0.35 * est
        elif motion is MountMotion:
            self.nav_mount_speed = est if self.nav_mount_speed is None else 0.65 * self.nav_mount_speed + 0.35 * est

    def _nav_effective_fly_speed(self):
        return self.nav_fly_speed if self.nav_fly_speed is not None else self.FLY_CRUISE_SPEED_DEFAULT

    def _nav_effective_ground_speed(self):
        mount_v = (self.nav_mount_speed or 0.) * 0.85
        return max(self.GROUND_SPEED_DEFAULT, mount_v)

    def _nav_mount_distance(self):
        # After a necessary dismount, get back on as soon as the next stretch is worth it.
        if self.nav_keep_mounted:
            return 20.
        if self.nav_mount_speed is not None and self.nav_mount_speed >= 8.5:
            return min(self.MOUNT_DISTANCE, 95.)
        return self.MOUNT_DISTANCE

    def _nav_dismount_for(self, end, link=False):
        """Pads and jumps always get off. The end of a route does too, unless the caller asked to stay mounted."""
        if link:
            return True
        return bool(end) and not self.nav_keep_mounted

    def _fly_plane_key(self, plane=None):
        """Normalize a MapPlane or numeric id for the per-plane flight state."""
        p = self.minimap.plane if plane is None else plane
        return int(getattr(p, 'id', p)) if p else 0

    def _fly_plane_fails_map(self):
        if self._nav_fly_plane_fails is None:
            self._nav_fly_plane_fails = {}
        return self._nav_fly_plane_fails

    def _fly_plane_locked_set(self):
        if self._nav_fly_plane_locked is None:
            self._nav_fly_plane_locked = set()
        return self._nav_fly_plane_locked

    def _fly_plane_confirmed_set(self):
        if self._nav_fly_plane_confirmed is None:
            self._nav_fly_plane_confirmed = set()
        return self._nav_fly_plane_confirmed

    def nav_fly_plane_allowed(self, plane=None):
        """
        Whether aerial flight is allowed on `plane` (enabled, mounting allowed, and neither regionally
        locked by exploration level nor disabled by repeated failed probes before flight is confirmed).
        Once free flight has succeeded on `plane` (`_fly_plane_confirmed_set`), transient local takeoff
        blocks under trees/combat only set `nav_fly_refused` locally and never disable the whole plane.
        """
        if not self.NAV_FLY or not self.map_mount:
            return False
        if self.nav_flying:
            return True
        pid = self._fly_plane_key(plane)
        if pid in self._fly_plane_confirmed_set():
            return True
        if pid in self._fly_plane_locked_set():
            return False
        if self.nav_fly_fails >= self.FLY_MAX_SESSION_FAILS:
            return False
        if self._fly_plane_fails_map().get(pid, 0) >= self.FLY_MAX_SESSION_FAILS:
            return False
        return True

    def nav_fly_allowed(self, plane=None):
        """
        Whether aerial flight can be attempted right here: plane-allowed and not right where takeoff just failed.
        """
        if not self.nav_fly_plane_allowed(plane=plane):
            return False
        if self.nav_flying:
            return True
        here, refused = self.minimap.position, self.nav_fly_refused
        return here is None or refused is None or distance(here, refused) >= self.FLY_REFUSED_DISTANCE

    def nav_flight_clear_of_gates(self, plane, a, b):
        """
        True if the direct aerial chord `a -> b` neither crosses any permanent or closed `air_wall` boundary loop
        (e.g. `WorldGate_200499` outer bay on 100000, `WorldGate_200500` central crystal airwall, `WorldGate_200135`
        on 101000) nor enters any closed `WorldGate` region/footprint polygon (storm walls, poison zones).
        """
        from tasks.map.route.planner import airwall_crossing_mask

        if plane and bool(airwall_crossing_mask([a], [b], int(plane))[0, 0]):
            return False
        gates = self.nav_gates_closed(plane)
        if self._stroll_ignores_region_wall():
            gates = [gate for gate in gates if gate.footprint or gate.loop]
        if not gates:
            return True
        ax, az = float(a[0]), float(a[1])
        bx, bz = float(b[0]), float(b[1])
        abx, abz = bx - ax, bz - az
        def _segment_hits_poly(poly) -> bool:
            n = len(poly)
            for idx in range(n):
                cx, cz = poly[idx]
                dx, dz = poly[(idx + 1) % n]
                cdx, cdz = dx - cx, dz - cz
                d1 = cdx * (az - cz) - cdz * (ax - cx)
                d2 = cdx * (bz - cz) - cdz * (bx - cx)
                if not ((d1 > 0. and d2 < 0.) or (d1 < 0. and d2 > 0.)):
                    continue
                d3 = abx * (cz - az) - abz * (cx - ax)
                d4 = abx * (dz - az) - abz * (dx - ax)
                if (d3 > 0. and d4 < 0.) or (d3 < 0. and d4 > 0.):
                    return True
            return False

        region_gates = []
        for gate in gates:
            if gate.loop and _segment_hits_poly(gate.loop):
                return False
            if gate.footprint and not gate.regions:
                # Exact floating-point polygon test avoids 2m grid int32 truncation falsely trapping
                # exterior targets right outside a dungeon airwall border (e.g. pl=62061 at x=215.181 vs 215.0).
                if gate.covers(ax, az) or gate.covers(bx, bz) or _segment_hits_poly(gate.footprint):
                    return False
            else:
                region_gates.append(gate)
        if not region_gates:
            return True
        walk = load_walk(plane) if plane else None
        if walk is None:
            return True
        i, j, _, _ = walk._samples(a, b)
        inside = (i >= 0) & (i < walk.width) & (j >= 0) & (j < walk.height)
        if not inside.any():
            return True
        ii, jj = i[inside], j[inside]
        bi, bj = walk.cell_of(bx, bz)
        ai, aj = walk.cell_of(ax, az)
        for gate in region_gates:
            mask = self._nav_gate_mask(walk, gate)
            hits = mask[jj, ii]
            if not hits.any():
                continue
            if not gate.covers(ax, az) and not gate.covers(bx, bz):
                interior = ((ii != bi) | (jj != bj)) & ((ii != ai) | (jj != aj))
                if not (hits & interior).any():
                    continue
            return False
        return True

    def nav_has_roof_above(self, plane, position, height):
        """
        True if the 3D navigation mesh has another layer significantly above `(position, height)`
        (e.g. an underground cave entrance at y=208.7 m beneath a y=300 m cliff roof, or an
        under-bridge / tree-root hollow tucked just inside Recast's wall margin below a +5 m shelf),
        meaning an open-air flying mount cannot descend onto it from above.
        """
        if height is None or not plane:
            return False
        walk = load_walk(plane)
        mesh = walk.mesh if walk is not None else None
        if mesh is None:
            return False
        pt = (float(position[0]), float(position[1]))
        h = float(height)
        contains_any = False
        for tri in mesh.candidates(pt, radius=0.5):
            if mesh.contains(tri, pt):
                contains_any = True
                if mesh.height(tri, pt) > h + 5.0:
                    return True
        if not contains_any:
            # Target coordinate sits inside Recast's ~0.5 m wall erosion (e.g. tucked in a recessed
            # hollow under a bridge/streambank overhang like 雾叶密林 wumi 2610144 at y=126.2 under y=131.6):
            # if every nearby NavMesh surface within 1.8 m is >= +4.0 m overhead while the target's own
            # ground floor (`h ± 2.5 m`) opens out within 7.5 m, treat it as covered so we approach via
            # the lower floor rather than drop-landing onto the roof above it.
            near_ys = [float(mesh.height(tri, pt)) for tri in mesh.candidates(pt, radius=1.8)]
            if near_ys and min(near_ys) > h + 4.0:
                outer_ys = [float(mesh.height(tri, pt)) for tri in mesh.candidates(pt, radius=7.5)]
                if any(abs(y - h) <= 2.5 for y in outer_ys):
                    return True
        return False

    def nav_flight_profile(self, plane, start, target, target_y=None):
        """
        Terrain elevation profile `(start_y, end_y, peak_y)` along the straight aerial line from `start`
        to `target` using the 3D navigation mesh. Returns `(None, None, None)` when unavailable.
        """
        if not plane or start is None or target is None:
            return None, None, None
        walk = load_walk(plane)
        mesh = walk.mesh if walk is not None else None
        if mesh is None:
            return None, None, None

        def _clamped_height(tri, p):
            hy = float(mesh.height(tri, p))
            if getattr(mesh, 'vertex_y', None) is not None:
                vy = mesh.vertex_y[mesh.triangles[tri]]
                hy = min(max(hy, float(vy.min())), float(vy.max()))
            return hy

        def _heights_at(pt, radius=2.0, exact=True):
            p = (float(pt[0]), float(pt[1]))
            if exact:
                return [mesh.height(tri, p) for tri in mesh.candidates(p, radius=radius) if mesh.contains(tri, p)]
            return [_clamped_height(tri, p) for tri in mesh.candidates(p, radius=radius)]

        start_y = self.nav_height_here(start)
        if start_y is None:
            hs = _heights_at(start)
            if not hs:
                return None, None, None
            start_y = min(hs)
        if target_y is not None:
            end_y = float(target_y)
        else:
            hs = _heights_at(target)
            # When caller omits target_y (e.g. a 2D ground waypoint or nearby chest indicator), select the
            # mesh layer nearest our starting elevation rather than an unrelated overhead cliff/sky-island.
            end_y = min(hs, key=lambda h: abs(h - start_y)) if hs else start_y
        peak_y = max(start_y, end_y)
        cap = peak_y + 25.0
        chord_len = distance(start, target)
        steps = max(9, min(48, int(chord_len / 6.0) + 2))
        for k in range(1, steps):
            t = k / float(steps)
            mid = (start[0] + (target[0] - start[0]) * t, start[1] + (target[1] - start[1]) * t)
            hs = [h for h in _heights_at(mid, radius=1.8, exact=False) if h <= cap]
            if hs:
                peak_y = max(peak_y, max(hs))
        # Clear surrounding tower parapets / courtyard rims (e.g. 狼嚎平原 (-277.0,-597.2,y=169.4) inside a 175m rim)
        if target_y is not None and not self.nav_has_roof_above(plane, target, end_y):
            rim_hs = [h for h in _heights_at(target, radius=8.5, exact=False) if end_y < h <= end_y + 14.0]
            if rim_hs:
                peak_y = max(peak_y, max(rim_hs) + 4.0)
        return start_y, end_y, peak_y

    def nav_flight_ahead(self, plane, here, target, lookahead=None):
        """
        Ground to follow for a low cruise, along the next `lookahead` metres.

        Uses the lowest mesh at each sample, so a cliff or tower beside the path does not become
        the cruise altitude. A rise in the path itself is followed, at most FLY_LOW_RISE_CAP.
        A wall within 8 m can add at most FLY_LOW_WALL_CAP, enough to clear a lip without
        climbing the whole cliff. The window is FLY_LOW_LOOKAHEAD (ok-kibo looks 8-22 m, not 50).

        Returns:
            tuple[float | None, float | None]: (start_y, ground_y)
        """
        if here is None or target is None or not plane:
            return None, None
        if lookahead is None:
            lookahead = self.FLY_LOW_LOOKAHEAD
        span = distance(here, target)
        if span > lookahead and span > 1.:
            scale = float(lookahead) / float(span)
            end = (
                here[0] + (target[0] - here[0]) * scale,
                here[1] + (target[1] - here[1]) * scale,
            )
        else:
            end = (float(target[0]), float(target[1]))
        walk = load_walk(plane)
        mesh = walk.mesh if walk is not None else None
        if mesh is None:
            return None, None

        def ground_at(pt):
            inside = [
                float(mesh.height(tri, pt))
                for tri in mesh.candidates(pt, radius=2.0)
                if mesh.contains(tri, pt)
            ]
            if inside:
                return min(inside)
            near = [float(mesh.height(tri, pt)) for tri in mesh.candidates(pt, radius=2.0)]
            return min(near) if near else None

        dx = float(end[0]) - float(here[0])
        dz = float(end[1]) - float(here[1])
        length = math.hypot(dx, dz) or 1.
        side_x, side_z = -dz / length, dx / length
        floors = []
        extra = 0.
        steps = 6
        for i in range(steps + 1):
            t = i / float(steps)
            pt = (float(here[0]) + dx * t, float(here[1]) + dz * t)
            floor = ground_at(pt)
            if floor is None:
                continue
            floors.append(floor)
            if t * length <= 20.:
                for off in (8., -8.):
                    side = ground_at((pt[0] + side_x * off, pt[1] + side_z * off))
                    if side is not None and side > floor + 10.:
                        extra = max(extra, min(side - floor, FLY_LOW_WALL_CAP))
        if not floors:
            return None, None
        start_y = floors[0]
        # Follow the path as it rises, but not a cliff that is still beyond this short window.
        # A cliff that is still beyond this short window is not the cruise altitude. The cap is
        # what the 100 m sphere can spare: clearance plus a small rise, then fly_low_desired()
        # clamps the result again.
        ground_y = min(max(floors), start_y + FLY_LOW_RISE_CAP) + extra
        return start_y, ground_y

    def nav_flight_climb_need(self, plane, start, target, target_y=None):
        """
        Estimated vertical climb (metres) required to fly cleanly from `start` over any ridge to `target`.
        Uses the 3D navigation mesh when available; returns 0.0 when downhill/flat or no mesh is loaded.
        """
        start_y, _, peak_y = self.nav_flight_profile(plane, start, target, target_y=target_y)
        if start_y is None or peak_y is None:
            return 0.
        cap = 180.0 if self.nav_fly_has_stamina is False else 60.0
        return min(max(0., peak_y - start_y + 3.0), cap)

    def _fly_max_dist(self):
        return self.FLY_MAX_DIST_TRUE if self.nav_fly_has_stamina is False else self.FLY_MAX_DIST

    def _nav_target_has_roof(self, plane, target, height=None, start=None) -> bool:
        """
        Roof/overhang check that also protects `height=None` ground waypoints by resolving the mesh layer
        nearest `start` (or `self.minimap.position`) before checking `nav_has_roof_above`.
        """
        if not plane:
            return False
        eff_y = height
        if eff_y is None:
            ref = start if start is not None else getattr(self.minimap, 'position', None)
            _, eff_y, _ = self.nav_flight_profile(plane, ref or target, target, target_y=None)
        if eff_y is None:
            return False
        if self.nav_has_roof_above(plane, target, eff_y):
            return True
        walk = self.nav_walk(plane)
        mesh = getattr(walk, 'mesh', None) if walk is not None else None
        if mesh is None:
            return False
        has_vy = getattr(mesh, 'vertex_y', None) is not None and hasattr(mesh, 'triangles')
        for tr in mesh.candidates(target, radius=2.2):
            hy = float(mesh.height(tr, target))
            if has_vy:
                vy = mesh.vertex_y[mesh.triangles[tr]]
                hy = min(max(hy, float(vy.min())), float(vy.max()))
            if hy > float(eff_y) + 5.0:
                return True
        return False

    def _should_fly_shortcut(self, here, target, path, walk=None, height=None):
        """
        Universal ETA-based decision to fly directly from `here` to `target`:
        adapts automatically to every player's measured mount speeds and mount class —
        on slower hang-fly gliders (`moveType=5`), flies for unreachable targets, water crossings,
        and extreme cliff detours (>= 2.4x & >= 120 m); on fast true flying mounts (`moveType=2/6`),
        flies medium/long legs whenever aerial ETA clearly beats ground ETA.
        """
        if not self.nav_fly_allowed():
            return False
        straight = distance(here, target)
        plane = self.minimap.plane
        # When no ground path exists to the target's elevation layer (path is None, e.g. a floating 星律 or
        # rock pillar 5-14 m away) or target with explicit height sits on a >=5m cliff ledge nearby, allow
        # short-hop vertical takeoff; keep >=18m floor for un-heighted 2D ground walks that already have a path.
        if path is None:
            min_dist = 2.0
        elif height is not None and plane and self.nav_flight_climb_need(plane, here, target, target_y=height) >= 5.0:
            min_dist = 6.0
        else:
            min_dist = 18.0 if height is None else 15.0
        if straight < min_dist or straight > self._fly_max_dist():
            return False
        if plane and not self.nav_flight_clear_of_gates(plane, here, target):
            return False
        if plane and self._nav_target_has_roof(plane, target, height=height, start=here):
            return False
        if path is None:
            return True
        points = list(path)
        if not points:
            return True
        ground_len = 0.
        water_len = 0.
        prev = here
        for pt in points:
            ground_len += distance(prev, pt)
            if walk is not None:
                water_len += walk.line(prev, pt).water
            prev = pt
        if water_len >= self.FLY_WATER_MIN:
            return True
        climb_need = self.nav_flight_climb_need(plane, here, target, target_y=height)
        # First-flight session probe: before we have measured the player's air mount, probe once on an
        # open-air leg so stamina-free fast flyers (e.g. 森彩灵蝶, 碧羽灵龙) are discovered immediately
        # while no-fly accounts cleanly disable after FLY_MAX_SESSION_FAILS probes.
        if self.nav_fly_has_stamina is None and self.nav_fly_speed is None:
            if straight >= 35.:
                return True
        v_fly = self._nav_effective_fly_speed()
        is_slow_glider = self.nav_fly_has_stamina is True or (self.nav_fly_has_stamina is None and v_fly < 5.5)
        if is_slow_glider:
            # Slower hang-fly gliders win decisively on extreme detours (>= 2.4x and >= 120 m),
            # unless the target sits atop a sheer >22 m cliff that a ground bounce-pad path already climbs.
            if climb_need > 22.0:
                return False
            return ground_len >= max(2.4 * straight, 120.)
        # Confirmed stamina-free true flying mount (moveType 2 / 1|2 / 2|3 / 6):
        # zero climb penalty and ignores terrain/fences/pads/slopes — fly any >=28m detour, climb, link, or faster leg.
        has_link = any(getattr(pt, 'kind', None) in self.LINK_HOLD for pt in points)
        v_ground = self._nav_effective_ground_speed()
        air_eta = straight / max(v_fly, 1.5) + (0. if self.nav_flying else self.FLY_TAKEOFF_OVERHEAD_S)
        ground_eta = ground_len / max(v_ground, 1.5) + water_len * 0.35
        if self.nav_fly_has_stamina is False and (straight >= 28. or climb_need >= 5.0):
            if ground_len >= 1.25 * straight or climb_need >= 5.0 or has_link or air_eta + 1.5 < ground_eta:
                return True
        return air_eta + max(6., 0.20 * ground_eta) < ground_eta

    def _nav_is_cloud(self) -> bool:
        """True when running against CloudWeb (WebRTC video stream + CDP synthetic multi-touch)."""
        return bool(getattr(getattr(self, 'device', None), 'is_cloud_web', False))

    def _nav_flight_tuning(self) -> dict:
        """
        Platform-aware closed-loop flight tolerances.
        CloudWeb adds ~180-350 ms of WebRTC encode/network/decode latency and slight CDP touch jitter
        compared to local ADB/MaaTouch, so it uses:
        - Longer takeoff confirmation windows (`+0.45 s`) so mount/flight HUD transitions never time out early
        - Conservative climb-rate factor (`0.85x`) + wider vertical clearance (`+4.0 m`) + per-frame `dt` cap
          (`0.45 s`) so stream hiccups never overestimate altitude or trigger premature `DESCEND` ("高处上不去")
        - Adjusted flat-ground drop lead (`0.60 s`, cap `7.0 m`) + wider on-foot closed-loop touch-up (`20 m`)
        """
        is_cloud = self._nav_is_cloud()
        return {
            'is_cloud': is_cloud,
            'takeoff_pad_s': 0.45 if is_cloud else 0.0,
            'drop_lead_s': 0.60 if is_cloud else 0.35,
            'drop_cap_m': 7.0 if is_cloud else 4.8,
            'spire_lead_s': 0.61 if is_cloud else 0.50,
            'spire_cap_m': 5.4 if is_cloud else 4.2,
            'touchup_radius_m': 20.0 if is_cloud else 15.0,
            'climb_eff': 0.85 if is_cloud else 1.0,
            'cliff_margin_m': 4.0 if is_cloud else 1.5,
            'climb_dt_cap': 0.45 if is_cloud else 0.60,
        }

    def fly_takeoff(self, climb_s=1.0, heading=None, _fed_retry=False):
        """
        Universal roulette-independent takeoff into active flight mode (`FLY_DOWN` confirmed on HUD):
        1. Already flying -> keep flying (handles players whose default mount IS a flying mount).
        2. Currently on ground/hybrid mount -> try double-jump (hybrid `moveType=1|2` lift-off);
           if still on ground mount (`moveType=1`), dismount to foot first.
        3. On foot -> roughly align camera if far off `heading`, then triple-tap Jump (with 1 extra
           recovery tap if the first tap right after teleport was swallowed) to invoke the game's
           universal auto-air-mount slot.
        4. Optional initial climb pulse while respecting `flight_stamina()`.

        Returns:
            bool: True if airborne in active flying mode
        """
        logger.info(f'Fly takeoff (climb={climb_s:.1f}s)')
        self.joystick.release()
        self.joystick.fly_vertical_release()
        self.device.screenshot()
        if not self.is_in_main():
            self.ui_additional()
            self.device.screenshot()

        plane_id = self._fly_plane_key()
        mount_avail = self.is_mount_available()
        if (
            not mount_avail
            and self.is_in_main()
            and (self.nav_default_mount_is_flyer is True or self.nav_fly_has_stamina is not None)
        ):
            # Right-side MOUNT_BUTTON HUD can fade in ~0.2-0.4s after `is_in_main()` clears post-teleport loading.
            hud_fade = Timer(0.65, count=3).start()
            while not hud_fade.reached():
                self.device.screenshot()
                if self.is_mount_available():
                    mount_avail = True
                    break
        if not _fed_retry and mount_avail and self._nav_should_feed_mount(allow_flagged=True):
            self.ensure_mount_fed()
            self.device.screenshot()
            mount_avail = self.is_mount_available()
        if not self.is_flying():
            # Wait out the full ~5.5 s post-dismount mount cooldown once if we just landed from a previous flight
            if mount_avail and self.nav_fly_land_time > 0.:
                since_land = time.time() - self.nav_fly_land_time
                if 0. <= since_land < 5.5 and (
                        self.nav_default_mount_is_flyer is not False or self.nav_fly_has_stamina is not None):
                    wait_cd = min(5.5 - since_land, 5.5)
                    logger.info(f'Fly takeoff: post-dismount cooldown ({since_land:.1f}s), waiting {wait_cd:.1f}s')
                    cd_timer = Timer(wait_cd).start()
                    while not cd_timer.reached():
                        self.device.screenshot()

            def _confirm_fly_up_plane_locked():
                if not (self.is_flying() and self.is_fly_up_locked()):
                    return False
                # Once free flight has already succeeded on `plane_id`, regional Exploration Lv.2 flight is
                # proven unlocked for the account; a brief summon fade-in over red foliage/flowers must never
                # lock the entire plane. Wait briefly for `FLY_UP` to finish fading in and continue flying.
                if plane_id in self._fly_plane_confirmed_set():
                    fade = Timer(0.35, count=2).start()
                    while not fade.reached():
                        self.device.screenshot()
                        if not self.is_flying() or not self.is_fly_up_locked():
                            break
                    return False
                # Unconfirmed plane: require 3 consecutive checks across >= 0.4s so HUD summon fade-in
                # (where FLY_DOWN appears ~0.15s before FLY_UP over red scenery) never false-locks the plane.
                for _ in range(2):
                    confirm = Timer(0.2, count=1).start()
                    while not confirm.reached():
                        self.device.screenshot()
                    if not (self.is_flying() and self.is_fly_up_locked()):
                        return False
                logger.info(f'Fly takeoff: FLY_UP locked (🚫) on plane {plane_id}, locking plane flight')
                self._fly_plane_locked_set().add(plane_id)
                self.nav_flying = True
                self.fly_land(dismount=True, quick=True)
                self._nav_count('fly_plane_locked')
                return True

            def _try_default_mount():
                if not (not self.nav_riding and not self.is_mounted() and mount_avail
                        and self.nav_default_mount_is_flyer is not False
                        and callable(getattr(self.joystick, 'tap', None))):
                    return 'skip'
                self._tap_mount_button_quick()
                t0 = time.time()
                mount_wait = 1.0 + self._nav_flight_tuning()['takeoff_pad_s']
                while time.time() - t0 < mount_wait:
                    self.device.screenshot()
                    if self.is_flying():
                        if _confirm_fly_up_plane_locked():
                            return 'locked'
                        self.nav_default_mount_is_flyer = True
                        return 'flying'
                    if self.is_mounted():
                        self.nav_riding = True
                        return 'ground'
                return 'none'

            # Align camera toward heading before default-mount takeoff as well, so default flying mounts
            # (e.g. 森彩灵蝶 after stepping backward away from a cliff) take off facing the destination
            # rather than 180 deg backward.
            if (
                not self.nav_riding
                and not self.is_mounted()
                and heading is not None
                and self.map_camera is not None
                and abs(angle_diff(heading, self.map_camera)) > 70.
            ):
                self.camera_set(heading, threshold=45, trials=1)

            # Fast-path for players whose default mount (`当前骑乘`) IS a flying mount (~0.5 s instant takeoff)
            if _try_default_mount() == 'locked':
                return False

            # Only probe hybrid mount lift-off when actually riding (avoids yellow foliage false-positives on foot)
            if not self.is_flying() and self.nav_riding and self.is_mounted():
                self.joystick.double_jump(gap=0.24)
                t0 = time.time()
                hybrid_wait = 0.55 + self._nav_flight_tuning()['takeoff_pad_s']
                while time.time() - t0 < hybrid_wait:
                    self.device.screenshot()
                    if self.is_flying():
                        break
                if not self.is_flying():
                    self.nav_default_mount_is_flyer = False
                    self.mount_set(False)
            elif not self.is_flying() and self.is_mounted() and self.nav_riding:
                self.mount_set(False)
            if not self.is_flying():
                if heading is not None and self.map_camera is not None \
                        and abs(angle_diff(heading, self.map_camera)) > 70.:
                    self.camera_set(heading, threshold=45, trials=1)

                def _try_triple_jump():
                    self.joystick.triple_jump(gap=0.28)
                    t0 = time.time()
                    retried = False
                    while time.time() - t0 < self.FLY_TAKEOFF_TIMEOUT:
                        self.device.screenshot()
                        if self.is_flying():
                            return True
                        if not retried and time.time() - t0 >= 0.55:
                            # First jump right after teleport can be absorbed: 1 extra tap completes the 3rd jump
                            self.joystick.jump()
                            retried = True
                    return False

                tripled = _try_triple_jump()
                if not tripled and not mount_avail and self.is_mount_available():
                    mount_avail = True
                    if self.nav_default_mount_is_flyer is True:
                        if _try_default_mount() == 'locked':
                            return False
                if not self.is_flying() and not tripled and mount_avail:
                    # Wait out remaining cooldown if not waited above (e.g. first ground-default retry)
                    since_land = time.time() - self.nav_fly_land_time
                    if self.nav_fly_land_time > 0. and since_land < 6.0:
                        wait_cd = min(max(5.5 - since_land, 0.8), 5.5)
                        logger.info(f'Fly takeoff: post-dismount cooldown ({since_land:.1f}s), '
                                    f'waiting {wait_cd:.1f}s and retrying once')
                        cd_timer = Timer(wait_cd).start()
                        while not cd_timer.reached():
                            self.device.screenshot()
                        if self.nav_default_mount_is_flyer is True:
                            if _try_default_mount() == 'locked':
                                return False
                        if not self.is_flying():
                            _try_triple_jump()

                    # Displacement-verified escape under cover (tree canopy, teleport crystal, wall, rock):
                    # step ~4 m in an open direction that actually moves >= 2 m on minimap, then retry takeoff.
                    if not self.is_flying() and self.nav_fly_has_stamina is not None \
                            and self._fly_plane_fails_map().get(plane_id, 0) == 0:
                        base_dir = heading if heading is not None else (self.map_camera or 0.)
                        self.joystick.camera = self.map_camera or 0.
                        retries = 0
                        for turn in (180., 90., -90., 0.):
                            if retries >= 2 or self.is_flying():
                                break
                            step_dir = (base_dir + turn) % 360.
                            before = self.minimap.position
                            logger.info(f'Fly takeoff: blocked under cover, stepping {step_dir:.0f} to open clearing')
                            self.joystick.hold(step_dir, 1.0, run=True)
                            self.device.screenshot()
                            after = self.minimap.update(self.device.image, rotation=False).position
                            moved = distance(before, after) if (before is not None and after is not None) else 99.
                            if moved < 2.0:
                                logger.info(
                                    f'Fly takeoff: escape dir {step_dir:.0f} blocked (moved {moved:.1f}m), pivot'
                                )
                                continue
                            retries += 1
                            if self.nav_default_mount_is_flyer is True:
                                status = _try_default_mount()
                                if status == 'locked':
                                    return False
                                if status == 'flying':
                                    break
                            if not self.is_flying() and _try_triple_jump():
                                break

            if _confirm_fly_up_plane_locked():
                return False

        if not self.is_flying():
            logger.info('Fly takeoff: flying HUD did not appear')
            self.nav_flying = False
            self.nav_fly_refused = self.minimap.position
            if mount_avail:
                fails = self._fly_plane_fails_map()
                fails[plane_id] = fails.get(plane_id, 0) + 1
                if self.nav_fly_has_stamina is None:
                    self.nav_fly_fails = fails[plane_id]
            self._nav_count('fly_refused')
            return False

        self.nav_riding = True
        self.nav_flying = True
        self.nav_fly_refused = None
        self.nav_fly_fails = 0
        self._fly_plane_fails_map()[plane_id] = 0
        self._fly_plane_confirmed_set().add(plane_id)
        if self.nav_fly_has_stamina is None:
            # Confirm across 3 frames (0.15s apart) so a bright cliff/water takeoff backdrop never misclassifies
            # a stamina-free true flyer (e.g. 森彩灵蝶) as a stamina glider.
            s_hits = int(self.flight_stamina() is not None)
            for _ in range(2):
                if not s_hits:
                    break
                confirm = Timer(0.15, count=1).start()
                while not confirm.reached():
                    self.device.screenshot()
                if self.flight_stamina() is not None:
                    s_hits += 1
                else:
                    s_hits = 0
                    break
            self.nav_fly_has_stamina = s_hits >= 3
        self._nav_sync_speed_max(FlyMotion)
        self._nav_count('fly_takeoff')
        if not _fed_retry and self._nav_should_feed_mount():
            self.ensure_mount_fed()
            if not self.is_flying():
                return self.fly_takeoff(climb_s=climb_s, heading=heading, _fed_retry=True)

        if climb_s > 0:
            self._fly_climb_pulse(climb_s)
        return True

    def _fly_climb_pulse(self, seconds):
        """Hold `FLY_UP` for up to `seconds`, stopping early if stamina dips below `FLY_STAMINA_CLIMB_MIN`."""
        end_t = time.time() + max(seconds, 0.)
        check_stam = self.nav_fly_has_stamina is not False
        no_stam_streak = 0
        self.joystick.fly_up_hold(True)
        try:
            while time.time() < end_t:
                if hasattr(self.joystick, 'action_keepalive'):
                    self.joystick.action_keepalive()
                self.device.screenshot()
                if self.minimap.plane:
                    res = self.minimap.update(self.device.image, now=time.time(), rotation=False)
                    if res.position is not None:
                        self.device.stuck_record_clear()
                if not self.is_flying():
                    break
                if check_stam:
                    stam = self.flight_stamina()
                    if stam is None:
                        no_stam_streak += 1
                        if no_stam_streak >= 3:
                            logger.info('Fly climb: 3 airborne frames with no stamina bar -> stamina-free true flyer')
                            self.nav_fly_has_stamina = False
                            check_stam = False
                    else:
                        no_stam_streak = 0
                        if stam < self.FLY_STAMINA_CLIMB_MIN:
                            logger.info(f'Fly climb stopped early at stamina {stam:.2f}')
                            break
        finally:
            self.joystick.fly_vertical_release()

    def _tap_mount_button_quick(self):
        self.joystick.tap(MOUNT_BUTTON, wait_ms=80)

    def fly_land(self, dismount=True, quick=False, drop_height=0.):
        """
        Cleanly exit flight: release controls, descend first whenever high above the ground
        (`drop_height > 8.5 m`, preventing fall damage and landing atop canopies/poles), and
        dismount to foot.
        """
        # Leaving the cruise. The next takeoff must not inherit a height from a flight that just landed.
        self._fly_low_est_y = None
        if dismount and quick and self.nav_flying:
            self.joystick.fly_vertical_release()
            if drop_height > 8.5:
                # High-altitude arrival (after climbing over a ridge/canopy): descend safely on the mount
                # before dismounting so the character never takes fatal fall damage or lands atop tall props.
                self.joystick.release()
                descend_s = min(12.0, max(0.6, (drop_height - 5.5) / 6.5))
                logger.info(f'Fly land: descending {descend_s:.1f}s from ~{drop_height:.0f}m before dismount')
                self.joystick.fly_down_hold(True)
                t_desc = time.time()
                try:
                    while time.time() - t_desc < descend_s:
                        self.device.screenshot()
                        if not self.is_flying():
                            break
                finally:
                    self.joystick.fly_vertical_release()
                if self.is_flying() or self.is_mounted():
                    self._tap_mount_button_quick()
            else:
                # Proven on live true-flyer probe: an 80 ms tap on MOUNT_BUTTON *before* lifting CONTACT_JOYSTICK
                # registers on the very first frame (0.54 s to grounded, 3.4 m drift vs 12 m+ when a 40 ms tap
                # immediately followed joystick.release()).
                self._tap_mount_button_quick()
                self.joystick.release()
            t0 = time.time()
            retried = False
            while time.time() - t0 < 2.4:
                self.device.screenshot()
                if not self.is_flying() and not self.is_mounted():
                    self._nav_count('dismount')
                    break
                if not retried and time.time() - t0 >= 0.8:
                    self._tap_mount_button_quick()
                    retried = True
            # Brief settle so ballistic vertical drop finishes and character feet touch the ground
            # before follow-up actions (star-link entry, camera pan, interaction).
            t_settle = time.time()
            init_res = self.minimap.update(self.device.image, rotation=False)
            prev_pos = init_res.position
            settled_cone = getattr(init_res, 'camera', None)
            min_settle = 0.45 if drop_height > 4.0 else 0.25
            while time.time() - t_settle < 1.0:
                now = self.map_screenshot()
                cur_res = self.minimap.update(self.device.image, now=now, rotation=False)
                cur_pos = cur_res.position
                if getattr(cur_res, 'camera', None) is not None:
                    settled_cone = cur_res.camera
                if time.time() - t_settle >= min_settle and cur_pos is not None and prev_pos is not None \
                        and distance(prev_pos, cur_pos) < 0.35:
                    break
                if cur_pos is not None:
                    prev_pos = cur_pos
            if settled_cone is not None:
                ground_cam = (settled_cone + GotoController.CONE_OFFSET) % 360.
                if self.map_camera is None or abs(angle_diff(ground_cam, self.map_camera)) > 25.:
                    self.map_camera = ground_cam
            self.nav_riding = self.is_mounted()
        else:
            self.joystick.release()
            self.joystick.fly_vertical_release()
            if self.is_flying() and not dismount:
                self.joystick.fly_down_hold(True)
                t0 = time.time()
                try:
                    while time.time() - t0 < 2.0:
                        self.device.screenshot()
                        if not self.is_flying():
                            break
                finally:
                    self.joystick.fly_vertical_release()
                self.nav_riding = self.is_mounted()
            if dismount:
                self.device.screenshot()
                if self.is_flying():
                    if not quick:
                        self.joystick.fly_down_hold(True)
                        t0 = time.time()
                        try:
                            while time.time() - t0 < 0.45:
                                self.device.screenshot()
                                if not self.is_flying():
                                    break
                        finally:
                            self.joystick.fly_vertical_release()
                    if self.is_mounted() or self.is_flying():
                        self.mount_set(False)
                elif self.is_mounted():
                    self.mount_set(False)
        if dismount:
            self.nav_fly_land_time = time.time()
            # Clear stale pre-flight elevation so subsequent ground mesh plans match our true landing height
            self.nav_height = None
            self.nav_height_at = None
        self.nav_flying = False
        self._nav_sync_speed_max(MountMotion if self.nav_riding else MotionModel)


    # A minimap fix is logged about every 0.1 s and stalls the web log panel.
    # Keep one line per NAV_FIX_LOG_INTERVAL seconds; warnings stay immediate.
    NAV_FIX_LOG_INTERVAL = 3.0

    def _log_nav_fix(self, message):
        now = time.monotonic()
        last = getattr(self, '_nav_fix_log_at', 0.0)
        if now - last < self.NAV_FIX_LOG_INTERVAL:
            return
        self._nav_fix_log_at = now
        logger.info(message)


    def _fly_hold_low(self, position, target, est_y, end_y, climbing, descending, joystick, stam):
        """
        Keep the stroll cruise inside the band where a 100 m sphere still covers the ground.

        The ground followed is only the next FLY_LOW_LOOKAHEAD metres. The far waypoint's elevation
        is ignored until it is inside that window, then the height is capped at FLY_LOW_MAX_AGL
        above the ground under the character.

        Returns:
            tuple[bool, bool]: (climbing, descending)
        """
        now = time.time()
        cached = getattr(self, '_fly_low_cache', None)
        if cached is None or now - cached[0] > 0.4 or distance(position, cached[1]) > 8.:
            local, peak = self.nav_flight_ahead(self.minimap.plane, position, target)
            self._fly_low_cache = (now, position, local, peak)
        else:
            local, peak = cached[2], cached[3]
        if peak is None and local is None:
            return climbing, descending
        desired = fly_low_desired(local, peak, end_y, distance(position, target))
        if desired is None or est_y is None:
            return climbing, descending
        can_climb = (
            stam is None
            or (climbing and stam >= self.FLY_STAMINA_CLIMB_MIN)
            or (not climbing and stam >= self.FLY_STAMINA_RESUME)
        )
        command = fly_low_vertical(est_y, desired)
        if command == 'up' and not can_climb:
            command = 'level'
        if command == 'up':
            if descending:
                joystick.fly_vertical_release()
                descending = False
            if not climbing:
                joystick.fly_up_hold(True)
                climbing = True
        elif command == 'down':
            if climbing:
                joystick.fly_vertical_release()
                climbing = False
            if not descending:
                joystick.fly_down_hold(True)
                descending = True
        elif climbing or descending:
            joystick.fly_vertical_release()
            climbing = False
            descending = False
        return climbing, descending

    def _can_resume_cruise(self, here, waypoint):
        """Scan in the air even if walking would be faster. Never interrupt a planned jump/pad."""
        return (
            self.nav_fly_low_cruise and self.nav_keep_mounted and not self._nav_dismounting
            and here is not None and waypoint.speed == 'run'
            and getattr(waypoint.position, 'kind', None) not in self.LINK_HOLD
            and distance(here, waypoint.position) >= self.FLY_RESUME_MIN
            and self._should_fly_shortcut(here, waypoint.position, None, height=waypoint.height)
        )

    def _goto_fly(self, waypoint: Waypoint, climb_s=None, end=True):
        result = self._goto_fly_once(waypoint, climb_s=climb_s, end=end)
        if result != ['touchdown']:
            return result
        # The previous flight has released the controls. Retry once from the new fix, not the
        # old ground route. Do not reuse a climb pulse calculated for a different altitude.
        here = self.minimap.position
        if not self._can_resume_cruise(here, waypoint):
            return ['stuck']
        logger.info(f'GotoFly: resume low cruise after touchdown at {here}')
        result = self._goto_fly_once(waypoint, end=end)
        if result == ['no_fly']:
            # The first flight moved us: replan here instead of replaying its old approach.
            return ['stuck']
        if result == ['touchdown']:
            landed = self.minimap.position
            if landed is not None and distance(here, landed) < self.FLY_REFUSED_DISTANCE:
                self.nav_fly_refused = landed
                logger.info('GotoFly: repeated touchdown without progress, replan on the ground')
            return ['stuck']
        return result

    def _goto_fly_once(self, waypoint: Waypoint, climb_s=None, end=True):
        """
        Closed-loop 3D aerial navigation to `waypoint` using universal HUD flight controls, adaptive
        online speed tracking, concurrent diagonal climb (`CONTACT_ACTION`), stamina-aware climb/recover
        cycling, mid-air dash when ready, predictive zero-delay drop-land with precision foot touch-up,
        and cliff back-off + climb-over recovery.

        Returns:
            list[str]: `'arrive'`, `'no_fly'`, `'touchdown'`, `'stuck'`, `'lost'`, `'timeout'`, `'combat'`, or expected_end
        """
        tuning = self._nav_flight_tuning()
        start_pos = self.minimap.position
        if start_pos is None:
            img = getattr(getattr(self, 'device', None), 'image', None)
            if isinstance(getattr(img, 'ndim', None), int) and self.minimap.plane:
                start_pos = self.minimap.update(img, rotation=False).position
            if start_pos is None:
                start_pos = getattr(self.minimap, '_prior', None)
        init_heading = bearing(start_pos, waypoint.position) if start_pos is not None else None
        start_y, end_y, peak_y = self.nav_flight_profile(
            self.minimap.plane, start_pos, waypoint.position, waypoint.height)
        climb_cap_m = 280.0 if self.nav_fly_has_stamina is not True else 110.0
        raw_climb_m = max(0., peak_y - start_y) if (start_y is not None and peak_y is not None) else 0.
        base_margin = 6.0 if tuning['is_cloud'] else 3.5
        extra_margin = base_margin + (0.08 * raw_climb_m if raw_climb_m > 80.0 else 0.)
        climb_need_m = (
            min(max(0., raw_climb_m + extra_margin), climb_cap_m)
            if (start_y is not None and peak_y is not None) else 0.
        )
        low_cruise = bool(getattr(self, 'nav_fly_low_cruise', False))
        low_est = None
        low_descend_held = 0.
        low_airborne = False
        if low_cruise and start_pos is not None and start_y is not None:
            # The whole-leg peak would hold a high cruise after the ridge. Only the ground just
            # ahead can lift the cruise, and never above the height whose sphere still covers the lanes.
            local, ahead_peak = self.nav_flight_ahead(self.minimap.plane, start_pos, waypoint.position)
            span = distance(start_pos, waypoint.position)
            desired0 = fly_low_desired(
                local if local is not None else start_y, ahead_peak, end_y, span)
            low_airborne = self.is_flying()
            if self.nav_keep_mounted and self.nav_flying and not low_airborne:
                # A waypoint can change mid-swap too. Don't stack a takeoff pulse on an airborne mount.
                while time.time() < self.nav_mount_hud_grace_until and not low_airborne:
                    self.device.screenshot()
                    low_airborne = self.is_flying()
            carried = getattr(self, '_fly_low_est_y', None) if low_airborne else None
            if low_airborne:
                # Do not take off again. With no memory, assume the cap rather than the ground:
                # assuming the ground made the cruise climb on top of an already high mount.
                low_est = float(carried) if carried is not None else start_y + self.FLY_LOW_MAX_AGL
                climb_need_m = 0.
                agl = low_est - start_y
                logger.info(
                    f'GotoFly low cruise: already flying, keep {agl:.0f}m AGL, '
                    f'lookahead {self.FLY_LOW_LOOKAHEAD:.0f}m, no extra takeoff'
                )
            else:
                target_abs = desired0 if desired0 is not None else start_y + self.FLY_LOW_CLEARANCE
                climb_need_m = min(max(0., target_abs - start_y), self.FLY_LOW_MAX_AGL)
                low_est = start_y + climb_need_m
                logger.info(
                    f'GotoFly low cruise: clearance {self.FLY_LOW_CLEARANCE:.0f}m, '
                    f'cap {self.FLY_LOW_MAX_AGL:.0f}m, lookahead {self.FLY_LOW_LOOKAHEAD:.0f}m, '
                    f'initial climb {climb_need_m:.0f}m'
                )
            self._fly_low_est_y = low_est
            self._fly_low_cache = None
        horiz_dist = distance(start_pos, waypoint.position) if start_pos is not None else math.inf
        # Live-calibrated on CloudWeb 日渡塔 (+163..210m): true_flyer FLY_UP vertical speed is 4.00 m/s
        # (1/3 of fast_move_speed=12000), so 4.45 * 0.85 = 3.78 m/s guarantees clearing 335.3m pinnacles.
        est_rate = 7.0 if low_cruise else (
            (4.45 if self.nav_fly_has_stamina is False else 3.0) * tuning['climb_eff']
        )
        # For steep nearby cliffs/summits, tall tree canopies (+18 m+ on non-stamina flyers), or extreme sky-towers
        # (e.g. 日渡塔 +160..215m, 雾叶密林 giant tree crown +31.4m at 95m), hover-climb the full required
        # altitude during takeoff before cruising horizontally so we fly over canopies rather than under them.
        preclimb_all = climb_need_m >= 12.0 and (
            horiz_dist < climb_need_m * 4.5
            or (self.nav_fly_has_stamina is not True and climb_need_m >= 18.0)
            or climb_need_m >= 110.0
        )
        if preclimb_all:
            init_cap = 66.0 if self.nav_fly_has_stamina is False else (
                18.0 if self.nav_fly_has_stamina is not True else 4.5
            )
        else:
            init_cap = 1.8 if self.nav_fly_has_stamina is False else (
                1.4 if self.nav_fly_has_stamina is not True else 2.6
            )
        min_climb = 1.5 if self.nav_fly_has_stamina is False else 0.7
        init_climb = min(max(climb_need_m / est_rate, min_climb), init_cap) if climb_s is None else climb_s
        if low_cruise and climb_s is None:
            # Already airborne: another takeoff pulse stacks on the real height while the new
            # estimate starts near the ground, so the cruise climbs again. From the ground, climb
            # only the capped clearance at the hover rate, not the whole-leg peak.
            init_climb = 0. if low_airborne else climb_need_m / FLY_LOW_HOVER_RATE
        if not self.fly_takeoff(climb_s=init_climb, heading=init_heading):
            return ['no_fly']
        true_flyer = self.nav_fly_has_stamina is False
        climb_rate = (4.45 if true_flyer else 3.0) * tuning['climb_eff']
        if low_cruise:
            # The conservative rate is slower than this mount actually climbs, so the cruise
            # keeps holding FLY_UP after it is already well above 25 m. Count the climb faster.
            est_rate = 7.0
            climb_rate = 7.0
        if (
            not low_cruise
            and true_flyer
            and climb_s is None
            and climb_need_m >= 12.0
            and (horiz_dist < climb_need_m * 4.5 or climb_need_m >= 18.0)
        ):
            full_init = min(max(climb_need_m / climb_rate, 1.5), 66.0)
            if full_init > init_climb + 1.0:
                extra_init = full_init - init_climb
                logger.info(
                    f'GotoFly: true_flyer newly confirmed on takeoff, completing vertical climb '
                    f'+{extra_init:.1f}s ({init_climb:.1f}s -> {full_init:.1f}s)'
                )
                self._fly_climb_pulse(extra_init)
                init_climb = full_init
        descent_rate = 6.5
        climb_budget_s = min(max(climb_need_m / climb_rate, 0.7 if true_flyer else 1.0),
                             72.0 if true_flyer else 20.0)
        # Check once whether the target sits on an elevated ledge/bridge/cliff above lower ground,
        # and whether the 3D NavMesh has an explicit upper-surface polygon at `waypoint.position`.
        target_has_drop = False
        target_has_upper_poly = False
        mesh_g = None
        if end_y is not None and self.minimap.plane:
            walk_g = self.nav_walk()
            mesh_g = getattr(walk_g, 'mesh', None) if walk_g is not None else None
            if mesh_g is not None:
                near_ys = [
                    float(mesh_g.height(tr, waypoint.position))
                    for tr in mesh_g.candidates(waypoint.position, radius=4.0)
                ]
                target_has_drop = any(y < end_y - 3.0 for y in near_ys)
                upper_ys = [
                    float(mesh_g.height(tr, waypoint.position))
                    for tr in mesh_g.candidates(waypoint.position, radius=0.8)
                    if mesh_g.contains(tr, waypoint.position)
                ]
                target_has_upper_poly = any(abs(y - end_y) <= 3.5 for y in upper_ys)

        def _over_upper_platform(pt) -> bool:
            if not target_has_drop or pt is None or end_y is None:
                return True
            dist_pt = distance(pt, waypoint.position)
            if not target_has_upper_poly or mesh_g is None:
                # Un-navmeshed spire/pillar (e.g. 融冬湖 400291 at y=260.1m, 日渡塔 400341 at y=335.3m):
                # only treat directly over the pillar crown as safe drop airspace.
                return dist_pt <= 1.25
            if dist_pt > 2.4:
                return False
            pys = [
                float(mesh_g.height(tr, pt))
                for tr in mesh_g.candidates(pt, radius=0.6)
                if mesh_g.contains(tr, pt)
            ]
            return any(abs(y - end_y) <= 3.5 for y in pys)

        def _safe_upper_plateau_drop(pt) -> bool:
            """
            True when `pt` (`<= 6.4m` from `waypoint.position`, where the ~4.8m flight turn radius orbits)
            and a 1.3m safety ring around `pt` sit solidly on the same upper NavMesh plateau (e.g. a floating
            sky island at y=276.5m) with a valid upper-layer walk path to `waypoint.position`.
            """
            if not target_has_drop or not target_has_upper_poly or pt is None or end_y is None or mesh_g is None:
                return False
            if distance(pt, waypoint.position) > 6.4:
                return False
            for ox, oz in ((0.0, 0.0), (1.3, 0.0), (-1.3, 0.0), (0.0, 1.3), (0.0, -1.3)):
                probe = (float(pt[0]) + ox, float(pt[1]) + oz)
                pys = [
                    float(mesh_g.height(tr, probe))
                    for tr in mesh_g.candidates(probe, radius=0.5)
                    if mesh_g.contains(tr, probe)
                ]
                if not any(abs(y - end_y) <= 4.0 for y in pys):
                    return False
            if walk_g is not None and hasattr(walk_g, 'plan'):
                if not walk_g.plan(pt, waypoint.position, radius=0.9, heights=(end_y, end_y)).ok:
                    return False
            return True

        logger.hr('Goto Fly', level=2)
        # Tight arrival tolerance on narrow pillars/arches (`target_has_drop`) so we never dismount
        # 2.7..4.3m off-center over empty canyon air!
        cliff_tol = 1.15 if (target_has_drop and not target_has_upper_poly) else 1.4
        fly_threshold = max(waypoint.get_threshold(end), cliff_tol if target_has_drop else 3.0)
        fly_wp = replace(waypoint, threshold=fly_threshold, speed='run')
        logger.info(f'GotoFly {fly_wp}, end={end}, true_flyer={true_flyer}, '
                    f'climb_need={climb_need_m:.1f}m, budget={climb_budget_s:.1f}s')
        # Pass end=False to GotoController so auto-gliding mounts never enter `settling` (release+wait)
        # before the drop zone; predictive drop-land below handles exact vertical arrival directly.
        controller = GotoController(fly_wp, end=False, camera=self.map_camera, motion=FlyMotion)
        joystick = self.joystick
        combat = dict(hp=0., hurt=0, quiet=0.)
        climbs = 0
        max_climbs = 4 if (climb_need_m >= 12.0 or true_flyer) else 2
        climbed_s = init_climb
        descended_s = 0.
        climbing = False
        descending = False
        resting = False
        dashed = 0.
        landed_frames = 0
        no_stam_streak = 0
        best_fly_remain = math.inf
        orbit_sweep = 0.
        orbit_escapes = 0
        last_target_bearing = None
        last_stall_pos = None
        last_stall_remain = None
        prev_fly_remain = None
        fly_pos_hist = []
        steer_since = time.time()
        prev_t = time.time()

        def _mark_fly_landed_height(pos):
            if end_y is not None:
                self.nav_height_set(end_y, pos if pos is not None else waypoint.position)
        self.device.stuck_record_clear()
        self.device.click_record_clear()
        try:
            while 1:
                now = self.map_screenshot()
                dt = max(0., min(now - prev_t, 1.5))
                prev_t = now
                for expected in waypoint.expected_end:
                    if callable(expected) and expected():
                        logger.info(f'Fly result: {expected.__name__}')
                        self.fly_land(dismount=True)
                        return [expected.__name__]

                if not self.is_in_main():
                    joystick.release()
                    joystick.fly_vertical_release()
                    climbing = False
                    descending = False
                    self.ui_additional()
                    continue
                interrupt = self.nav_interrupted()
                if interrupt:
                    self.fly_land(dismount=True)
                    return [interrupt]
                if self._walk_combat(combat, now):
                    self.fly_land(dismount=True)
                    return ['combat']

                flying_now = self.is_flying()
                if not flying_now and low_cruise and self.nav_keep_mounted and now < self.nav_mount_hud_grace_until:
                    # Keep steering and checking the minimap during a swap. Only debounce the HUD.
                    landed_frames = 0
                elif not flying_now:
                    landed_frames += 1
                    if landed_frames >= 2:
                        logger.info('GotoFly: touched down out of flight')
                        self.nav_flying = False
                        self.nav_riding = self.is_mounted()
                        self._nav_sync_speed_max(MountMotion if self.nav_riding else MotionModel)
                        if low_cruise and self.nav_keep_mounted:
                            self._fly_low_est_y = None
                            fix = self.minimap.update(self.device.image, now=now, rotation=False).position
                            if fix is not None and not resting:
                                if (waypoint.height is None
                                        and distance(fix, waypoint.position) <= waypoint.get_threshold(end)):
                                    return ['arrive']
                                return ['touchdown']
                        return ['stuck']
                else:
                    landed_frames = 0
                    self._nav_observe_mount_satiety()

                stam = self.flight_stamina() if (flying_now and not true_flyer) else None
                if flying_now and not true_flyer:
                    if stam is None:
                        no_stam_streak += 1
                        if no_stam_streak >= 3:
                            logger.info('GotoFly: 3 airborne frames with no stamina bar -> stamina-free true flyer')
                            self.nav_fly_has_stamina = False
                            true_flyer = True
                    else:
                        no_stam_streak = 0
                if low_cruise and low_est is not None:
                    # Book the moving climb faster than a hover, and do not book the descent lag.
                    # The old 7 m/s hold stayed on after the mount had already left the band.
                    low_est, low_descend_held = fly_low_book(
                        low_est, start_y, dt, climbing, descending or resting, low_descend_held,
                        descent_rate=descent_rate, dt_cap=tuning['climb_dt_cap'],
                    )
                    self._fly_low_est_y = low_est
                    if climbing or descending or resting:
                        if hasattr(joystick, 'action_keepalive'):
                            joystick.action_keepalive()
                elif climbing:
                    # Cap per-frame credited climb dt so a CloudWeb stream stall never fakes +9m of altitude
                    climbed_s += min(dt, tuning['climb_dt_cap'])
                    if hasattr(joystick, 'action_keepalive'):
                        joystick.action_keepalive()
                elif descending or resting:
                    descended_s += dt
                    if hasattr(joystick, 'action_keepalive'):
                        joystick.action_keepalive()
                if stam is not None:
                    if stam < self.FLY_STAMINA_LAND_MIN and not resting:
                        logger.info(f'GotoFly: stamina low ({stam:.2f}), descending to recover')
                        resting = True
                        climbing = False
                        descending = False
                        joystick.fly_down_hold(True)
                    elif resting and stam >= self.FLY_STAMINA_RESUME:
                        logger.info(f'GotoFly: stamina recovered ({stam:.2f}), resuming cruise')
                        resting = False
                        joystick.fly_vertical_release()

                result = self.minimap.update(self.device.image, now=now, rotation=False)
                position, local = result.position, result.local
                if position is not None:
                    self.device.stuck_record_clear()
                    self.nav_fly_track_add(position)
                    fly_pos_hist = [h for h in fly_pos_hist if now - h[0] <= 2.2]
                    fly_pos_hist.append((now, position))
                else:
                    self.nav_no_fix()
                controller.camera_hint(result.camera)
                command = controller.step(position, now, age=time.time() - now, local=local)
                agl_note = ''
                if low_cruise and low_est is not None and start_y is not None:
                    agl_note = f' agl={low_est - start_y:.0f}'
                self._log_nav_fix(
                    f'[Fly] {result} -> {command.action} {command.bearing:.0f} stam={stam}'
                    f'{" CLIMB" if climbing else (" DESCEND" if descending else "")}{agl_note}'
                )

                # Predictive zero-delay drop-land: auto-gliding mounts do not brake to 0 m/s in mid-air,
                # so lead the vertical dismount by ~0.35 * v_eff when closing directly onto the target,
                # and break out immediately if the mount's minimum turning radius (~5.3 m) causes an orbit
                # around the target — landing nearby and finishing the final metres cleanly on foot.
                v_eff = max(controller.speed_est or self._nav_effective_fly_speed(), 3.5)
                remain = distance(position, fly_wp.position) if position is not None else math.inf
                closing = True
                orbit_break = False
                cur_tb = None
                if position is not None:
                    cur_tb = bearing(position, fly_wp.position)
                    if remain < best_fly_remain:
                        best_fly_remain = remain
                    if remain <= 10.0 and last_target_bearing is not None:
                        orbit_sweep += abs(angle_diff(cur_tb, last_target_bearing))
                    else:
                        orbit_sweep = 0.
                    last_target_bearing = cur_tb
                    if controller.steer_bearing is not None:
                        closing = abs(angle_diff(controller.steer_bearing, cur_tb)) <= 35.
                    if (best_fly_remain <= 7.5 and best_fly_remain + 1.0 <= remain <= 12.0) or (
                            remain <= 10.0 and orbit_sweep >= 150.0):
                        if target_has_drop and not _safe_upper_plateau_drop(position) and (
                            not _over_upper_platform(position) or remain > 2.0
                        ):
                            # Narrow pinnacle/bridge with sheer drop underneath: break out of the ~4.8m turning-radius
                            # limit cycle by flying straight away for 0.9s once per full orbit so the next pass
                            # lines up dead-center across the crown instead of circling until timeout.
                            was_full_orbit = orbit_sweep >= 165.0
                            best_fly_remain = remain
                            orbit_sweep = 0.
                            if was_full_orbit and orbit_escapes < 2:
                                orbit_escapes += 1
                                esc_deg = ((cur_tb + 180.0) % 360.0) if cur_tb is not None else 0.0
                                slow_perch = not target_has_upper_poly or fly_threshold <= 1.35
                                esc_s = 1.25 if slow_perch else 0.9
                                logger.info(
                                    f'GotoFly {fly_wp}: breaking narrow-cliff orbit #{orbit_escapes} at {remain:.1f}m '
                                    f'(extending {esc_s:.2f}s along {esc_deg:.0f}° for straight re-approach)'
                                )
                                joystick.hold(esc_deg, esc_s, run=not slow_perch)
                                now_esc = time.time()
                                if controller.start_time is not None:
                                    controller.start_time += esc_s
                                controller.last_position = None
                                controller.last_time = now_esc
                                controller.best_time = now_esc
                                prev_fly_remain = None
                                steer_since = now_esc
                                prev_t = now_esc
                                continue
                        else:
                            orbit_break = True
                            logger.info(f'GotoFly {fly_wp}: near-miss/orbit at {remain:.1f}m '
                                        f'(best={best_fly_remain:.1f}m, sweep={orbit_sweep:.0f}deg), dropping to foot')
                if v_eff >= 6.0 and closing and not target_has_drop:
                    drop_radius = max(fly_threshold, min(tuning['drop_cap_m'], tuning['drop_lead_s'] * v_eff))
                elif target_has_drop:
                    if not target_has_upper_poly:
                        # Un-meshed rock boulder / pillar perch (e.g. wumi 300062 / 300053): fly right over the
                        # center (`<= 1.35m`) and hover-brake before dismounting instead of ballistic early-drop.
                        drop_radius = max(fly_threshold, 1.35)
                    else:
                        # Lead dismount `spire_lead_s * v_eff` BEFORE target when closing directly onto a meshed
                        # cliff/terrace so ~0.6s dismount forward carry lands on top instead of overshooting the lip.
                        actual_vel_b = None
                        if len(fly_pos_hist) >= 2 and distance(fly_pos_hist[-2][1], fly_pos_hist[-1][1]) >= 0.45:
                            actual_vel_b = bearing(fly_pos_hist[-2][1], fly_pos_hist[-1][1])
                        vel_aligned = False
                        if cur_tb is not None:
                            vel_aligned = (
                                abs(angle_diff(actual_vel_b, cur_tb)) <= 36.
                                if actual_vel_b is not None
                                else abs(angle_diff(controller.steer_bearing or 0., cur_tb)) <= 36.
                            )
                        if (
                            closing
                            and cur_tb is not None
                            and v_eff >= 3.0
                            and vel_aligned
                        ):
                            drop_radius = min(
                                tuning['spire_cap_m'],
                                max(fly_threshold, tuning['spire_lead_s'] * v_eff),
                            )
                        else:
                            drop_radius = min(fly_threshold, 1.35)
                else:
                    drop_radius = fly_threshold
                can_drop_here = (
                    _over_upper_platform(position)
                    or remain <= 1.1
                    or (target_has_drop and closing and remain <= drop_radius)
                    or (orbit_break and (not target_has_drop or _safe_upper_plateau_drop(position)))
                )
                if position is not None and can_drop_here and (
                    remain <= fly_threshold or remain <= drop_radius or orbit_break
                ):
                    if low_cruise and self.nav_keep_mounted:
                        # Stroll scans only while flying. Landing here, then taking off again, is what
                        # stacked another full climb onto the next waypoint.
                        if climbing or descending:
                            joystick.fly_vertical_release()
                            climbing = False
                            descending = False
                        self._fly_low_est_y = low_est
                        _mark_fly_landed_height(position)
                        self._nav_record_speed(FlyMotion, controller)
                        if controller.camera is not None:
                            self.map_camera = controller.camera
                        agl = (low_est - start_y) if (low_est is not None and start_y is not None) else None
                        logger.info(
                            'GotoFly low cruise: arrive still flying'
                            + (f', est {agl:.0f}m above takeoff ground' if agl is not None else '')
                        )
                        self._nav_count('fly_arrive')
                        return ['arrive']
                    # Before drop-landing on a higher rooftop/cliff/balcony, verify our accumulated climb
                    # has cleared `end_y + cliff_margin_m`; otherwise hover-climb straight up first so we
                    # land ON TOP instead of dropping right back underneath the roof.
                    cur_est_y = (
                        start_y + climbed_s * climb_rate - descended_s * descent_rate
                        if start_y is not None else None
                    )
                    if (
                        end_y is not None
                        and start_y is not None
                        and cur_est_y is not None
                        and end_y > start_y + 4.0
                        and cur_est_y < end_y + 1.5
                        and (climbed_s < climb_budget_s or target_has_drop)
                    ):
                        needed_s = max(1.0, (end_y + 2.2 - cur_est_y) / climb_rate)
                        budget_rem = max(0.0, climb_budget_s - climbed_s)
                        extra_s = min(max(budget_rem, 6.0 if target_has_drop else 0.0), needed_s)
                        if extra_s >= 0.4:
                            if climbing or descending:
                                joystick.fly_vertical_release()
                                climbing = False
                                descending = False
                            joystick.release()
                            logger.info(
                                f'GotoFly {fly_wp}: horizontally over target ({remain:.1f}m) but below '
                                f'end_y={end_y:.1f} (est={cur_est_y:.1f}), hover-climbing {extra_s:.1f}s first'
                            )
                            self._fly_climb_pulse(extra_s)
                            climbed_s += extra_s
                            climb_budget_s = max(climb_budget_s, climbed_s)
                            now_after = time.time()
                            if controller.start_time is not None:
                                controller.start_time += extra_s
                            controller.last_position = None
                            controller.last_time = now_after
                            controller.best_time = now_after
                            prev_fly_remain = None
                            steer_since = now_after
                            prev_t = now_after
                            continue
                    if climbing or descending:
                        joystick.fly_vertical_release()
                        climbing = False
                        descending = False
                    self._nav_record_speed(FlyMotion, controller)
                    if controller.camera is not None:
                        self.map_camera = controller.camera
                    if start_y is not None and end_y is not None:
                        est_drop_m = max(0., start_y + climbed_s * climb_rate - descended_s * descent_rate - end_y)
                    else:
                        est_drop_m = max(0., climbed_s * climb_rate - descended_s * descent_rate)
                    if target_has_drop:
                        # Avoid 3s FLY_DOWN drift off narrow pillars; dismount immediately via 80ms MOUNT_BUTTON
                        est_drop_m = min(est_drop_m, 3.5)
                        if end and (not target_has_upper_poly or fly_threshold <= 1.35):
                            # Hover-brake ~0.3s to zero horizontal momentum before dropping onto a boulder/spire/arch
                            joystick.release()
                            t_brake = time.time()
                            for _ in range(2):
                                if time.time() - t_brake >= 0.30:
                                    break
                                self.map_screenshot()
                    self.fly_land(dismount=self._nav_dismount_for(end), quick=True, drop_height=est_drop_m)
                    landed = self.minimap.position
                    req_tol = waypoint.get_threshold(end)
                    fallback_tol = max(req_tol, waypoint.blocked_threshold, 2.5)
                    if end and landed is not None:
                        landed_dist = distance(landed, waypoint.position)
                        logger.info(f'GotoFly {fly_wp}: drop-landed at {landed} ({landed_dist:.1f}m from target)')
                        if mesh_g is not None and end_y is not None:
                            landed_in_ys = [
                                float(mesh_g.height(tr, landed))
                                for tr in mesh_g.candidates(landed, radius=0.8)
                                if mesh_g.contains(tr, landed)
                            ]
                            roof_ys = [
                                y for y in landed_in_ys
                                if cur_est_y is not None and end_y + 5.0 < y <= cur_est_y + 4.0
                            ]
                            roof_h = None
                            if (
                                landed_in_ys
                                and not any(abs(y - end_y) <= 4.0 for y in landed_in_ys)
                                and min(landed_in_ys) > end_y + 4.5
                            ):
                                roof_h = min(landed_in_ys)
                            elif roof_ys:
                                roof_h = max(roof_ys)
                            if roof_h is not None:
                                logger.warning(
                                    f'GotoFly {fly_wp}: drop-landed onto overhead roof at {landed} '
                                    f'(y={roof_h:.1f}m vs end_y={end_y:.1f}m), reporting stuck for ground approach'
                                )
                                self.nav_height_set(roof_h, landed)
                                return ['stuck']
                        if landed_dist <= req_tol or (
                            target_has_drop and not target_has_upper_poly and landed_dist <= 1.1
                        ):
                            _mark_fly_landed_height(landed)
                            self._nav_count('fly_arrive')
                            return ['arrive']
                        if (
                            target_has_drop
                            and not target_has_upper_poly
                            and req_tol <= 1.3
                            and landed_dist > 2.4
                        ):
                            logger.warning(
                                f'GotoFly {fly_wp}: missed un-meshed perch by {landed_dist:.1f}m (>2.4m), '
                                f'reporting stuck instead of ground wall-walk'
                            )
                            return ['stuck']
                        if landed_dist <= tuning['touchup_radius_m']:
                            if target_has_drop and target_has_upper_poly and mesh_g is not None and end_y is not None:
                                landed_ys = [
                                    float(mesh_g.height(tr, landed))
                                    for tr in mesh_g.candidates(landed, radius=1.2)
                                    if mesh_g.contains(tr, landed)
                                ]
                                if landed_ys and not any(abs(y - end_y) <= 4.0 for y in landed_ys):
                                    logger.warning(
                                        f'GotoFly {fly_wp}: drop-landed off upper platform at {landed} '
                                        f'(ys={[round(y, 1) for y in landed_ys]} vs end_y={end_y:.1f}), reporting stuck'
                                    )
                                    return ['stuck']
                            wp_timeout = float(waypoint.timeout) if waypoint.timeout is not None else 6.0
                            if target_has_drop:
                                walk_timeout = max(
                                    min(wp_timeout, 6.0),
                                    min(16.0, float(landed_dist) / 0.85 + 3.5),
                                )
                                touch_wp = replace(waypoint, speed='walk', timeout=walk_timeout)
                            else:
                                touch_wp = waypoint
                            touch_t0 = time.time()
                            touch_res = self._goto(touch_wp, end=end, motion=MotionModel)
                            touch_dt = time.time() - touch_t0
                            max_spire_touch_dt = 4.6 if tuning['is_cloud'] else 3.2
                            if (
                                target_has_drop
                                and not target_has_upper_poly
                                and landed_dist <= 2.5
                                and touch_dt > max_spire_touch_dt
                            ):
                                logger.warning(
                                    f'GotoFly {fly_wp}: touchup took {touch_dt:.1f}s over {landed_dist:.1f}m '
                                    f'on spire (likely fell off), reporting stuck'
                                )
                                return ['stuck']
                            if touch_res == ['arrive']:
                                _mark_fly_landed_height(self.minimap.position or landed)
                                self._nav_count('fly_arrive')
                                return ['arrive']
                            after = self.minimap.position
                            if (
                                not target_has_drop
                                and after is not None
                                and distance(after, waypoint.position) <= fallback_tol
                            ):
                                _mark_fly_landed_height(after)
                                self._nav_count('fly_arrive')
                                return ['arrive']
                            return touch_res if touch_res != ['stuck'] else ['stuck']
                        return ['stuck']
                    _mark_fly_landed_height(landed or position)
                    self._nav_count('fly_arrive')
                    logger.info(f'GotoFly {fly_wp}: arrive (drop-land), at {position}')
                    return ['arrive']

                if command.action == 'steer':
                    joystick.camera = command.camera
                    slow_drop_radius = 13.0 if (not target_has_upper_poly and fly_threshold <= 1.35) else 7.0
                    steer_run = not (
                        target_has_drop
                        and (not target_has_upper_poly or fly_threshold <= 1.35)
                        and remain <= slow_drop_radius
                    )
                    joystick.steer(command.bearing, run=steer_run)
                    if low_cruise and not resting and position is not None and low_est is not None:
                        climbing, descending = self._fly_hold_low(
                            position, fly_wp.position, low_est, end_y,
                            climbing, descending, joystick, stam,
                        )
                    # Concurrent diagonal climb while flying forward (uses independent CONTACT_ACTION finger)
                    elif not resting and climbed_s < climb_budget_s:
                        can_climb = (stam is None
                                     or (climbing and stam >= self.FLY_STAMINA_CLIMB_MIN)
                                     or (not climbing and stam >= self.FLY_STAMINA_RESUME))
                        if can_climb and not climbing:
                            if descending:
                                joystick.fly_vertical_release()
                                descending = False
                            joystick.fly_up_hold(True)
                            climbing = True
                        elif not can_climb and climbing:
                            joystick.fly_vertical_release()
                            climbing = False
                    elif climbing and (resting or climbed_s >= climb_budget_s):
                        joystick.fly_vertical_release()
                        climbing = False
                    # Concurrent diagonal descent on final approach when high above target ground
                    # (zero extra travel time, prevents high-altitude drop fall damage and canopy landings).
                    # Skip early descent after an obstacle climb (`climbs > 0`) or when climbing onto an
                    # elevated cliff/spire (`target_has_drop and end_y > start_y + 4.0`) so we never throw away
                    # cliff clearance or fight the arrival elevation guard.
                    descent_floor = max(5.0, tuning['cliff_margin_m'] + 2.0)
                    if (not low_cruise and climbs == 0 and not climbing and not resting and position is not None
                            and start_y is not None and end_y is not None
                            and not (target_has_drop and end_y > start_y + 4.0)):
                        est_y = start_y + climbed_s * climb_rate - descended_s * descent_rate
                        excess_m = est_y - end_y
                        glide_dist = max(20.0, min(60.0, (excess_m / descent_rate) * v_eff + 10.0))
                        if excess_m > descent_floor + 2.5 and remain <= glide_dist:
                            _, _, ahead_peak = self.nav_flight_profile(
                                self.minimap.plane, position, fly_wp.position, fly_wp.height)
                            if ahead_peak is None or est_y - ahead_peak >= 5.0:
                                if not descending:
                                    joystick.fly_down_hold(True)
                                    descending = True
                            elif descending:
                                joystick.fly_vertical_release()
                                descending = False
                        elif descending and excess_m <= descent_floor:
                            joystick.fly_vertical_release()
                            descending = False

                    if (
                        position is not None
                        and controller.speed_est is not None
                        and not resting
                        and closing
                        and now - steer_since >= 0.9
                        and prev_fly_remain is not None
                        and remain <= prev_fly_remain - 0.15
                        and now - dashed >= 1.2
                    ):
                        dash_min = max(16.0, self.FLY_DASH_REMAIN) if target_has_drop else self.FLY_DASH_REMAIN
                        if remain > max(dash_min, 2.2 * v_eff) and self.mount_can_dash():
                            joystick.dash()
                            dashed = now
                            self._nav_count('fly_dash')
                    if position is not None:
                        prev_fly_remain = remain
                elif command.action == 'release':
                    if climbing or descending:
                        joystick.fly_vertical_release()
                        climbing = False
                        descending = False
                    joystick.release()
                elif command.action == 'stuck':
                    if climbing or descending:
                        joystick.fly_vertical_release()
                        climbing = False
                        descending = False
                    moved_recent = sum(
                        distance(fly_pos_hist[k - 1][1], fly_pos_hist[k][1])
                        for k in range(1, len(fly_pos_hist))
                    )
                    if position is not None and moved_recent >= 4.5:
                        # Actively flying around a wide turning circle (not pinned against a cliff/wall):
                        # keep steering cleanly toward the target instead of banking 105/180 deg away.
                        controller.best_time = now
                        target_b = bearing(position, fly_wp.position)
                        if controller.camera is not None:
                            joystick.camera = controller.camera
                        joystick.steer(target_b, run=True)
                        continue
                    remain_now = distance(position, fly_wp.position) if position is not None else math.inf
                    # Never drop early to foot when the target sits on an upper layer / bridge / floating
                    # elevation above lower ground (e.g. scenic point on a bridge over a canal).
                    has_lower_drop = False
                    if end_y is not None and self.minimap.plane:
                        walk_g = self.nav_walk()
                        mesh_g = getattr(walk_g, 'mesh', None) if walk_g is not None else None
                        if mesh_g is not None:
                            near_ys = [
                                float(mesh_g.height(tr, fly_wp.position))
                                for tr in mesh_g.candidates(fly_wp.position, radius=2.0)
                            ]
                            if any(y < end_y - 3.0 for y in near_ys):
                                has_lower_drop = True
                    # Only drop early onto foot if we already tried climbing OR target is flat & very close
                    if not has_lower_drop and (
                        (climbs >= 1 and remain_now <= 12.0) or (climb_need_m <= 3.0 and remain_now <= 8.0)
                    ):
                        logger.info(f'GotoFly {fly_wp}: stalled at {remain_now:.1f}m, landing to finish on foot')
                        self._nav_record_speed(FlyMotion, controller)
                        if controller.camera is not None:
                            self.map_camera = controller.camera
                        self.fly_land(dismount=True)
                        return ['stuck']
                    no_forward_gain = (
                        climb_need_m <= 6.0
                        and last_stall_remain is not None
                        and remain_now >= last_stall_remain - 4.0
                    )
                    if climbs >= 2 and position is not None and (
                        (last_stall_pos is not None and distance(last_stall_pos, position) < 3.0)
                        or no_forward_gain
                    ):
                        logger.info(f'GotoFly {fly_wp}: pinned under overhang/cliff after {climbs} climbs '
                                    f'(remain={remain_now:.1f}m), dropping to foot and stepping clear')
                        self._nav_record_speed(FlyMotion, controller)
                        if controller.camera is not None:
                            self.map_camera = controller.camera
                        self.fly_land(dismount=True)
                        # Physically step clear of canopy/overhang so any retry takes off in open sky
                        clear_b = (bearing(position, fly_wp.position) + 150.) % 360.
                        joystick.camera = controller.camera or self.map_camera or 0.
                        joystick.hold(clear_b, 1.6, run=True)
                        return ['stuck']
                    if climbs < max_climbs:
                        climbs += 1
                        last_stall_pos = position
                        last_stall_remain = remain_now
                        if position is not None:
                            target_b = bearing(position, fly_wp.position)
                        else:
                            target_b = self.map_camera or 0.
                        # Bank laterally (+105 deg) first, then reverse 180 deg straight away from overhangs/cliff
                        # faces before climbing vertically so nose-first cliff traps cleanly clear the lip.
                        back_offset = (105., 180., -105., 180.)[(climbs - 1) % 4]
                        hold_s = 1.8 if true_flyer else 1.2
                        logger.info(f'GotoFly: cliff/obstacle stall at {remain_now:.1f}m, '
                                    f'bank {back_offset:+.0f} ({hold_s:.1f}s) & climb ({climbs}/{max_climbs})')
                        joystick.release()
                        joystick.camera = controller.camera or self.map_camera or 0.
                        joystick.hold((target_b + back_offset) % 360., hold_s, run=True)
                        # Wait briefly in hover if glider stamina is low so we get a full climb burst
                        if stam is not None:
                            t_wait = time.time()
                            while time.time() - t_wait < 3.5:
                                self.device.screenshot()
                                if not self.is_flying():
                                    break
                                cur_s = self.flight_stamina()
                                if cur_s is None or cur_s >= self.FLY_STAMINA_RESUME:
                                    break
                        if climb_need_m >= 25.0 and true_flyer:
                            pulse = min(8.5, max(4.2, climb_need_m / 8.5))
                        elif climb_need_m >= 12.0 and true_flyer:
                            pulse = 3.8
                        else:
                            pulse = 2.8 if (climb_need_m >= 12.0 or true_flyer) else 1.8
                        if low_cruise:
                            # A long recovery climb is what leaves the sphere. Clear the lip, then the
                            # band brings the cruise back down. ok-kibo uses a 1.5 s bump here.
                            pulse = min(pulse, 1.5)
                        self._fly_climb_pulse(pulse)
                        climbed_s += pulse
                        climb_budget_s = max(climb_budget_s, climbed_s + 3.5)
                        if low_cruise and low_est is not None:
                            low_est += pulse * FLY_LOW_HOVER_RATE * FLY_LOW_FORWARD_GAIN
                            self._fly_low_est_y = low_est
                        now_after = time.time()
                        if controller.start_time is not None:
                            controller.start_time += hold_s + pulse
                        controller.last_position = None
                        controller.last_time = now_after
                        controller.best_time = now_after
                        best_fly_remain = math.inf
                        orbit_sweep = 0.
                        last_target_bearing = None
                        prev_fly_remain = None
                        steer_since = now_after
                        controller.down = False
                        prev_t = now_after
                        self._nav_count('fly_climb_recover')
                        continue
                    logger.warning(f'GotoFly {fly_wp}: stuck after {climbs} climbs')
                    self._nav_record_speed(FlyMotion, controller)
                    if controller.camera is not None:
                        self.map_camera = controller.camera
                    self.fly_land(dismount=True)
                    return ['stuck']

                if command.is_end:
                    if climbing or descending:
                        joystick.fly_vertical_release()
                        climbing = False
                        descending = False
                    self._nav_record_speed(FlyMotion, controller)
                    if controller.camera is not None:
                        self.map_camera = controller.camera
                    if low_cruise and self.nav_keep_mounted and command.action == 'arrive':
                        self._fly_low_est_y = low_est
                        _mark_fly_landed_height(position)
                        self._nav_count('fly_arrive')
                        logger.info('GotoFly low cruise: route end, stay flying')
                        return ['arrive']
                    if command.action == 'arrive':
                        _mark_fly_landed_height(position)
                        self._nav_count('fly_arrive')
                    self.fly_land(dismount=self._nav_dismount_for(end) or command.action != 'arrive')
                    return [command.action]
        finally:
            joystick.fly_vertical_release()
            joystick.release()

    def _path_length(self, waypoints):
        here = self.minimap.position
        total = 0.
        for waypoint in waypoints:
            if here is not None:
                total += distance(here, waypoint.position)
            here = waypoint.position
        return total

    """
    Walk
    """

    def is_locked_on(self, image=None):
        """True when the on-foot combat lock-on button shows active golden target lock."""
        image = self.device.image if image is None else image
        if image is None:
            return False
        x1, y1, x2, y2 = FIGHT_LOCKON.area
        patch = image[y1:y2, x1:x2]
        if patch.size == 0:
            return False
        p16 = patch.astype(np.int16)
        hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
        gold = ((hsv[..., 0] >= 15) & (hsv[..., 0] <= 32) & (hsv[..., 1] >= 75) & (hsv[..., 2] >= 120)
                & (p16[..., 0] >= p16[..., 1] - 4) & (p16[..., 0] - p16[..., 2] >= 28))
        return float(gold.mean()) >= self.LOCKON_GOLD_SHARE

    def _nav_unlock(self):
        tap = getattr(self.joystick, 'tap', None)
        if tap is not None:
            x1, y1, x2, y2 = FIGHT_LOCKON.area
            tap(((x1 + x2) // 2, (y1 + y2) // 2))
        else:
            self.device.click(FIGHT_LOCKON)
        self._nav_count('unlock_hijack')

    def _minimap_frozen(self, freeze_hist, now):
        """Verify stationary outer-annulus across [0.45..0.85]s and [1.0..1.8]s lags with live viewport change."""
        cur_vp, cur_s = freeze_hist[-1][1], freeze_hist[-1][2]
        near_lags = [(abs((now - t) - 0.65), vp, s) for t, vp, s in freeze_hist[:-1] if 0.45 <= now - t <= 0.85]
        far_lags = [(abs((now - t) - 1.4), vp, s) for t, vp, s in freeze_hist[:-1] if 1.0 <= now - t <= 1.8]
        if not near_lags or not far_lags:
            return None
        _, vp1, s1 = min(near_lags, key=lambda x: x[0])
        _, vp2, s2 = min(far_lags, key=lambda x: x[0])
        d1 = float(np.abs(cur_vp.astype(np.int16) - vp1.astype(np.int16)).mean())
        d2 = float(np.abs(cur_vp.astype(np.int16) - vp2.astype(np.int16)).mean())
        if d1 < self.MINIMAP_FREEZE_DIFF or d2 < self.MINIMAP_FREEZE_DIFF:
            return None
        c1, c2 = annulus_corr(cur_s, s1), annulus_corr(cur_s, s2)
        if c1 is not None and c2 is not None and c1 >= self.MINIMAP_FREEZE_CORR and c2 >= self.MINIMAP_FREEZE_CORR:
            return c1, c2
        return None

    def _should_skip_via(self, target, next_pt, threshold=None):
        """
        True if already within `target`'s arrival radius or coasted past `target` along `target -> next_pt`
        with an unobstructed chord to `next_pt` (prevents 180-deg yo-yo U-turns).
        """
        here = self.minimap.position
        if here is None or next_pt is None:
            return False
        thresh = Waypoint(target).get_threshold(False) if threshold is None else threshold
        if distance(here, target) <= thresh:
            return True
        seg = distance(target, next_pt)
        if seg <= 1e-6 or distance(here, target) > self.SKIP_VIA_MAX:
            return False
        dx, dz = next_pt[0] - target[0], next_pt[1] - target[1]
        wx, wz = here[0] - target[0], here[1] - target[1]
        proj = (wx * dx + wz * dz) / seg
        lat = abs(wx * dz - wz * dx) / seg
        if proj <= 0 or lat > self.SKIP_VIA_LAT or distance(here, next_pt) >= seg:
            return False
        walk = load_walk(self.minimap.plane) if self.minimap.plane else None
        if walk is not None and walk.contains(*walk.cell_of(*here)) and walk.contains(*walk.cell_of(*next_pt)):
            if walk._crossings(here, next_pt, walk.mesh_obstacles(), {here, tuple(next_pt)}):
                return False
            if walk.line(here, next_pt).is_blocked:
                mid = ((here[0] + next_pt[0]) / 2, (here[1] + next_pt[1]) / 2)
                if walk.mesh is None or walk.mesh.locate(mid, metres=2.) < 0:
                    return False
        return True

    def _goto(self, waypoint: Waypoint, end=True, motion=MotionModel):
        """
        Point to point walk.

        Returns:
            list[str]: 'arrive', or why it stopped: 'stuck', 'lost', 'timeout', or the name of an expected end or
                of an interrupt
        """
        logger.hr('Goto', level=2)
        logger.info(f'Goto {waypoint}, end={end}')
        if self.nav_flying:
            motion = FlyMotion
        elif self.nav_riding:
            motion = MountMotion
        self._nav_sync_speed_max(motion)
        controller = GotoController(waypoint, end=end, camera=self.map_camera, motion=motion)
        joystick = self.joystick
        combat = dict(hp=0., hurt=0, quiet=0.)
        dismounted = 0
        reckon = None
        reckon_relocate = self.RECKON_RELOCATE
        # Where the last fix of the reckoning put her, RELOCATE_STILL
        relocated = None
        dashed = 0.
        unlock_time = 0.
        prev_fix = None
        freeze_hist = []
        self.device.stuck_record_clear()
        self.device.click_record_clear()
        while 1:
            now = self.map_screenshot()

            # End
            for expected in waypoint.expected_end:
                if callable(expected) and expected():
                    logger.info(f'Walk result: {expected.__name__}')
                    joystick.release()
                    return [expected.__name__]

            # The minimap only shows on the world HUD
            if not self.is_in_main():
                joystick.release()
                if self.ui_additional():
                    continue
                continue
            interrupt = self.nav_interrupted()
            if interrupt:
                joystick.release()
                return [interrupt]
            if self._walk_combat(combat, now):
                joystick.release()
                return ['combat']

            if self.nav_riding:
                # The game takes a ground mount away in water: swim on with the speeds on foot.
                # Flying mounts hover cleanly over water, so check both is_mounted() and is_flying().
                if self.nav_fly_low_cruise and self.nav_keep_mounted:
                    # A flying mount can also touch down without dismounting.
                    missing = not (self.is_flying() if self.nav_flying else self.is_mounted())
                    dismounted = dismounted + 1 if missing and now >= self.nav_mount_hud_grace_until else 0
                elif self.nav_flying:
                    if not self.is_flying() and not self.is_mounted():
                        dismounted += 1
                    else:
                        dismounted = 0
                else:
                    dismounted = dismounted + 1 if not self.is_mounted() else 0
                if dismounted >= 2:
                    logger.info('Lost mount or flight without a tap')
                    self.nav_riding = (self.nav_flying and self.nav_fly_low_cruise and self.nav_keep_mounted
                                       and self.is_mounted())
                    self.nav_flying = False
                    if self.nav_fly_low_cruise:
                        self._fly_low_est_y = None
                    controller.motion = MountMotion if self.nav_riding else MotionModel
                    self._nav_sync_speed_max(controller.motion)
            result = self.minimap.update(self.device.image, now=now, rotation=False)
            freeze_fn = getattr(self.minimap, 'freeze_sample', None)
            if callable(freeze_fn) and self.device.image is not None:
                sample = freeze_fn(self.device.image)
                if sample is not None:
                    vp = self.device.image[200:520:16, 400:880:16]
                    freeze_hist = [h for h in freeze_hist if now - h[0] <= 2.2]
                    freeze_hist.append((now, vp, sample))
            position, local = result.position, result.local
            if position is None:
                self.nav_no_fix()
            if position is not None:
                # Walking is progress, the stuck detection of the device is for screens that never change
                self.device.stuck_record_clear()
                self.nav_track_add(position)
                self.nav_height_track(position)
                if dismounted >= 2:
                    dismounted = 0
                    if self._can_resume_cruise(position, waypoint):
                        joystick.release()
                        logger.info(f'Goto {waypoint}: resume low cruise after losing mount')
                        flight = self._goto_fly(waypoint, end=end)
                        if flight != ['no_fly']:
                            return flight
                        continue  # Keep walking on a fresh frame if the mount was refused.
                reckon = None
                reckon_relocate = self.RECKON_RELOCATE
            elif controller.last_position is not None or self.minimap.position is not None:
                # Fog of war, or the minimap unreadable: go on by dead reckoning, from the last fix, or from where the
                # walk was told the character is (a landing: on a map never visited the minimap is all black)
                if reckon is None:
                    start = controller.last_position
                    if start is not None and now - controller.last_time > self.RECKON_STALE:
                        joystick.release()
                        logger.warning(f'Goto {waypoint}: last fix {now - controller.last_time:.0f}s old, relocate')
                        start = self.nav_relocate()
                        if start is None:
                            return ['lost']
                        self._nav_count('relocate_stale')
                        controller.last_position, controller.last_time = start, time.time()
                        now = time.time()
                    if start is not None:
                        reckon = DeadReckoning(start, controller.last_time)
                    else:
                        reckon = DeadReckoning(self.minimap.position, now)
                    logger.info(f'No fix of the minimap, dead reckoning from '
                                f'({reckon.position[0]:.1f}, {reckon.position[1]:.1f})')
                    self._nav_count('reckon')
                position, local = reckon.update(controller, now), True
                if reckon.metres >= self.RECKON_BEACON:
                    # A tracked node on the world HUD tells where she is, where the minimap and the big map can not
                    beacon = self.nav_beacon_fix()
                    if beacon is not None:
                        logger.info(f'Beacon fix ({beacon[0]:.1f}, {beacon[1]:.1f}), reckoned '
                                    f'({position[0]:.1f}, {position[1]:.1f}): {distance(position, beacon):.1f}m off')
                        self._nav_count('beacon')
                        reckon = DeadReckoning(beacon, now)
                        reckon_relocate = self.RECKON_RELOCATE
                        position = beacon
                self.minimap.reckon(position, self.RECKON_RADIUS + self.RECKON_DRIFT * reckon.metres, now)
                self.device.stuck_record_clear()
                if reckon.metres >= self.RECKON_MAX:
                    logger.warning(f'Goto {waypoint}: no fix for {reckon.metres:.0f}m of dead reckoning')
                    return ['lost']
                if reckon.metres >= reckon_relocate:
                    joystick.release()
                    fixed = self.nav_relocate()
                    # The big map took its time standing still, not walking; ask it again only after as many
                    # metres more (bigmap 12-03 12:05: asked every frame on a map all fog, the time of each ask
                    # reckoned as running, 178 m in 50 s)
                    reckon.time = time.time()
                    reckon_relocate = reckon.metres + self.RECKON_RELOCATE
                    if fixed is not None:
                        if self._nav_relocated_still(waypoint, relocated, fixed):
                            return ['stuck']
                        relocated = fixed
                        logger.info(f'Reckoned ({position[0]:.1f}, {position[1]:.1f}), relocated '
                                    f'({fixed[0]:.1f}, {fixed[1]:.1f}): {distance(position, fixed):.1f}m off')
                        self._nav_count('relocate')
                        self.minimap.reckon(fixed, self.RECKON_RADIUS)
                        reckon = DeadReckoning(fixed, time.time())
                        reckon_relocate = self.RECKON_RELOCATE
                        controller.last_position, controller.last_time = fixed, time.time()
                    controller = GotoController(waypoint, end=end, camera=controller.camera, motion=motion)
                    controller.last_position, controller.last_time = reckon.position, time.time()
                    continue
            controller.camera_hint(result.camera)
            cloud_lag = 0.18 if self._nav_is_cloud() else 0.0
            command = controller.step(position, now, age=time.time() - now + cloud_lag, local=local)
            reckoned = f' reckoned ({position[0]:.1f}, {position[1]:.1f})' if reckon is not None else ''
            self._log_nav_fix(
                f'{result}{reckoned} -> {command.action} {command.bearing:.0f} run={command.run} '
                f'camera={command.camera:.0f}'
            )
            if result.position is None and reckon is not None and len(freeze_hist) >= 2 and controller.down \
                    and not controller.settling and now - controller.down_time >= 1.2:
                frozen = self._minimap_frozen(freeze_hist, now)
                if frozen is not None:
                    logger.warning(f'Goto {waypoint}: minimap annulus frozen (corr={frozen[0]:.3f}/{frozen[1]:.3f}), '
                                   f'stuck')
                    self._nav_count('minimap_freeze')
                    joystick.release()
                    if not self.nav_riding and now - unlock_time >= 1.5 and self.is_locked_on(self.device.image):
                        self._nav_unlock()
                    return ['stuck']
            diverged = (result.position is not None and prev_fix is not None and distance(prev_fix, position) >= 0.8
                        and abs(angle_diff(bearing(prev_fix, position),
                                           bearing(position, waypoint.position))) > 25.)
            if result.position is not None:
                prev_fix = position
            if command.action in ('steer', 'jump', 'stuck') and not self.nav_riding and now - unlock_time >= 1.5 \
                    and (command.action == 'stuck' or diverged) and self.is_locked_on(self.device.image):
                logger.info(f'Goto {waypoint}: target lock hijack detected, unlocking')
                joystick.release()
                self._nav_unlock()
                unlock_time = now
                prev_fix = None
                controller.down = False
                controller.best_time = now
                continue
            if command.action == 'steer':
                joystick.camera = command.camera
                joystick.steer(command.bearing, run=command.run)
                if self._nav_dash_due(waypoint, position, command.run, reckon is not None, now - dashed):
                    joystick.dash()
                    dashed = now
                    self._nav_count('dash')
                elif (self.nav_riding and not reckon and now - dashed >= 1.5
                      and self._nav_mount_dash_due(waypoint, position)):
                    joystick.dash()
                    dashed = now
                    self._nav_count('mount_dash')
                elif self.nav_riding:
                    self._nav_observe_mount_satiety()
            elif command.action == 'jump':
                joystick.camera = command.camera
                # Always jump with `run=True` on foot so 1.3m tree roots / rock ledges (e.g. hollow trunk
                # entrance at 雾叶密林 2610144) vault cleanly instead of stalling on a walk-speed hop.
                joystick.steer(command.bearing, run=True if not self.nav_riding else command.run)
                joystick.jump()
                self._nav_count('jump')
            elif command.action == 'release':
                joystick.release()
            if command.is_end:
                if command.action == 'arrive' and end and reckon is not None:
                    # Arrived by dead reckoning: not an arrival until a fix says so, a tracked node or the big map
                    # (predicted movement is not movement, she may be pushing at a wall)
                    joystick.release()
                    fixed = self.nav_beacon_fix() or self.nav_relocate()
                    if fixed is None:
                        logger.warning(f'Goto {waypoint}: arrived by dead reckoning, no fix to confirm it')
                        return ['lost']
                    if distance(fixed, waypoint.position) > controller.threshold:
                        if self._nav_relocated_still(waypoint, relocated, fixed):
                            return ['stuck']
                        relocated = fixed
                        logger.info(f'Reckoned arrival, relocated ({fixed[0]:.1f}, {fixed[1]:.1f}): go on')
                        self._nav_count('relocate')
                        self.minimap.reckon(fixed, self.RECKON_RADIUS)
                        reckon = DeadReckoning(fixed, time.time())
                        controller = GotoController(waypoint, end=end, camera=controller.camera, motion=motion)
                        controller.last_position, controller.last_time = fixed, time.time()
                        continue
                if controller.camera is not None:
                    self.map_camera = controller.camera
                self._nav_record_speed(controller.motion, controller)
                if end or command.action != 'arrive':
                    joystick.release()
                logger.info(f'Goto {waypoint}: {command.action}, at {position}')
                return [command.action]

    def _nav_mount_dash_due(self, waypoint, position):
        """
        Tap mount sprint/dash when the universal horse-dash icon is ready (`mount_dash_ready`),
        staying safely clear of links, water and steep edges on ground mounts.
        """
        if position is None or getattr(waypoint.position, 'kind', None) is not None:
            return False
        remain = distance(position, waypoint.position)
        min_rem = self.FLY_DASH_REMAIN if self.nav_flying else self.MOUNT_DASH_REMAIN
        self._nav_observe_mount_satiety()
        if remain <= min_rem or not self.mount_can_dash():
            return False
        if not self.nav_flying:
            walk = load_walk(self.minimap.plane) if self.minimap.plane else None
            if walk is not None:
                t = self.MOUNT_DASH_AHEAD / remain
                ahead = (position[0] + (waypoint.position[0] - position[0]) * t,
                         position[1] + (waypoint.position[1] - position[1]) * t)
                i, j, _, _ = walk._samples(position, ahead)
                inside = (i >= 0) & (i < walk.width) & (j >= 0) & (j < walk.height)
                if not inside.all() or np.isin(walk.classes[j, i], (BLOCKED, WATER, STEEP)).any():
                    return False
        return True

    def _nav_dash_due(self, waypoint, position, run, reckoned, since):
        """
        Returns:
            bool: If the walk dashes now (NAV_DASH): on foot, running, with a fix, DASH_INTERVAL seconds after the
                last dash, more than DASH_REMAIN metres from a waypoint that is not a link's take-off, on land with
                DASH_AHEAD metres of land ahead (no water, no cliff, nothing blocked)
        """
        if not self.NAV_DASH or not run or self.nav_riding or reckoned or since < self.DASH_INTERVAL:
            return False
        if getattr(waypoint.position, 'kind', None) is not None:
            return False
        remain = distance(position, waypoint.position)
        if remain <= self.DASH_REMAIN:
            return False
        walk = load_walk(self.minimap.plane) if self.minimap.plane else None
        if walk is not None:
            # The cells from where she is to DASH_AHEAD metres on, her own included (WalkGrid.line() lets an end
            # stand in a blocked cell, a dash may not)
            t = self.DASH_AHEAD / remain
            ahead = (position[0] + (waypoint.position[0] - position[0]) * t,
                     position[1] + (waypoint.position[1] - position[1]) * t)
            i, j, _, _ = walk._samples(position, ahead)
            inside = (i >= 0) & (i < walk.width) & (j >= 0) & (j < walk.height)
            if not inside.all() or np.isin(walk.classes[j, i], (BLOCKED, WATER, STEEP)).any():
                return False
        return True

    def _nav_relocated_still(self, waypoint, relocated, fixed):
        """
        Returns:
            bool: If a fix of the reckoning found her where the one before did (RELOCATE_STILL): the walk is stuck
        """
        if relocated is None or distance(fixed, relocated) >= self.RELOCATE_STILL:
            return False
        logger.warning(f'Goto {waypoint}: relocated where the fix before was, ({fixed[0]:.1f}, {fixed[1]:.1f}), '
                       f'she makes no way: stuck')
        self._nav_count('relocate_still')
        self.joystick.release()
        return True

    def _walk_combat(self, state, now):
        """
        A fight during the walk: 自动战斗中, or HP going down twice in a row. The fight is handed to
        handle_walk_combat(), which fights or flees.

        Args:
            state (dict): 'hp' highest HP of the walk, 'hurt' frames in a row with less, 'quiet' no check before

        Returns:
            bool: True to end the walk with 'combat'
        """
        hp = self.hp_ratio()
        if hp > state['hp']:
            state['hp'] = hp
        state['hurt'] = state['hurt'] + 1 if hp < state['hp'] - self.HURT_DROP else 0
        if now < state['quiet']:
            return False
        if state['hurt'] < 2 and not self.is_field_combat():
            return False
        self._nav_count('combat')
        if self.handle_walk_combat():
            # Walk on, ask again only if HP keeps going down
            state['hp'] = hp
            state['hurt'] = 0
            state['quiet'] = now + 3.
            return False
        return True

    def _goto_around(self, waypoint, end):
        """
        Walk to a waypoint through the via points of the walk grid, go around what a stuck walk ran into.
        A stuck ride gets off and goes on foot first; a stuck walk steps back, marks the ground ahead (more of it
        when stuck at the same place again) and goes around on the grid.

        Returns:
            list[str]: The result of the waypoint, see _goto()
        """
        replans = 0
        last_stuck = None
        road_tried = False
        fly_tried_at = None
        fly_attempts = 0
        around_deadline = time.time() + max(waypoint.timeout or 150., 150.)

        def _can_try_fly(pos):
            # Stroll stays in the air: a failed hop should get another try instead of a long walk.
            limit = 4 if getattr(self, 'nav_keep_mounted', False) else 2
            return fly_attempts < limit and (
                fly_tried_at is None or (pos is not None and distance(fly_tried_at, pos) >= 15.)
            )

        while 1:
            if time.time() >= around_deadline:
                logger.warning(f'Goto {waypoint}: _goto_around time cap reached')
                return ['timeout']
            motion = FlyMotion if self.nav_flying else (MountMotion if self.nav_riding else MotionModel)
            here = self.minimap.position
            if _can_try_fly(here) and self._can_resume_cruise(here, waypoint):
                fly_tried_at = here
                fly_attempts += 1
                logger.info(f'Goto {waypoint}: prefer low cruise over ground route')
                fly_res = self._goto_fly(waypoint, end=end)
                if fly_res not in (['no_fly'], ['stuck']):
                    return fly_res
                continue  # Re-read position and motion before planning the fallback.
            walk = self.nav_walk() if here is not None else None
            path = None
            if here is not None and replans >= self.ROAD_DETOUR and not road_tried:
                path = self.nav_road_path(here, waypoint.position)
                if path:
                    road_tried = True
                    logger.info(f'Goto {waypoint}: around by the roads')
                    self._nav_count('road_detour')
            if path is None and here is not None:
                radius = max(waypoint.get_threshold(end), waypoint.blocked_threshold)
                heights = self.nav_heights(here, waypoint)
                if heights is not None and self.nav_reaches(here, waypoint.position, metres=radius,
                                                            heights=heights) is False:
                    # No mesh way to the waypoint's layer: try aerial flight if open-air & clear of closed gates
                    if _can_try_fly(here) and self._should_fly_shortcut(
                            here, waypoint.position, None, walk=walk, height=waypoint.height):
                        fly_tried_at = here
                        fly_attempts += 1
                        fly_res = self._goto_fly(waypoint, end=end)
                        if fly_res not in (['no_fly'], ['stuck']):
                            return fly_res
                        if fly_res == ['stuck']:
                            continue
                    cur_y = heights[0] if heights else None
                    same_floor = (
                        cur_y is not None
                        and waypoint.height is not None
                        and abs(cur_y - waypoint.height) <= 6.0
                    )
                    if distance(here, waypoint.position) <= 10.0 \
                            and (same_floor
                                 or not self.minimap.plane
                                 or not self.nav_has_roof_above(self.minimap.plane, waypoint.position,
                                                                waypoint.height)):
                        # Within a few metres on the same cave/ground floor (e.g. a solid puzzle pedestal cut out
                        # of Recast) or an off-mesh open-air ledge/rock/island: finish the final approach on foot.
                        close_res = self._goto(waypoint, end=end, motion=MotionModel)
                        if close_res == ['arrive']:
                            return close_res
                    logger.warning(f'Goto {waypoint}: no way to its layer at y {waypoint.height:.1f} from '
                                   f'({here[0]:.1f}, {here[1]:.1f})')
                    self._nav_count('unreachable')
                    return ['unreachable']
                plan = self.nav_plan(here, waypoint.position, radius=radius, heights=heights)
                if not plan.ok:
                    # Neither the mesh nor the grid has a way: try aerial flight before giving up as unreachable.
                    # Stroll also flies an obstacles-only refusal. Those are learned stuck-cells or a region
                    # outline, and the 100 m scan never starts if the leg is dropped on the ground.
                    stroll_over = (
                        self._stroll_ignores_region_wall()
                        and plan.reason == 'obstacles'
                        and _can_try_fly(here)
                        and self.nav_fly_allowed()
                        and 2. <= distance(here, waypoint.position) <= self._fly_max_dist()
                        and (not self.minimap.plane or (
                            self.nav_flight_clear_of_gates(self.minimap.plane, here, waypoint.position)
                            and not self._nav_target_has_roof(
                                self.minimap.plane, waypoint.position, height=waypoint.height, start=here)
                        ))
                    )
                    if stroll_over:
                        logger.info(
                            f'Goto {waypoint}: no ground way ({plan.reason}), stroll flies '
                            f'{distance(here, waypoint.position):.0f}m'
                        )
                    if stroll_over or (_can_try_fly(here) and self._should_fly_shortcut(
                            here, waypoint.position, None, walk=walk, height=waypoint.height)):
                        fly_tried_at = here
                        fly_attempts += 1
                        fly_res = self._goto_fly(waypoint, end=end)
                        if fly_res not in (['no_fly'], ['stuck']):
                            return fly_res
                        if fly_res == ['stuck']:
                            continue
                    logger.warning(f'Goto {waypoint}: no way from ({here[0]:.1f}, {here[1]:.1f}), '
                                   f'{plan.status} {plan.reason}')
                    self._nav_count('unreachable')
                    return ['unreachable']
                path = plan.points
                # ETA-based aerial shortcut over long cliff/water detours (only on terminal waypoints; multi-waypoint
                # ground routes already evaluated whole-route & hybrid fly-to-entrance in goto()).
                if end and _can_try_fly(here) and self._should_fly_shortcut(
                        here, waypoint.position, path, walk=walk, height=waypoint.height):
                    fly_tried_at = here
                    fly_attempts += 1
                    logger.info(f'Goto {waypoint}: flying shortcut ({distance(here, waypoint.position):.0f}m air)')
                    self._nav_count('fly_shortcut')
                    fly_res = self._goto_fly(waypoint, end=end)
                    if fly_res not in (['no_fly'], ['stuck']):
                        return fly_res
                    if fly_res == ['stuck']:
                        # Re-plan from our new landed position instead of walking back along the stale pre-flight path
                        continue
            # The plan ends at the waypoint, or where the mesh reaches next to it (its arrival range): that point
            # is walked to as well, the waypoint itself last
            if path and distance(path[-1], waypoint.position) < 0.01:
                via = path[:-1]
            else:
                via = list(path or [])
            if via:
                points = [(round(p[0], 1), round(p[1], 1)) for p in via]
                logger.info(f'Goto {waypoint} through {len(via)} via points: {points}')
            # The point it walks to when it stops
            target = waypoint.position
            for k, point in enumerate(via):
                # A LinkPoint is a tuple with a kind, keep it
                target = point if isinstance(point, tuple) else tuple(point)
                kind = getattr(point, 'kind', None)
                link = kind in self.LINK_HOLD
                prev_link = k > 0 and getattr(via[k - 1], 'kind', None) in self.LINK_HOLD
                next_pt = via[k + 1] if k + 1 < len(via) else waypoint.position
                if not link and not prev_link and self._should_skip_via(target, next_pt):
                    here_pos = self.minimap.position
                    logger.info(f'Skip passed via ({target[0]:.1f}, {target[1]:.1f}) '
                                f'at ({here_pos[0]:.1f}, {here_pos[1]:.1f})')
                    self._nav_count('skip_via')
                    continue
                takeoff = (
                    self.PAD_TAKEOFF if kind == 'pad'
                    else (self.DROP_TAKEOFF if kind == 'drop' else self.LINK_TAKEOFF)
                )
                stop = Waypoint(target, threshold=takeoff if link else None, expected_end=waypoint.expected_end)
                if link and self.nav_riding:
                    # A jump/pad on a mount clears nothing: ride up close, dismount, then brake onto takeoff
                    if not self._nav_dismounting:
                        self._ride_to_dismount(stop)
                    else:
                        self.mount_set(False)
                    motion = MotionModel
                result = self._goto(stop, end=link, motion=motion)
                if result != ['arrive']:
                    if link and kind == 'pad':
                        landing = via[k + 1] if k + 1 < len(via) else waypoint.position
                        here_now = self.minimap.position
                        if here_now is not None and distance(here_now, landing) < distance(target, landing) * 0.75:
                            # Stall-jump on the pad rim already launched us toward the landing: finish landing check
                            if self.nav_link(kind, target, landing) == 'over':
                                continue
                    break
                if link:
                    landing = via[k + 1] if k + 1 < len(via) else waypoint.position
                    if self.nav_link(kind, target, landing) in ('failed', 'alignment'):
                        # The stuck walk below marks the way to the landing
                        target, result = landing, ['stuck']
                        break
            else:
                target = waypoint.position
                result = self._goto(waypoint, end=end, motion=motion)
            position = self.minimap.position
            if result != ['stuck'] or position is None:
                return result
            if not self.nav_riding and self.is_locked_on(self.device.image):
                logger.info(f'Goto {waypoint}: stuck while locked on, unlocking')
                self._nav_unlock()
            if self.nav_riding and getattr(self, 'nav_keep_mounted', False) and _can_try_fly(position) \
                    and self.nav_fly_allowed() and distance(position, waypoint.position) <= self._fly_max_dist() \
                    and (not self.minimap.plane or (
                        self.nav_flight_clear_of_gates(self.minimap.plane, position, waypoint.position)
                        and not self._nav_target_has_roof(
                            self.minimap.plane, waypoint.position, height=waypoint.height, start=position
                        ))):
                # Scanning only happens in the air. Do not get off and push through grass or a cliff.
                fly_tried_at = position
                fly_attempts += 1
                logger.info(f'Goto {waypoint}: stuck riding, fly over (stay mounted)')
                self._nav_count('fly_unstuck')
                fly_res = self._goto_fly(waypoint, end=end)
                if fly_res not in (['no_fly'], ['stuck']):
                    return fly_res
                continue
            if self.nav_riding and not getattr(self, 'nav_keep_mounted', False):
                # A mount is wider than the character: get off and try again on foot
                logger.info(f'Goto {waypoint}: stuck riding, go on foot')
                if self.nav_flying:
                    self.fly_land(dismount=True)
                else:
                    self.mount_set(False)
                continue
            on_foot_fly = replans >= 1 or getattr(self, 'nav_keep_mounted', False)
            if _can_try_fly(position) and on_foot_fly and self.nav_fly_allowed() \
                    and distance(position, waypoint.position) <= self._fly_max_dist() \
                    and (not self.minimap.plane or (
                        self.nav_flight_clear_of_gates(self.minimap.plane, position, waypoint.position)
                        and not self._nav_target_has_roof(
                            self.minimap.plane, waypoint.position, height=waypoint.height, start=position
                        ))):
                # Ground route stalled repeatedly on terrain/ledge: lift off into flight to clear it
                fly_tried_at = position
                fly_attempts += 1
                logger.info(f'Goto {waypoint}: stuck on foot ({replans} replans), flying over obstacle')
                self._nav_count('fly_unstuck')
                fly_res = self._goto_fly(waypoint, end=end)
                if fly_res not in (['no_fly'], ['stuck']):
                    return fly_res
                if fly_res == ['stuck']:
                    continue
            if replans >= self.REPLAN_MAX:
                return result
            replans += 1
            self._nav_count('replan')
            if distance(position, target) < 2:
                target = waypoint.position
            heading = bearing(position, target)
            moved = self.nav_back_off(heading)
            if moved < self.BACK_OFF_MOVED and here is not None and distance(here, position) < 1.:
                # It moves in no direction: trapped, the caller teleports
                logger.warning(f'Goto {waypoint}: trapped at {position}')
                self._nav_count('trapped')
                return ['stuck']
            again = last_stuck is not None and distance(last_stuck, position) < 6.
            last_stuck = position
            if again and self.NAV_FOLLOWER_AWAY and not self.nav_follower_away and self.follower_state() == 'out':
                # Stuck twice at one spot, in a pocket of rocks the follower kibo may stand in the way back:
                # put it away for the rest of the walk, the walk brings it back at its end
                if self.follower_set(False):
                    self.nav_follower_away = True
                    self._nav_count('follower_away')
            self.nav_block(position, heading, wide=again)
            logger.info(f'Goto {waypoint} stuck, go around ({replans}/{self.REPLAN_MAX})')

    def _nav_update_link_height(self, takeoff, landing, height):
        prev = self.nav_height_here(takeoff)
        self.nav_height_set((prev + height) if prev is not None and height else None, landing)

    def _nav_link_pad(self, takeoff, landing, height=0.):
        """Jump onto a bounce mushroom / jump pad center and wait for launch and landing near `landing`."""
        joystick = self.joystick
        live_cam = getattr(self.minimap, 'camera', None)
        joystick.camera = live_cam if live_cam is not None else (self.map_camera or 0.)
        last = here = None
        launched = False
        jumped = 0.
        try:
            for _ in self.loop(timeout=self.LINK_HOLD.get('pad', 8.), skip_first=False):
                state = self.minimap.update(self.device.image, rotation=False)
                cam = getattr(state, 'camera', None)
                if cam is not None:
                    joystick.camera = cam
                    self.map_camera = cam
                fix = state.position
                if fix is not None:
                    last, here = here, fix
                if here is None:
                    continue
                to_landing = distance(here, landing)
                if to_landing <= self.PAD_CROSS:
                    joystick.release()
                    if last is not None and distance(last, here) < 0.4:
                        break
                    continue
                to_takeoff = distance(here, takeoff)
                if to_takeoff > 2.5 and to_landing < distance(takeoff, landing) * 0.7:
                    launched = True
                    joystick.release()
                elif not launched:
                    now = time.time()
                    if to_takeoff > 0.35:
                        joystick.steer(bearing(here, takeoff), run=to_takeoff > 1.2)
                    if now - jumped >= 1.1:
                        joystick.jump()
                        jumped = now
                else:
                    joystick.release()
        finally:
            joystick.release()
        if here is None:
            logger.warning('Link pad: no fix after it, unknown')
            return 'unknown'
        dist_land = distance(here, landing)
        ok = dist_land <= self.PAD_CROSS
        logger.info(f'Link pad: {dist_land:.1f}m from landing, {"over" if ok else "failed"}')
        if ok:
            self._nav_count('link_pad_ok')
            self._nav_update_link_height(takeoff, landing, height)
        return 'over' if ok else 'failed'

    def nav_link(self, kind, takeoff, landing):
        """
        Cross a link of the navigation mesh from its take-off point: face the landing, launch, hold until across,
        wait until she stands, then judge where she stands.

        Args:
            kind (str): 'jump', 'gap', 'drop' or 'pad'
            takeoff: (x, z) where the character stands, a LinkPoint
            landing: (x, z) on the other part

        Returns:
            str: 'over' if she stands across; 'failed' if not; 'alignment' if she could not be turned to face the
                landing (no jump then); 'unknown' if the minimap can not tell
        """
        if self.nav_riding:
            self.mount_set(False)
        heading = bearing(takeoff, landing)
        across = distance(takeoff, landing)
        height = getattr(takeoff, 'height', 0.)
        logger.info(f'Link {kind} ({takeoff[0]:.1f}, {takeoff[1]:.1f}) -> ({landing[0]:.1f}, {landing[1]:.1f}), '
                    f'{across:.1f}m across, {height:+.1f}m')
        self._nav_count(f'link_{kind}')
        if kind == 'pad':
            return self._nav_link_pad(takeoff, landing, height)
        joystick = self.joystick
        live_cam = getattr(self.minimap, 'camera', None)
        joystick.camera = live_cam if live_cam is not None else (self.map_camera or 0.)
        rad = math.radians(heading)
        need = max(self.LINK_ACROSS * across, 0.5)
        cur_pos = [getattr(self.minimap, 'position', None)]

        def measure():
            # Metres along the line to the landing and off it, None without a fix
            state = self.minimap.update(self.device.image, rotation=False)
            cam = getattr(state, 'camera', None)
            if cam is not None:
                joystick.camera = cam
                self.map_camera = cam
            here = state.position
            cur_pos[0] = here
            if here is None:
                return None
            dx, dz = here[0] - takeoff[0], here[1] - takeoff[1]
            return dx * math.sin(rad) + dz * math.cos(rad), abs(dx * math.cos(rad) - dz * math.sin(rad))

        try:
            if kind in ('jump', 'gap'):
                # Face the landing first at a walk, until the arrow of the minimap points at it: from a standstill
                # the jump went the way she faced, 2 of 3 failed jumps of the live check (12-03 14:0x) went off
                # 30-50 deg; no arrow pointing there in time, no jump
                joystick.steer(heading, run=False)
                aligned = False
                for _ in self.loop(timeout=self.LINK_TURN, skip_first=False):
                    state = self.minimap.update(self.device.image, rotation=True)
                    cam = getattr(state, 'camera', None)
                    if cam is not None:
                        joystick.camera = cam
                        self.map_camera = cam
                    facing = state.rotation
                    if facing is not None and abs(angle_diff(facing, heading)) <= self.LINK_FACING:
                        aligned = True
                        break
                if not aligned:
                    logger.warning(f'Link {kind}: she does not face the landing, no jump')
                    return 'alignment'
                joystick.steer(heading, run=True)
                joystick.jump()
                jumps = self.LINK_JUMPS.get(kind, 1) - 1
            else:
                start_here = cur_pos[0]
                drop_heading = (
                    bearing(start_here, landing)
                    if start_here is not None and distance(start_here, landing) > 0.4
                    else heading
                )
                joystick.steer(drop_heading, run=True)
                jumps = 0
            # Held towards the landing until she is across, LINK_HOLD seconds at most; then until she stands.
            # Not across yet LINK_JUMP_GAP seconds after a jump: the next one, in the air
            started = time.time()
            jumped = started
            drop_hopped = False
            done = None
            for _ in self.loop(timeout=self.LINK_HOLD.get(kind, 1.), skip_first=False):
                done = measure()
                if done is not None and done[0] >= need:
                    break
                if kind == 'drop' and cur_pos[0] is not None and distance(cur_pos[0], landing) > 0.4:
                    joystick.steer(bearing(cur_pos[0], landing), run=True)
                    if not drop_hopped and done is not None and done[0] < 0.35 and time.time() - started >= 0.45:
                        joystick.jump()
                        drop_hopped = True
                if jumps and time.time() - jumped >= self.LINK_JUMP_GAP:
                    joystick.jump()
                    jumps -= 1
                    jumped = time.time()
        finally:
            joystick.release()
        for _ in self.loop(timeout=self.LINK_SETTLE, skip_first=False):
            last, done = done, measure()
            if last is not None and done is not None and abs(done[0] - last[0]) < 0.2:
                break
        if done is None:
            logger.warning(f'Link {kind}: no fix after it, unknown')
            return 'unknown'
        forward, cross = done
        # Forward is not enough: the live check counted a jump that went 5.9 m to the side as over
        ok = forward >= need and cross <= self.LINK_CROSS
        logger.info(f'Link {kind}: {forward:.1f}m of {across:.1f}m across, {cross:.1f}m off the line, '
                    f'{"over" if ok else "failed"}')
        if ok:
            self._nav_count(f'link_{kind}_ok')
            self._nav_update_link_height(takeoff, landing, height)
        return 'over' if ok else 'failed'

    def nav_beacon_fix(self):
        """
        Where the player is from a node tracked on the world HUD (追踪 on the big map: the node's icon with its
        distance, where it is on screen), for maps whose minimap and big map are fog. None here; Explore tracks a
        node and reads it (tasks/map/bigmap/track.py tracked_marker, marker_position).

        Returns:
            tuple[float, float] | None: World (x, z)
        """
        return None

    def nav_relocate(self):
        """
        Where the player is when the minimap can not tell for a while, read elsewhere. None here; classes with the
        big map read it there (World, the nav soak).

        Returns:
            tuple[float, float] | None: World (x, z) on the plane of the minimap

        Pages:
            in: page_main
            out: page_main
        """
        return None

    def nav_back_off(self, heading, seconds=0.8):
        """
        Step back from what the character ran into, so the way around does not start in its corner.
        Straight back first, then to the sides with a jump, until a step moves.

        Args:
            heading: Bearing the character was going to

        Returns:
            float: Metres moved by the step that moved, 0 if none did
        """
        self.joystick.camera = self.map_camera or 0.
        for index, turn in enumerate(self.BACK_OFF):
            before = self.minimap.position
            if before is None:
                return 0.
            self.joystick.steer((heading + turn) % 360)
            if index:
                # The dash: what freed the traps (nav soak 12-03 01:47, the side step moved 24 of 25 times)
                self.joystick.dash()
            # Held until the minimap shows the step, `seconds` at most
            moved = 0.
            for _ in self.loop(timeout=seconds, skip_first=False):
                here = self.minimap.update(self.device.image, rotation=False).position
                if here is not None:
                    moved = distance(before, here)
                    if moved >= self.BACK_OFF_MOVED:
                        break
            self.joystick.release()
            logger.info(f'Back off {turn:.0f} from {heading:.0f}: moved {moved:.1f}m')
            if moved >= self.BACK_OFF_MOVED:
                return moved
        return 0.

    @staticmethod
    def _whole_route_tail(waypoints):
        """
        When `waypoints` is a single-destination ground route (`[via_0, ..., via_k, final]` or
        `[via_0, ..., via_k, approach, final]` with same-position final pair), return the tail slice
        representing the final stop. Returns None for explicit multi-stop patrols.
        """
        if len(waypoints) < 2:
            return None
        tail_start = len(waypoints) - 1
        if len(waypoints) >= 2 and distance(waypoints[-2].position, waypoints[-1].position) < 0.05:
            tail_start = len(waypoints) - 2
        if tail_start == 0:
            return None
        if all(wp.threshold is None and wp.speed == 'run' for wp in waypoints[:tail_start]):
            return waypoints[tail_start:]
        return None

    def _is_low_ceiling_pocket(self, waypoint) -> bool:
        """
        True when `waypoint` sits inside a low-headroom under-bridge / tree-root hollow where an overhead
        NavMesh layer exists `3.0..10.5 m` above `waypoint.height` (e.g. `雾叶密林` wumi `2610144` at
        `y=126.2 m` beneath a `y=131.5 m` bridge deck), while tall mountain caverns (`+12..40 m`) return False.
        """
        h = getattr(waypoint, 'height', None)
        if h is None or not getattr(self.minimap, 'plane', None):
            return False
        walk = self.nav_walk()
        mesh = getattr(walk, 'mesh', None) if walk is not None else None
        if mesh is None:
            return False
        fh = float(h)
        ys = [float(mesh.height(tr, waypoint.position)) for tr in mesh.candidates(waypoint.position, radius=2.5)]
        above = [y for y in ys if y > fh + 3.0]
        return bool(above) and min(above) <= fh + 10.5

    def goto(self, *waypoints):
        """
        Go along a list of positions.

        Args:
            waypoints: (x, z) positions or Waypoint objects

        Returns:
            list[str]: Results of the waypoints, one per waypoint reached ('arrive'), then why the walk stopped
        """
        logger.hr('Goto', level=1)
        waypoints = ensure_waypoints(waypoints)
        logger.info(f'Go along {len(waypoints)} waypoints')
        self.device.screenshot_interval_set(self.GOTO_SCREENSHOT_INTERVAL)
        results = []
        try:
            with self.joystick:
                # Whole-route direct flight shortcut: when a ground route passes intermediate `via`
                # waypoints around rivers/cliffs/towns, evaluate flying directly to the final destination
                # BEFORE mounting a ground mount or walking ground via detours.
                tail = self._whole_route_tail(waypoints)
                wp_heights = None
                if tail is not None and tail[-1].height is not None:
                    walk_grid_h = self.nav_walk()
                    mesh_h = getattr(walk_grid_h, 'mesh', None) if walk_grid_h is not None else None
                    wp_heights = [wp.height for wp in waypoints]
                    trace_y = float(tail[-1].height)
                    for h_idx in range(len(waypoints) - 1, -1, -1):
                        if wp_heights[h_idx] is not None:
                            trace_y = float(wp_heights[h_idx])
                            continue
                        if mesh_h is not None:
                            pt_h = waypoints[h_idx].position
                            cands_h = mesh_h.candidates(pt_h, radius=3.0)
                            if cands_h:
                                best_tr = min(
                                    cands_h,
                                    key=lambda tr: abs(float(mesh_h.height(tr, pt_h)) - trace_y),
                                )
                                cand_layer_y = float(mesh_h.height(best_tr, pt_h))
                                if abs(cand_layer_y - trace_y) <= 18.0:
                                    trace_y = cand_layer_y
                        wp_heights[h_idx] = trace_y
                if (
                    tail is not None
                    and self.minimap.position is None
                    and self.minimap.plane
                    and getattr(self.device, 'image', None) is not None
                    and self.nav_fly_allowed()
                    and self.is_in_main()
                ):
                    for _ in range(2):
                        now_fix = self.map_screenshot()
                        self.minimap.update(self.device.image, now=now_fix, rotation=False)
                        if self.minimap.position is not None:
                            break
                if tail is not None and self.nav_fly_allowed():
                    here = self.minimap.position
                    final_wp = tail[-1]
                    full_path = [wp.position for wp in waypoints]
                    if here is not None and self._should_fly_shortcut(
                            here, final_wp.position, full_path, walk=self.nav_walk(), height=final_wp.height):
                        logger.info(f'Goto {final_wp}: whole-route flying shortcut '
                                    f'({distance(here, final_wp.position):.0f}m air vs {len(waypoints)} ground wps)')
                        self._nav_count('fly_shortcut')
                        fly_res = self._goto_fly(final_wp, end=True)
                        if fly_res == ['arrive']:
                            if final_wp.height is not None:
                                self.nav_height_set(final_wp.height, self.minimap.position or final_wp.position)
                            results = ['arrive'] * len(waypoints)
                            waypoints = []
                        elif fly_res == ['stuck']:
                            landed_here = self.minimap.position
                            if (
                                final_wp.height is not None
                                and self.nav_height is not None
                                and float(self.nav_height) > float(final_wp.height) + 4.5
                            ):
                                walk_roof = self.nav_walk()
                                can_mr = (
                                    walk_roof is not None
                                    and landed_here is not None
                                    and hasattr(walk_roof, 'mesh_route')
                                )
                                mr_down = (
                                    walk_roof.mesh_route(
                                        landed_here,
                                        final_wp.position,
                                        radius=2.5,
                                        heights=(float(self.nav_height), float(final_wp.height)),
                                    )
                                    if can_mr
                                    else None
                                )
                                if (
                                    mr_down is not None
                                    and getattr(mr_down, 'status', '') == 'mesh'
                                    and len(mr_down.points) >= 2
                                ):
                                    down_wps = [Waypoint((float(p[0]), float(p[1]))) for p in mr_down.points[:-1]]
                                    waypoints = down_wps + list(tail)
                                else:
                                    results = ['stuck']
                                    waypoints = []
                            else:
                                # Drop stale pre-flight ground via points and re-plan cleanly from landed spot
                                waypoints = list(tail)
                        elif fly_res != ['no_fly']:
                            results = fly_res
                            waypoints = []
                    elif (
                        here is not None
                        and final_wp.height is not None
                        and self.minimap.plane
                        and self._nav_target_has_roof(
                            self.minimap.plane, final_wp.position, height=final_wp.height, start=here
                        )
                    ):
                        # Hybrid fly-to-cave-entrance / cliff-balcony-lip: when the final target sits under
                        # a cave/building roof, trace connected 3D layer heights backward from `final_wp.height`
                        # across `waypoints` (whose intermediate `via` points carry `height=None`), fly to the
                        # last genuinely open-sky approach waypoint on that exact elevation layer (with no +5m
                        # cliff overhang inside the 3.2m drop zone), then walk inside on that layer.
                        plane_id = self.minimap.plane
                        walk_grid = self.nav_walk()
                        mesh = getattr(walk_grid, 'mesh', None) if walk_grid is not None else None

                        for _hop in range(2):
                            here = self.minimap.position
                            if here is None or len(waypoints) < 2 or wp_heights is None:
                                break
                            full_path = [wp.position for wp in waypoints]
                            chosen_idx = None
                            for allow_under_drop in (False, True):
                                for idx in range(len(waypoints) - 2, -1, -1):
                                    cand = waypoints[idx]
                                    cand_y = wp_heights[idx]
                                    if self.nav_has_roof_above(plane_id, cand.position, cand_y):
                                        continue
                                    if (
                                        mesh is not None
                                        and cand_y is not None
                                        and any(
                                            float(mesh.height(tr, cand.position)) > cand_y + 5.0
                                            for tr in mesh.candidates(cand.position, radius=3.2)
                                        )
                                    ):
                                        continue
                                    if (
                                        not allow_under_drop
                                        and mesh is not None
                                        and cand_y is not None
                                        and any(
                                            float(mesh.height(tr, cand.position)) < cand_y - 4.0
                                            for tr in mesh.candidates(cand.position, radius=3.0)
                                        )
                                    ):
                                        continue
                                    d_cand = distance(here, cand.position)
                                    disconnected = (
                                        mesh is not None
                                        and not mesh.reaches(
                                            here,
                                            cand.position,
                                            radius=3.0,
                                            heights=(self.nav_height_here(here), cand_y),
                                        )
                                    )
                                    if d_cand < 28.0 and not disconnected:
                                        continue
                                    cand_path = None if disconnected else full_path[:idx + 1]
                                    if self._should_fly_shortcut(
                                        here, cand.position, cand_path, walk=walk_grid, height=cand_y
                                    ):
                                        chosen_idx = idx
                                        break
                                if chosen_idx is not None:
                                    break
                            if chosen_idx is None:
                                break
                            idx = chosen_idx
                            cand = waypoints[idx]
                            cand_y = wp_heights[idx]
                            d_cand = distance(here, cand.position)
                            logger.info(
                                f'Goto {final_wp}: hybrid fly-to-entrance wp#{idx + 1}/{len(waypoints)} '
                                f'({d_cand:.0f}m air -> {len(waypoints) - idx - 1} indoor wps)'
                            )
                            self._nav_count('fly_shortcut')
                            approach_wp = replace(
                                cand,
                                height=cand_y,
                                threshold=max(cand.get_threshold(True), 3.0),
                            )
                            fly_res = self._goto_fly(approach_wp, end=True)
                            if fly_res == ['arrive']:
                                if cand_y is not None:
                                    self.nav_height_set(cand_y, self.minimap.position or cand.position)
                                results.extend(['arrive'] * (idx + 1))
                                waypoints = [
                                    replace(wp, height=wp_heights[j]) if wp.height is None else wp
                                    for j, wp in enumerate(waypoints[idx + 1:], start=idx + 1)
                                ]
                                wp_heights = wp_heights[idx + 1:]
                                if len(waypoints) <= 4 or self.nav_fly_has_stamina is not False:
                                    break
                            elif fly_res == ['stuck']:
                                # Drop stale pre-flight via points behind our landed spot and re-plan to final_wp
                                results.extend(['arrive'] * (len(waypoints) - len(tail)))
                                waypoints = [
                                    replace(wp, height=wp_heights[j]) if wp_heights and wp.height is None else wp
                                    for j, wp in enumerate(tail, start=len(waypoints) - len(tail))
                                ]
                                wp_heights = None
                                break
                            else:
                                break
                if waypoints and wp_heights is not None and len(wp_heights) == len(waypoints):
                    waypoints = [
                        replace(wp, height=wp_heights[j]) if wp.height is None else wp
                        for j, wp in enumerate(waypoints)
                    ]
                low_pocket = bool(waypoints) and self._is_low_ceiling_pocket(waypoints[-1])
                if low_pocket and self._path_length(waypoints) <= 22.0:
                    if self.nav_riding:
                        self.mount_set(False)
                # Skip pre-mounting a ground mount when entering a low-ceiling pocket or about to fly straight off
                skip_ground_mount = low_pocket and self._path_length(waypoints) <= 22.0
                if waypoints and self.nav_fly_low_cruise and self.nav_keep_mounted:
                    if self.nav_flying or self._can_resume_cruise(self.minimap.position, waypoints[0]):
                        skip_ground_mount = True
                if len(waypoints) == 1 and self.nav_fly_allowed() and self.nav_fly_has_stamina is False:
                    here = self.minimap.position
                    if here is not None and 28. <= distance(here, waypoints[0].position) <= self._fly_max_dist():
                        skip_ground_mount = True
                if waypoints and not skip_ground_mount \
                        and self._path_length(waypoints) >= self._nav_mount_distance() and self.nav_mount_allowed():
                    self.mount_set(True)
                for index, waypoint in enumerate(waypoints):
                    end = index == len(waypoints) - 1
                    kind = getattr(waypoint.position, 'kind', None)
                    link = kind in self.LINK_HOLD and not end
                    prev_link = (index > 0
                                 and getattr(waypoints[index - 1].position, 'kind', None) in self.LINK_HOLD)
                    if (not end and not link and not prev_link and waypoint.speed == 'run'
                            and waypoint.threshold is None):
                        next_pt = waypoints[index + 1].position
                        if self._should_skip_via(waypoint.position, next_pt):
                            here_pos = self.minimap.position
                            logger.info(
                                f'Skip passed waypoint ({waypoint.position[0]:.1f}, {waypoint.position[1]:.1f}) '
                                f'at ({here_pos[0]:.1f}, {here_pos[1]:.1f})')
                            self._nav_count('skip_via')
                            results.append('arrive')
                            continue
                    if link:
                        # A take-off point of the caller (World keeps the LinkPoints of its plan)
                        takeoff = (
                    self.PAD_TAKEOFF if kind == 'pad'
                    else (self.DROP_TAKEOFF if kind == 'drop' else self.LINK_TAKEOFF)
                )
                        if waypoint.threshold is None or waypoint.threshold > takeoff:
                            waypoint = replace(waypoint, threshold=takeoff)
                    if self.nav_riding and self._nav_dismount_for(end, link) and not self._nav_dismounting:
                        self._ride_to_dismount(waypoint)
                    elif link and self.nav_riding:
                        self.mount_set(False)
                    result = self._goto_around(waypoint, end=end or link)
                    if result == ['arrive'] and waypoint.height is not None:
                        # She stands at the height of where she arrived
                        self.nav_height_set(waypoint.height, self.minimap.position or waypoint.position)
                    if result == ['arrive'] and link:
                        landing = waypoints[index + 1].position
                        if self.nav_link(kind, waypoint.position, landing) in ('failed', 'alignment'):
                            here = self.minimap.position
                            if here is not None:
                                self.nav_block(here, bearing(here, landing))
                            result = ['arrive', 'stuck']
                    results += result
                    if result[-1] != 'arrive':
                        logger.warning(f'Goto stopped at {waypoint}: {result}')
                        break
                keep_flying = (self.nav_fly_low_cruise and self.nav_keep_mounted
                               and results and results[-1] == 'arrive')
                if self.nav_flying and not keep_flying:
                    self.fly_land(dismount=not self.nav_keep_mounted)
                elif self.nav_riding and not self.nav_keep_mounted:
                    self.mount_set(False)
                if self.nav_follower_away:
                    if results and results[-1] == 'arrive':
                        self._nav_count('follower_away_arrive')
                    self.follower_set(True)
                    self.nav_follower_away = False
        finally:
            self.device.screenshot_interval_set()
            self.nav_learn()
        return results

    def _ride_to_dismount(self, waypoint):
        """
        Ride to a point DISMOUNT_DISTANCE before the last waypoint and get off there.
        """
        here = self.minimap.position
        if here is not None and distance(here, waypoint.position) > self.DISMOUNT_DISTANCE * 1.5:
            heading = math.radians(bearing(waypoint.position, here))
            point = (waypoint.position[0] + self.DISMOUNT_DISTANCE * math.sin(heading),
                     waypoint.position[1] + self.DISMOUNT_DISTANCE * math.cos(heading))
            stop = Waypoint(point, threshold=4., expected_end=waypoint.expected_end)
            self._nav_dismounting = True
            try:
                result = self._goto_around(stop, end=True)
            finally:
                self._nav_dismounting = False
            logger.info(f'Ride to {stop}: {result}')
        if self.nav_riding:
            self.mount_set(False)

    def camera_set(self, target, threshold=15, trials=5):
        """
        Turn the camera to a world bearing, closed loop on the view cone of the minimap.

        Args:
            target (float): World bearing, degrees
            threshold (float):
            trials (int): Drags at most

        Returns:
            bool: If the camera is within the threshold
        """
        for _ in range(trials + 1):
            now = self.map_screenshot()
            result = self.minimap.update(self.device.image, now=now)
            if result.camera is None:
                logger.warning('Camera set: the view cone is not readable')
                return False
            diff = angle_diff(target, result.camera)
            if abs(diff) <= threshold:
                self.map_camera = result.camera
                return True
            # Ask for a bit less than the difference, the drag tends to turn more than asked
            self.joystick.camera_turn(diff * 0.7)
        return False
