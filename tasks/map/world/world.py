"""
The open world: where the player is, going somewhere, running a route.

World puts the big map (teleports, where the player is), the minimap tracker, the walk (MapControl.goto) and the
route planner (tasks/map/route) together, in world metres (x, z):

    class Gather(World):
        def run(self):
            plan = plan_route(targets, self.world_teleports(100000))
            self.route_run(plan, self.gather_stop, record=record, deadline=deadline)

A route runs leg by leg: teleport to the landing of the leg, then walk to each stop through its via points and
let the handler act there ('done', 'failed' or 'skip', see RouteRecord). Every walk starts where world_start()
says (tasks/map/route/select.py): on from where she stands, or at the usable landing whose walk gets there sooner,
a landing after a stuck stop; a stop no start has a way to is left unresolved. A lost position is found again on
the big map, or by teleporting to the landing of the leg again; a teleport that is not activated is replaced by
the nearest one that is, unless the walk from there is long across country (the leg is skipped). Teleports found
locked are remembered until the next daily reset (world_teleports_load / world_teleports_save, teleports.py).

Interruptions are extension points for the other features, override them in a subclass or a mixin:
- A dialog or a story scene covers the HUD: the walk hands it to ui_additional() (popup handling, where the
  story skip lives) and goes on by itself.
- is_world_combat() / handle_world_combat(): a fight started in the field. The walk stops when the check
  returns True, the handler fights, then the route goes on to the same stop.
- is_world_dead() / handle_world_dead(): the character fell and waits to be revived.
- handle_world_stuck(stop): the walk made no progress to a stop; the default gives the stop up.
"""
import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from alasio.base.timer import Timer
from alasio.logger import logger

from tasks.map.bigmap.bigmap import nearest_teleport
from tasks.map.bigmap.scan import BigmapScan
from tasks.map.control.control import MapControl
from tasks.map.control.waypoint import Waypoint
from tasks.map.keywords import MapPlane, Teleport
from tasks.map.route.planner import RouteStop, route_points
from tasks.map.route.roads import load_roads
from tasks.map.route.select import TELEPORT_S, WALK_M_PER_S, StartChoice, choose_start
from tasks.map.world.teleports import TeleportRecord

DONE, FAILED, SKIP = 'done', 'failed', 'skip'
# A scene whose minimap draws no map: indoors (the 弗利斯 manor where the story stops, the airship's rooms, 日渡塔),
# where the big map does not open (stroll, 12-04 14:46). The ring around the arrow is grey there (saturation 21), 65
# and more everywhere in the world, the fog, the villages and the homestead included (fight, collection/map/minimap)
MINIMAP_CENTER = (133, 112)
MINIMAP_RING = (22, 70)
MINIMAP_GREY = 40
# Out of such a scene when the walk has no target of its own: the teleport nearest to 日渡尘影·日渡塔遗迹 in 新芽山谷
INDOORS_TELEPORT = 100101


def world_has_map(plane):
    """
    Returns:
        bool: If a plane has a map of its own on the minimap and the big map. The houses of 弗利斯城邦 (弗利斯领主家
            263000, the auction house, the duel hall, the airship rooms) show the generic minimap and their big map
            does not open (story, 12-04 14:27: MAIN_GOTO_BIGMAP tapped 12 times until GameTooManyClickError)
    """
    plane = MapPlane.find(plane)
    return not plane.texture.endswith('/tex_miniMap_General.png')


@dataclass
class RouteRun:
    """What a route_run() did"""
    done: int = 0
    failed: int = 0
    skipped: int = 0
    # Stops no start had a way to (world_start): not walked, apart from the failed
    unresolved: int = 0
    legs: int = 0
    # Teleports of legs that were not activated
    locked: list = field(default_factory=list)
    # Why the run stopped before the end: 'time', 'failures', 'teleports' (none activated on the map),
    # 'enough' (the caller has what it went for), '' if it ran to the end
    aborted: str = ''
    started: float = field(default_factory=time.time)
    # enough() of route_run()
    enough: object = field(default=None, repr=False)
    # Consecutive failed stops across legs (resets on any DONE stop)
    consecutive_failures: int = field(default=0, repr=False)

    def __str__(self):
        seconds = time.time() - self.started
        text = (f'RouteRun(legs={self.legs}, done={self.done}, failed={self.failed}, skipped={self.skipped}, '
                f'{seconds / 60:.1f} min')
        if self.unresolved:
            text += f', unresolved={self.unresolved}'
        if self.locked:
            text += f', locked={self.locked}'
        if self.aborted:
            text += f', aborted={self.aborted}'
        return text + ')'


class World(MapControl, BigmapScan):
    # On a plane without a walk grid: walk instead of teleporting when the target is this close (with a grid,
    # world_start() chooses)
    WALK_LIMIT = 80.
    # Metres from a stop that count as arrived; blocked this close counts too, a node on a bush or a ledge is
    # within the 3 m of its 采集 row
    STOP_THRESHOLD = 2.
    STOP_BLOCKED = 3.
    # A route stops after this many failed stops in a row across legs
    FAILURES_IN_ROW = 5
    # Optional per-leg failure cap (> 0 skips the rest of one stuck leg without aborting later legs)
    LEG_FAILURES_SKIP = 0
    # Seconds to get a fix of the minimap
    LOCATE_TIMEOUT = 4
    # A leg whose teleport is locked walks from the nearest activated landing instead, unless that walk has more
    # than FALLBACK_OFFROAD off-road metres or FALLBACK_METRES in all: then the leg is skipped (a walk of 150 m
    # across country from 缘岩山地 got stuck)
    FALLBACK_OFFROAD = 60.
    FALLBACK_METRES = 300.
    # Stuck on the way: step DETOUR_BACK metres back and DETOUR_SIDE aside, right then left, then give up. Off:
    # MapControl.goto goes around obstacles on the walk grid itself (feat-nav), (1, -1) to add these steps
    DETOUR_SIDES = ()
    # Indoors, where the big map does not open: out through the homestead once per world_position()
    # (world_leave_indoors). StoryQuest walks indoors by the quest marker and turns it off
    WORLD_LEAVE_INDOORS = True
    # A walk that loses the position this many times gives up: stuck where the minimap cannot follow (an air wall
    # at the edge of the map), the big map finds the same spot every time
    RELOCATIONS = 3
    DETOUR_BACK = 3.
    DETOUR_SIDE = 6.

    """
    Position
    """

    def world_locate(self, timeout=None):
        """
        A fix of the minimap tracker on the world HUD.

        Returns:
            tuple[MapPlane, tuple[float, float]] | None: None if the tracker has no plane or no fix

        Pages:
            in: page_main
        """
        if not self.minimap.plane:
            return None
        for _ in self.loop(timeout=timeout or self.LOCATE_TIMEOUT):
            if not self.is_in_main():
                if self.ui_additional():
                    continue
                continue
            result = self.minimap.update(self.device.image)
            if result.position is not None:
                return MapPlane.find(result.plane), result.position
        return None

    def world_position(self, toward=None):
        """
        Where the player is: the minimap tracker, the big map when the tracker cannot tell. Indoors, where the big map
        does not open, out through the homestead first (world_leave_indoors), unless WORLD_LEAVE_INDOORS is off.

        Args:
            toward (tuple): (plane, (x, z)) where the caller goes, the teleport out of indoors is the one nearest to it

        Returns:
            tuple[MapPlane, tuple[float, float]] | None: Map and world (x, z), None if unknown

        Pages:
            in: Any
            out: page_main
        """
        self.ui_goto_main()
        found = self.world_locate()
        if found is not None:
            return found
        if self.is_indoors():
            # The big map does not open in here (its button tapped until GameTooManyClickError, 12-04)
            plane, position = toward if toward is not None else (None, None)
            if not self.WORLD_LEAVE_INDOORS or not self.world_leave_indoors(plane, position):
                logger.warning('World position unknown: indoors, where the big map does not open')
                return None
            found = self.world_locate()
            if found is not None:
                return found
        found = self.bigmap_player()
        self.ui_goto_main()
        if found is None:
            logger.warning('World position unknown')
            return None
        plane, position = found
        self.map_init(plane, position=position, radius=30)
        return self.world_locate() or (plane, position)

    """
    Going somewhere
    """

    def world_teleports(self, plane=None):
        """
        Teleports to plan with: the ones of the plane, without those found locked during this run and those on ground
        a world gate closes (nav_gates_closed).

        Returns:
            list[Teleport]:
        """
        out = []
        for teleport in Teleport.instances.values():
            if teleport.is_gate or not teleport.landing or teleport in self.teleport_locked:
                continue
            if plane is not None and teleport.arrival_plane_id != MapPlane.find(plane).id:
                continue
            if self.nav_gate_at(teleport.arrival_plane_id, teleport.landing) is not None:
                # On ground a world gate closes: behind an air wall, in poison
                continue
            out.append(teleport)
        return out

    def world_goto(self, plane, position, threshold=None, height=None):
        """
        Go to a position: walk from where the player stands or teleport to a landing first, as world_start()
        chooses, then walk around lakes and cliffs with the via points of the walk grid.

        Args:
            plane (MapPlane | int | str):
            position (tuple[float, float]): World (x, z)
            threshold (float): Metres that count as arrived
            height (float): y of the position where known (a quest's target): the plans keep to the mesh layer
                nearest it, and the start's where the walk knows hers (the 灯炭矿场 entrance at 208.7 m under a
                cliff at 300 m was planned across the two); None plans in 2D as before

        Returns:
            bool: If arrived

        Pages:
            in: Any
            out: page_main
        """
        plane = MapPlane.find(plane)
        position = (float(position[0]), float(position[1]))
        logger.hr(f'World goto {plane.cn} ({position[0]:.1f}, {position[1]:.1f})', level=2)
        if not world_has_map(plane):
            # Nothing tells where she is in there: the minimap shows no map, the big map does not open
            logger.warning(f'World goto: {plane.cn} is a house without a map of its own, no position to walk by')
            return False
        here = self.world_position(toward=(plane, position))
        standing = here[1] if here is not None and here[0].id == plane.id else None
        choice = self.world_start(plane, position, standing, radius=self.route_radius(threshold or self.STOP_THRESHOLD),
                                  height=height)
        if choice is None:
            # No walk grid on the plane: walk when it is close, else from the nearest activated landing
            start = standing if standing is not None and math.dist(standing, position) <= self.WALK_LIMIT else None
            if start is None:
                teleport = self.teleport_nearest(plane, position)
                if teleport is None:
                    return False
                self.map_init(teleport.arrival_plane, teleport.landing)
                start = teleport.landing
        elif choice.kind == 'unresolved':
            return False
        else:
            start = choice.teleport.landing if choice.kind == 'teleport' else standing
        walk = self.nav_walk(plane)
        if choice is not None and choice.path is not None and (
                height is not None or choice.path.reason == 'fly_fallback'):
            # The start's plan with the layers of both ends (or direct aerial fallback): the road planner plans in 2D
            points = list(choice.path.points)
        else:
            points = route_points(walk, load_roads(plane) if walk is not None else None, start, position).points
        # No points: the planner has no way to the position itself (inside a counter, a rock), the walk plans to
        # within its arrival range
        stop = RouteStop(position=position, kind='goto')
        return self.route_walk(points[:-1], stop, threshold=threshold, height=height) == 'arrive'

    def world_open_sky_teleports(self, plane, teleports=None):
        """
        Activated teleports of `plane` whose landing pads are open to the sky (no overhead cave/arch roof
        blocking aerial takeoff, e.g. excluding 日渡尘影·日渡塔遗迹 under its +35 m stone archway,
        弗利斯城邦 under +57 m overhang, and 瀑布湖·简易节点 under +45 m cliff overhang).
        Falls back to all usable teleports if none are open-sky.
        """
        tps = self.world_teleports(plane) if teleports is None else list(teleports)
        pid = MapPlane.find(plane).id
        open_sky = [
            t for t in tps
            if not getattr(t, 'landing', None)
            or not self.nav_has_roof_above(pid, t.landing, getattr(t, 'landing_height', None))
        ]
        return open_sky or tps

    def world_walk_floor_height(self, plane, position, height):
        """
        When a target floats in mid-air underneath an overhead cavern ceiling / stone arch
        (`nav_has_roof_above(plane, position, height)` is True, e.g. `迹影崖谷` astraxiom `3600772`
        at `(-54.0, 336.0, y=177.3)` floating `+12.0 m` above the `y=165.4 m` cavern floor beneath a
        `y=199.0 m` mountain roof), snap the ground-walk target height down to the cavern floor
        polygon directly underneath `(position, height)` so 3D `mesh.route` walks into the cavern
        instead of failing with `endpoint_unknown` and falling back to 2D roof A*.
        """
        if height is None or not plane:
            return height
        h = float(height)
        plane_id = MapPlane.find(plane).id
        walk = self.nav_walk(plane_id)
        mesh = getattr(walk, 'mesh', None) if walk is not None else None
        if mesh is None:
            return h
        pos = (float(position[0]), float(position[1]))
        has_vy = getattr(mesh, 'vertex_y', None) is not None and hasattr(mesh, 'triangles')

        def _clamped_h(tr, pt):
            hy = float(mesh.height(tr, pt))
            if has_vy:
                vy = mesh.vertex_y[mesh.triangles[tr]]
                hy = min(max(hy, float(vy.min())), float(vy.max()))
            return hy

        has_overhang = self.nav_has_roof_above(plane_id, pos, h) or any(
            _clamped_h(tr, pos) > h + 5.0 for tr in mesh.candidates(pos, radius=2.5)
        )
        if not has_overhang:
            return h
        cands = [_clamped_h(tr, pos) for tr in mesh.candidates(pos, radius=2.5)]
        if not cands:
            cands = [_clamped_h(tr, pos) for tr in mesh.candidates(pos, radius=3.8)]
        if any(abs(y - h) <= 3.5 for y in cands):
            return h
        below = [y for y in cands if y < h - 3.5]
        return max(below) if below else h

    def world_pocket_entrance(self, plane, position, height):
        """
        When a target sits inside an un-meshed hollow tree trunk / rock alcove under an overhanging
        upper cliff (`y > h + 3.8 m` within `4.0 m`, zero NavMesh floor `<= h + 3.5 m` within `3.8 m`,
        e.g. `雾叶密林` wumi `2610144` at `(-697.1, -34.9, y=126.2)` backed by a `y=131.8 m` NE cliff),
        find the closest lower/same-level NavMesh entrance pad `(ent_xy, ent_y)` within `4.0..7.2 m` so
        3D routing approaches the hollow mouth (`(-701.0, -38.8, y=124.3)`) instead of the `+5.6 m` cliff roof.
        """
        if height is None or not plane:
            return None
        plane_id = MapPlane.find(plane).id
        walk = self.nav_walk(plane_id)
        mesh = getattr(walk, 'mesh', None) if walk is not None else None
        if mesh is None:
            return None
        pos = (float(position[0]), float(position[1]))
        h = float(height)
        has_vy = getattr(mesh, 'vertex_y', None) is not None and hasattr(mesh, 'triangles')

        def _clamped_h(tr, pt):
            hy = float(mesh.height(tr, pt))
            if has_vy:
                vy = mesh.vertex_y[mesh.triangles[tr]]
                hy = min(max(hy, float(vy.min())), float(vy.max()))
            return hy

        near_38 = [_clamped_h(tr, pos) for tr in mesh.candidates(pos, radius=3.8)]
        if not near_38 or not any(y > h + 3.8 for y in near_38):
            return None
        if any(y <= h + 3.5 for y in near_38):
            return None
        best = []
        for r_m in (4.4, 5.6, 6.8):
            for deg in range(0, 360, 15):
                rad = math.radians(deg)
                pt = (float(pos[0] + r_m * math.sin(rad)), float(pos[1] + r_m * math.cos(rad)))
                in_ys = [
                    _clamped_h(tr, pt)
                    for tr in mesh.candidates(pt, radius=0.6)
                    if mesh.contains(tr, pt)
                ]
                ent_ys = [y for y in in_ys if (h - 4.8) <= y <= (h + 1.8)]
                if not ent_ys:
                    continue
                ent_y = min(ent_ys, key=lambda y: abs(y - h))
                if any(_clamped_h(tr, pt) > ent_y + 4.0 for tr in mesh.candidates(pt, radius=1.2)):
                    continue
                clean_cell = True
                if hasattr(walk, 'cell_of') and hasattr(walk, 'classes'):
                    ci, cj = walk.cell_of(*pt)
                    if walk.contains(ci, cj) and int(walk.classes[cj, ci]) in (0, 2, 7):
                        clean_cell = False
                best.append((clean_cell, -r_m, -abs(ent_y - h), pt, ent_y))
            if any(b[0] for b in best):
                break
        if not best:
            return None
        best.sort(reverse=True)
        return best[0][3], best[0][4]

    def world_open_air_lip(self, plane, position, height, radius=3.0, max_dist=60.0, max_tris=400):
        """
        When a target sits under a roof/overhang on an isolated cliff balcony or cave-mouth shelf
        that no ground teleport reaches, BFS walkable NavMesh triangles from the target's elevation
        layer to find the closest open-air landing lip on the same connected shelf, plus the short
        walkable path from that lip into `position`.

        Returns:
            tuple[tuple[float, float], float, list] | None: `(lip_xy, lip_y, walk_points)` or None
        """
        walk = self.nav_walk(plane)
        mesh = getattr(walk, 'mesh', None) if walk is not None else None
        if mesh is None or height is None:
            return None
        from collections import deque
        plane_id = MapPlane.find(plane).id
        pos = (float(position[0]), float(position[1]))
        h = float(self.world_walk_floor_height(plane_id, pos, height))
        cands = mesh.candidates(pos, radius=max(radius, 3.0))
        start_tri = None
        unmeshed_cave = False
        if cands:
            cand_tri = min(cands, key=lambda tr: abs(float(mesh.height(tr, pos)) - h))
            if abs(float(mesh.height(cand_tri, pos)) - h) <= 3.5:
                start_tri = cand_tri
        if start_tri is None:
            # Target sits inside an un-meshed cave pocket beneath an overhead mountain roof
            # (e.g. 圣树晶途 wumi 2500154 (-60.8, 947.6, y=259.6) under y=295.8m, cave mouth 29.6m SE;
            #  迷迹森林 puzzle 1300576 (79.6, 169.6, y=221.4) under y=232.1m, cave mouth 13.2m E at y=225.5m):
            # locate the nearest NavMesh triangle on the target's elevation layer (`h ± 4.5m`) within 36m.
            wide_matches = []
            for tr in mesh.candidates(pos, radius=min(max_dist, 36.0)):
                cx, cz = float(mesh.centres[tr, 0]), float(mesh.centres[tr, 1])
                cy = float(mesh.height(tr, (cx, cz)))
                if abs(cy - h) <= 4.5:
                    wide_matches.append((math.dist((cx, cz), pos), tr))
            if not wide_matches:
                return None
            wide_matches.sort(key=lambda item: item[0])
            start_tri = wide_matches[0][1]
            unmeshed_cave = True
        has_vy = getattr(mesh, 'vertex_y', None) is not None and hasattr(mesh, 'triangles')

        def _clamped_h(tr, pt):
            hy = float(mesh.height(tr, pt))
            if has_vy:
                vy = mesh.vertex_y[mesh.triangles[tr]]
                hy = min(max(hy, float(vy.min())), float(vy.max()))
            return hy

        seen = {start_tri}
        queue = deque([start_tri])
        open_lips = []
        while queue and len(seen) < max_tris:
            tri = queue.popleft()
            cx, cz = float(mesh.centres[tri, 0]), float(mesh.centres[tri, 1])
            d = math.dist((cx, cz), pos)
            if d > max_dist:
                continue
            cy = float(mesh.height(tri, (cx, cz)))
            if abs(cy - h) > 5.5:
                continue
            if not self.nav_has_roof_above(plane_id, (cx, cz), cy):
                clear_14 = True
                wide_sky_28 = True
                cands_14 = set(mesh.candidates((cx, cz), radius=1.4))
                for tr_r in mesh.candidates((cx, cz), radius=2.8):
                    if _clamped_h(tr_r, (cx, cz)) > cy + 4.5:
                        wide_sky_28 = False
                        if tr_r in cands_14:
                            clear_14 = False
                            break
                score_d = d - (5.0 if wide_sky_28 else 0.0)
                open_lips.append((not clear_14, score_d, d, (cx, cz), cy))
            for k in range(mesh._starts[tri], mesh._starts[tri + 1]):
                if mesh._edge[k] >= mesh._normal:
                    continue
                nb = mesh._links[k]
                if nb not in seen:
                    nb_cx, nb_cz = float(mesh.centres[nb, 0]), float(mesh.centres[nb, 1])
                    if abs(float(mesh.height(nb, (nb_cx, nb_cz))) - h) <= 5.5:
                        seen.add(nb)
                        queue.append(nb)
        if not open_lips:
            return None
        open_lips.sort(key=lambda item: item[:3])
        for _nc14, _score, _, lip_pt, lip_y in open_lips[:10]:
            if self.nav_gate_at(plane_id, lip_pt) is not None:
                continue
            inner = walk.plan(lip_pt, pos, radius=radius, heights=(lip_y, h))
            if inner.status in ('straight', 'mesh') and inner.points:
                return lip_pt, lip_y, list(inner.points)
            if unmeshed_cave:
                # 2D grid A* may route over the mountain roof above an un-meshed cave; walk directly into cave pocket
                return lip_pt, lip_y, [pos]
            if inner.ok and inner.points:
                return lip_pt, lip_y, list(inner.points)
        return None

    def world_start(self, plane, position, standing=None, radius=None, landing=False, height=None):
        """
        Where the walk to a position starts, carried out (select.choose_start, the one policy of the walks in the
        world): on from where she stands, or a teleport to the usable landing of the plane whose walk gets there
        sooner. Landings the mesh has no way from are left out; a teleport that fails is left out and the choice
        made again.

        Args:
            plane (MapPlane | int | str):
            position (tuple[float, float]): Where the walk goes
            standing (tuple[float, float]): Where she stands on that plane, None if not known
            radius (float): Metres round the position where standing reaches it, default NAV_REACH_METRES
            height (float): y of the position where known: the plans keep to the mesh layers of both ends
            landing (bool): Start at a landing if one has a way there, from where she stands only if none has
                (stuck on the walk before: walking on from there is often stuck again)

        Returns:
            StartChoice | None: 'walk' from where she stands, 'teleport' arrived at the landing of .teleport,
                'unresolved' if no start has a way there; None if the plane has no walk grid

        Pages:
            in: page_main
            out: page_main
        """
        walk = self.nav_walk(plane)
        if walk is None:
            return None
        position = (float(position[0]), float(position[1]))
        gate = self.nav_gate_at(MapPlane.find(plane).id, position)
        if gate is not None and not (
                hasattr(self, '_stroll_ignores_region_wall') and self._stroll_ignores_region_wall(gate)):
            # No plan in there: blocked on the grid, a search over the whole map to find nothing.
            # Stroll still enters a region-only outline (迹影崖谷): the border landings sit inside it.
            logger.warning(f'Start to ({position[0]:.1f}, {position[1]:.1f}): behind world gate {gate.id} '
                           f'({gate.kind}, opens at {gate.opens_at or "nothing in the data"}), unresolved')
            return StartChoice('unresolved')
        radius = self.NAV_REACH_METRES if radius is None else radius
        tried = set()
        was_trapped = bool(landing)
        while 1:
            landings = [t for t in self.world_teleports(plane) if t not in tried]
            heights = (self.nav_height_here(standing), height) if height is not None else None
            choice = choose_start(walk, None if landing else standing, position, landings, radius=radius,
                                  heights=heights)
            plane_id = MapPlane.find(plane).id
            if choice.kind == 'unresolved' and heights is not None and height is not None:
                # Only fall back to height-agnostic NavMesh start when the target floats in open air off every
                # NavMesh layer (>3 m vertical gap); never drop `heights` on covered under-roof targets (e.g.
                # un-meshed cave grotto `丰饶谷地 wumi 2500154` at `(-60.8, 947.6, y=259.6)` under a `y=295.7 m`
                # mountain roof), which would route onto the mountain roof instead of `world_open_air_lip`.
                mesh = getattr(walk, 'mesh', None)
                cands = mesh.candidates(position) if mesh is not None else ()
                min_dy = min((abs(float(mesh.height(t, position)) - height) for t in cands), default=math.inf)
                if min_dy > 3.0 and not self.nav_has_roof_above(plane_id, position, height):
                    choice = choose_start(walk, None if landing else standing, position, landings, radius=radius,
                                          heights=None)
            max_fly = self._fly_max_dist() if hasattr(self, '_fly_max_dist') else self.FLY_MAX_DIST
            if self.nav_fly_plane_allowed(plane=plane_id) and not self.nav_has_roof_above(plane_id, position, height):
                # Evaluate open-air direct flight starts (standing or usable landing within max_fly, clear of
                # closed world gates): rescues 'unresolved' open-air targets and avoids extreme cross-map detours
                # when a nearby start can fly straight there far sooner.
                from tasks.map.route.walk import WalkPath
                v_fly = max(self._nav_effective_fly_speed(), 1.5)
                candidates = []
                refused = self.nav_fly_refused
                aerial_landings = self.world_open_sky_teleports(plane_id, landings)
                if standing is not None and not was_trapped:
                    cur_y = self.nav_height_here(standing)
                    under_roof = cur_y is not None and self.nav_has_roof_above(plane_id, standing, cur_y)
                    standing_clear = (not under_roof
                                      and (refused is None or self.nav_fly_has_stamina is not None
                                           or math.dist(standing, refused) >= self.FLY_REFUSED_DISTANCE))
                    d = math.dist(standing, position)
                    if standing_clear and d <= max_fly \
                            and self.nav_flight_clear_of_gates(plane_id, standing, position):
                        climb_rate = 6.0 if self.nav_fly_has_stamina is False else 3.0
                        climb_s = (max(0., float(height) - float(cur_y)) / climb_rate
                                   if height is not None and cur_y is not None else 0.)
                        fly_s = max(d / v_fly, climb_s) + self.FLY_TAKEOFF_OVERHEAD_S
                        candidates.append((fly_s, 'walk', None, standing))
                for tp in aerial_landings:
                    d = math.dist(tp.landing, position)
                    if d <= max_fly and self.nav_flight_clear_of_gates(plane_id, tp.landing, position):
                        climb_rate = 6.0 if self.nav_fly_has_stamina is False else 3.0
                        climb_s = (max(0., float(height) - float(tp.landing_height)) / climb_rate
                                   if height is not None and tp.landing_height else 0.)
                        fly_s = max(d / v_fly, climb_s) + TELEPORT_S + self.FLY_TAKEOFF_OVERHEAD_S
                        candidates.append((fly_s, 'teleport', tp, tp.landing))
                if candidates:
                    secs, ckind, ctp, _ = min(candidates, key=lambda c: c[0])
                    use_fly = choice.kind == 'unresolved'
                    if not use_fly:
                        tp_s = TELEPORT_S if choice.kind == 'teleport' else 0.
                        ground_m = max(0., choice.seconds - tp_s) * WALK_M_PER_S
                        real_ground_eta = ground_m / max(self._nav_effective_ground_speed(), 1.5) + tp_s
                        if self.nav_fly_has_stamina is False:
                            margin = 5.0 if ckind == 'walk' else 10.0
                            use_fly = real_ground_eta > secs + margin
                        else:
                            use_fly = real_ground_eta > max(secs * 2.0, secs + 35.0)
                    if use_fly:
                        choice = StartChoice(ckind, ctp, WalkPath([position], 'grid', 'fly_fallback'), secs)
                        self._nav_count('world_fly_fallback')
            elif (
                choice.kind == 'unresolved'
                and height is not None
                and self.nav_fly_plane_allowed(plane=plane_id)
                and self.nav_fly_has_stamina is False
                and self.nav_has_roof_above(plane_id, position, height)
            ):
                # Isolated cliff balcony / cave-mouth shelf under a roof: fly onto the nearest open-air
                # lip of the same connected NavMesh shelf, then walk inside to the under-roof target.
                lip = self.world_open_air_lip(plane_id, position, height, radius=radius)
                if lip is not None:
                    from tasks.map.route.walk import WalkPath
                    lip_pt, lip_y, inner_pts = lip
                    v_fly = max(self._nav_effective_fly_speed(), 1.5)
                    candidates = []
                    refused = self.nav_fly_refused
                    aerial_landings = self.world_open_sky_teleports(plane_id, landings)
                    if standing is not None and not was_trapped:
                        cur_y = self.nav_height_here(standing)
                        under_roof = cur_y is not None and self.nav_has_roof_above(plane_id, standing, cur_y)
                        standing_clear = (not under_roof
                                          and (refused is None or self.nav_fly_has_stamina is not None
                                               or math.dist(standing, refused) >= self.FLY_REFUSED_DISTANCE))
                        d = math.dist(standing, lip_pt)
                        if standing_clear and d <= max_fly \
                                and self.nav_flight_clear_of_gates(plane_id, standing, lip_pt):
                            candidates.append((d / v_fly + self.FLY_TAKEOFF_OVERHEAD_S, 'walk', None))
                    for tp in aerial_landings:
                        d = math.dist(tp.landing, lip_pt)
                        if d <= max_fly and self.nav_flight_clear_of_gates(plane_id, tp.landing, lip_pt):
                            climb_s = (max(0., float(lip_y) - float(tp.landing_height)) / 6.0
                                       if tp.landing_height else 0.)
                            fly_s = max(d / v_fly, climb_s) + TELEPORT_S + self.FLY_TAKEOFF_OVERHEAD_S
                            candidates.append((fly_s, 'teleport', tp))
                    if candidates:
                        secs, ckind, ctp = min(candidates, key=lambda c: c[0])
                        walk_pts = [lip_pt] + [p for p in inner_pts if math.dist(p, lip_pt) > 0.5]
                        if not walk_pts or math.dist(walk_pts[-1], position) > 0.5:
                            walk_pts.append(position)
                        logger.info(
                            f'Roof target ({position[0]:.1f}, {position[1]:.1f}, y={height:.1f}) resolved via '
                            f'open-air balcony lip ({lip_pt[0]:.1f}, {lip_pt[1]:.1f}, y={lip_y:.1f}, '
                            f'{math.dist(lip_pt, position):.1f}m walk-in)'
                        )
                        choice = StartChoice(ckind, ctp, WalkPath(walk_pts, 'grid', 'fly_fallback'), secs)
                        self._nav_count('world_fly_fallback')
            if choice.kind == 'unresolved' and landing and standing is not None:
                landing = False
                continue
            text = f'Start to ({position[0]:.1f}, {position[1]:.1f}): {choice.kind}'
            if choice.teleport is not None:
                text += f' {choice.teleport.cn}'
            if choice.path is not None:
                text += f', {choice.path.status} plan of {choice.seconds:.0f}s'
            if choice.kind == 'unresolved':
                logger.warning(f'{text}, no start has a way there')
            else:
                logger.info(text)
            if choice.kind != 'teleport':
                if tried:
                    # A failed teleport leaves the big map open
                    self.ui_goto_main()
                return choice
            if self.teleport(choice.teleport):
                self.map_init(choice.teleport.arrival_plane, choice.teleport.landing)
                self.nav_height_set(choice.teleport.landing_height, choice.teleport.landing)
                return choice
            tried.add(choice.teleport)

    def route_walk(self, via, stop, threshold=None, height=None):
        """
        Walk through via points to a stop, handling interruptions on the way.

        Args:
            height (float): y of the stop where known, its waypoints plan to the mesh layer nearest it

        Returns:
            str: 'arrive', 'stuck', 'timeout', 'lost' (position not found again), 'combat' (unhandled combat)
        """
        if height is None and stop.target is not None:
            height = stop.target.height or None
        plane_here = (
            getattr(stop.target, 'plane', None) if stop.target is not None else None
        ) or getattr(getattr(self, 'minimap', None), 'plane', None)
        if height is not None and plane_here:
            height = self.world_walk_floor_height(plane_here, stop.position, height)
        from tasks.map.minimap.radar import RADAR_SPECS, MinimapTargetObservation
        stop_kind = getattr(stop, 'kind', '') or (getattr(stop.target, 'kind', '') if stop.target is not None else '')
        stop_key = getattr(stop.target, 'key', '') if stop.target is not None else ''
        if stop_kind in RADAR_SPECS and hasattr(self, 'minimap'):
            prev_obs = getattr(self, '_minimap_target_obs', None)
            if (
                prev_obs is None
                or (stop_key and prev_obs.target_key != stop_key)
                or math.dist(prev_obs.target_pos, stop.position) > 1.0
            ):
                self._minimap_target_obs = MinimapTargetObservation(
                    target_key=stop_key,
                    kind=stop_kind,
                    plane=int(plane_here or 0),
                    target_pos=(float(stop.position[0]), float(stop.position[1])),
                )
            self.minimap.observer = self._minimap_target_obs.observe
        else:
            self._minimap_target_obs = None
            if hasattr(self, 'minimap'):
                self.minimap.observer = None
        threshold = threshold or self.route_threshold(stop)
        checks = [check for check, _ in self.world_interrupts()]
        # A LinkPoint of the navigation mesh stays the position of its waypoint: the walk steps, jumps or drops there
        waypoints = [Waypoint(p if isinstance(p, tuple) else tuple(p), expected_end=checks) for p in via]
        low_pocket = hasattr(self, '_is_low_ceiling_pocket') and self._is_low_ceiling_pocket(
            Waypoint(tuple(stop.position), height=height)
        )
        if threshold < self.STOP_THRESHOLD:
            # Run close on foot (`control.py` already blocks ground-mount summon on `low_pocket`), walk the last metres:
            # keeping `speed='run'` up to `STOP_THRESHOLD + 1.` gives momentum to vault 1.3m tree roots (e.g. 2610144).
            waypoints.append(Waypoint(tuple(stop.position), threshold=self.STOP_THRESHOLD + 1., expected_end=checks,
                                      height=height))
            # Keep exact threshold for normal arrival, but allow a 2.2m blocked fallback so solid nests,
            # pedestals, or tree trunks holding an egg/book/scenic target do not abort at ~1.5-2.0m as stuck.
            blocked_th = max(threshold + 2.4, 4.4) if low_pocket else max(threshold + 1.2, 2.2)
            waypoints.append(Waypoint(tuple(stop.position), threshold=threshold, speed='walk',
                                      blocked_threshold=blocked_th, expected_end=checks, height=height))
        else:
            # Blocked just past the threshold counts too: a node's base 3.1 m from a stop of 3 m (Explore at 护林员之家,
            # 12-04 08:31: stuck there four times)
            waypoints.append(Waypoint(tuple(stop.position), threshold=threshold,
                                      blocked_threshold=max(self.STOP_BLOCKED, threshold + 1.),
                                      expected_end=checks, height=height))
        # goto() ends with the name of the check that fired
        handlers = {check.__name__: handler for check, handler in self.world_interrupts() + self.world_hud_interrupts()}
        detours = list(self.DETOUR_SIDES)
        relocations = 0
        try:
            while waypoints:
                results = self.goto(*waypoints)
                reached = sum(1 for r in results if r == 'arrive')
                last = results[-1] if results else 'arrive'
                if last == 'arrive' and reached >= len(waypoints):
                    return 'arrive'
                # Go on from the waypoint that stopped
                waypoints = waypoints[reached:]
                if last in handlers:
                    logger.info(f'World interrupt: {last}')
                    before_int = self.minimap.position
                    handled = handlers[last]()
                    after_int = self.minimap.position
                    if last == 'is_world_combat' and handled is False:
                        return 'combat'
                    if last in ('is_world_combat', 'is_world_dead') or (
                        before_int is not None and after_int is not None and math.dist(before_int, after_int) > 4.0
                    ):
                        # A fight, revive, or HUD chest detour moved her (often down a cliff layer): refresh unambiguous
                        # single-layer ground height at `after_int` and re-plan cleanly to `stop.position`.
                        if after_int is not None and getattr(self.minimap, 'plane', None) and hasattr(self, 'nav_walk'):
                            walk_int = self.nav_walk()
                            mesh_int = getattr(walk_int, 'mesh', None) if walk_int is not None else None
                            if mesh_int is not None and hasattr(self, 'nav_height_set'):
                                int_ys = [
                                    float(mesh_int.height(tr, after_int))
                                    for tr in mesh_int.candidates(after_int, radius=2.0)
                                    if mesh_int.contains(tr, after_int)
                                ]
                                if int_ys and max(int_ys) - min(int_ys) <= 3.5:
                                    self.nav_height_set(int_ys[0], after_int)
                        waypoints = [w for w in waypoints if w.position == tuple(stop.position)] or waypoints[-1:]
                    continue
                if last == 'lost':
                    relocations += 1
                    if relocations <= self.RELOCATIONS and self.world_relocate():
                        continue
                    return 'lost'
                if last == 'stuck' and detours:
                    self.route_detour(waypoints[0].position, detours.pop(0))
                    continue
                return last
            return 'arrive'
        finally:
            if hasattr(self, 'minimap'):
                self.minimap.observer = None
            obs_done = getattr(self, '_minimap_target_obs', None)
            if obs_done is not None and (obs_done.present + obs_done.absent) > 0:
                logger.info(
                    f'[MinimapRadar] {obs_done.kind} ({obs_done.target_pos[0]:.1f}, {obs_done.target_pos[1]:.1f}): '
                    f'state={obs_done.state} (present={obs_done.present}, absent={obs_done.absent})'
                )

    def route_detour(self, target, side):
        """
        The walk is stuck on a tree, a fence or a rock the walk grid does not know: step back and aside.

        Args:
            target (tuple[float, float]): Where the walk was going
            side (int): 1 for the right of the way to the target, -1 for the left
        """
        here = self.minimap.position
        if here is None:
            return
        way = math.atan2(target[0] - here[0], target[1] - here[1])
        back, aside = self.DETOUR_BACK, self.DETOUR_SIDE * side
        point = (here[0] - back * math.sin(way) + aside * math.cos(way),
                 here[1] - back * math.cos(way) - aside * math.sin(way))
        logger.info(f'Stuck, detour to the {"right" if side > 0 else "left"}: '
                    f'({point[0]:.1f}, {point[1]:.1f})')
        self.goto(Waypoint(point, threshold=2., timeout=8))

    def world_relocate(self):
        """
        Find the position again after the tracker lost it.

        Returns:
            bool: If found on the same map
        """
        plane = self.minimap.plane
        logger.info('Position lost, locate on the big map')
        found = self.bigmap_player()
        self.ui_goto_main()
        if found is None or (plane and found[0].id != plane):
            return False
        self.map_init(found[0], position=found[1], radius=30)
        return True

    def is_indoors(self):
        """
        Returns:
            bool: If the minimap of the world HUD draws no map: indoors, where the big map does not open

        Pages:
            in: page_main
        """
        image = self.device.image
        cx, cy = MINIMAP_CENTER
        r1, r2 = MINIMAP_RING
        crop = image[cy - r2:cy + r2, cx - r2:cx + r2]
        yy, xx = np.mgrid[-r2:r2, -r2:r2]
        ring = (np.hypot(xx, yy) > r1) & (np.hypot(xx, yy) < r2)
        saturation = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)[..., 1][ring].mean()
        return bool(saturation < MINIMAP_GREY)

    def world_leave_indoors(self, plane=None, position=None):
        """
        Out of a scene whose big map does not open (fight, live 12-04 15:59-16:04): into the homestead, whose big map
        opens, then the activated teleport nearest to where the walk goes. The menu's 家园中枢 is only a page that
        moves nobody, and the homestead and back lands indoors again.

        Args:
            plane (MapPlane | int): Map of where the walk goes, None for the open world near 日渡塔遗迹
            position (tuple[float, float]): Where the walk goes

        Returns:
            bool: If out, where the big map opens

        Pages:
            in: page_main indoors
            out: page_main at a landing, or in the homestead if the walk goes there
        """
        from tasks.home.scene import SCENE_PLANE, SCENE_SPAWN, HomeScene
        logger.hr('World leave indoors', level=2)
        scene = self if isinstance(self, HomeScene) else HomeScene(config=self.config, device=self.device)
        scene.scene_enter()
        if plane is not None and MapPlane.find(plane).id == SCENE_PLANE:
            self.map_init(SCENE_PLANE, position=SCENE_SPAWN, radius=30)
            return True
        if plane is None or position is None or not self.world_teleports(plane):
            tower = Teleport.find(INDOORS_TELEPORT)
            plane, position = tower.arrival_plane, tower.landing
        teleport = self.teleport_nearest(plane, position)
        if teleport is None:
            logger.warning('Out of indoors: no teleport to land on')
            return False
        self.map_init(teleport.arrival_plane, teleport.landing)
        return True

    def nav_relocate(self):
        """
        The position from the big map, for a walk that reckons its way where the minimap gives no fix (fog of war);
        MapControl calls it every 20 m reckoned.

        Returns:
            tuple[float, float] | None: (x, z) if found on the map of the walk

        Pages:
            in: page_main
            out: page_main
        """
        found = self.bigmap_player()
        self.ui_goto_main()
        if found is None:
            return None
        plane, position = found
        return position if plane.id == self.minimap.plane else None

    """
    Routes
    """

    # Flush RouteRecord to disk every N stops (and after every leg) so marathon runs never lose progress
    RECORD_SAVE_EVERY = 5
    # Opt-in live sub-region scanning telemetry for open-world exploration & chest harvesters
    TRACK_EXPLORE_SCAN = False
    _last_explore_scan_sig = None

    def on_route_stop_begin(self, stop, record=None, plane=None):
        """Hook fired before navigating to a route target stop."""
        if not self.TRACK_EXPLORE_SCAN or stop is None or stop.target is None:
            return
        try:
            from tasks.explore.region_plan import canonical_category, update_live_scanning_region

            tgt = stop.target
            pid = int(getattr(tgt, 'plane', 0) or (MapPlane.find(plane).id if plane is not None else 0))
            if pid not in (100000, 101000, 200000):
                return
            rid = int(getattr(tgt, 'region', 0) or 0)
            cat = canonical_category(str(getattr(tgt, 'kind', '') or stop.kind or ''))
            sig = (pid, rid, cat)
            if sig == self._last_explore_scan_sig:
                return
            self._last_explore_scan_sig = sig
            update_live_scanning_region(
                getattr(self, 'config', None),
                record,
                plane=pid,
                region_id=rid,
                category=cat,
                position=stop.position,
            )
        except Exception as e:
            logger.debug(f'on_route_stop_begin telemetry skipped: {e}')

    def on_route_stop_done(self, stop, record=None):
        """Hook fired after a route target stop completes (`DONE`)."""
        if not self.TRACK_EXPLORE_SCAN or record is None:
            return
        try:
            from tasks.explore.region_plan import sync_explore_dashboard

            sync_explore_dashboard(getattr(self, 'config', None), record)
        except Exception as e:
            logger.debug(f'on_route_stop_done telemetry skipped: {e}')

    def route_run(self, plan, handler, record=None, deadline=None, enough=None):
        """
        Run the legs of a RoutePlan.

        Args:
            plan (RoutePlan):
            handler (callable): handler(stop) -> 'done', 'failed' or 'skip', called on arrival at each target
            record (RouteRecord): Updated with every stop and saved at the end, targets it has are skipped
            deadline (Timer | float): Time limit of the run, no new stop is started once reached (a float:
                time.time() of it)
            enough (callable): enough() -> True when the run has what it went for, checked before each stop

        Returns:
            RouteRun:
        """
        logger.hr('Route run', level=1)
        logger.info(f'Route: {plan.stats(resolve=False)}')
        if record is not None:
            logger.attr('RouteRecord', record.summary(plan.targets))
        run = RouteRun()
        run.enough = enough
        prev_record = getattr(self, '_active_route_record', None)
        self._active_route_record = record
        try:
            for leg in plan.legs:
                if self._route_over(run, deadline):
                    break
                self.route_leg(leg, handler, record, deadline, run)
        finally:
            self._active_route_record = prev_record
            if record is not None:
                record.save()
        logger.attr('RouteRun', run)
        return run

    def _route_over(self, run, deadline):
        if deadline is not None and (deadline.reached() if isinstance(deadline, Timer) else time.time() >= deadline):
            run.aborted = 'time'
        elif run.enough is not None and run.enough():
            run.aborted = 'enough'
        return bool(run.aborted)

    def route_leg(self, leg, handler, record, deadline, run):
        """
        One leg: teleport to its landing, then every stop in order.
        """
        targets = [stop.target for stop in leg.stops if stop.target is not None]
        if record is not None and not record.filter(targets):
            logger.info(f'Leg {leg.teleport.cn}: every target is collected')
            run.skipped += len(targets)
            return
        logger.hr(f'Leg {leg.teleport.cn}, {len(targets)} targets', level=2)
        run.legs += 1
        teleport = leg.teleport
        if not self.teleport(teleport):
            run.locked.append(teleport.cn)
            # The nearest activated teleport instead, the walk to the first target is longer
            first = targets[0].position if targets else teleport.landing
            teleport = self.route_fallback(teleport, first)
            if not teleport:
                run.skipped += len(targets)
                if teleport is None:
                    # No activated teleport on the map, the other legs would not get further
                    run.aborted = 'teleports'
                return
        self.map_init(teleport.arrival_plane, teleport.landing)
        failures = 0
        via = []
        trapped = False
        dirty = 0
        try:
            for stop in leg.stops:
                if stop.is_via:
                    via.append(stop.position)
                    continue
                if self._route_over(run, deadline):
                    return
                if record is not None and not record.available(stop.target):
                    via = []
                    run.skipped += 1
                    continue
                self.on_route_stop_begin(stop, record=record, plane=teleport.arrival_plane)
                # On from where the stop before left her, or at a landing: where the mesh has no way on (a rock top,
                # below a one-way drop; bench 12-03: 5 of 7 failed walks), where a landing is sooner, and after stuck
                begin = self.route_start(teleport, stop, trapped=trapped)
                if begin is None:
                    via, trapped = [], False
                    run.unresolved += 1
                    continue
                teleport, restart = begin
                if restart is not None:
                    via = restart
                start, started = self.minimap.position, time.time()
                result = self.route_walk(via, stop)
                via = []
                if result == 'lost':
                    result = self.route_reteleport(teleport, stop)
                elif result == 'unreachable':
                    # No way on from where the walk got (a fight moved her, a via point beyond a drop): once more from
                    # where world_start() says now
                    again = self.route_start(teleport, stop, trapped=True)
                    if again is not None:
                        teleport = again[0]
                        result = self.route_walk(again[1] or [], stop)
                trapped = result == 'stuck'
                self.route_walk_log(stop, result, start, started)
                if result == 'arrive':
                    outcome = handler(stop)
                elif result == 'lost':
                    logger.warning(f'Leg {leg.teleport.cn} lost, the rest of the leg is skipped')
                    run.failed += 1
                    if record is not None:
                        record.failed(stop.target)
                        dirty += 1
                    return
                else:
                    outcome = self.handle_world_stuck(stop)
                logger.info(f'Stop {stop}: {outcome}')
                if outcome == DONE:
                    run.done += 1
                    failures = 0
                    run.consecutive_failures = 0
                    if record is not None:
                        record.done(stop.target)
                        dirty += 1
                    self.on_route_stop_done(stop, record=record)
                elif outcome == FAILED:
                    run.failed += 1
                    failures += 1
                    run.consecutive_failures += 1
                    if record is not None:
                        record.failed(stop.target, reached=result == 'arrive')
                        dirty += 1
                    if run.consecutive_failures >= self.FAILURES_IN_ROW:
                        run.aborted = 'failures'
                        return
                    if self.LEG_FAILURES_SKIP and failures >= self.LEG_FAILURES_SKIP:
                        logger.warning(f'Leg {leg.teleport.cn}: {failures} failures in a row, skipping rest of leg')
                        return
                else:
                    run.skipped += 1
                    if record is not None and stop.target is not None and hasattr(record, 'skipped'):
                        record.skipped(stop.target)
                        dirty += 1
                if record is not None and dirty >= self.RECORD_SAVE_EVERY:
                    record.save()
                    dirty = 0
        finally:
            if record is not None and dirty:
                record.save()

    def route_fallback(self, teleport, position):
        """
        The teleport of a leg is locked: teleport to the activated one nearest to the first target instead, if the
        walk from its landing is not long across country.

        Returns:
            Teleport | False | None: Where it arrived, False if the walk would be too long (skip the leg), None if no
                teleport of the map is activated
        """
        plane = teleport.arrival_plane
        walk = self.nav_walk(plane)
        roads = load_roads(plane) if walk is not None else None
        tried = set()
        while 1:
            candidate = nearest_teleport(plane, position, exclude=self.teleport_locked | tried)
            if candidate is None:
                logger.warning(f'No activated teleport on {MapPlane.find(plane).cn}')
                return None
            route = route_points(walk, roads, candidate.landing, position)
            metres = route.road + route.offroad
            if not route.points:
                logger.info(f'Leg of {teleport.cn} skipped: no way known from {candidate.cn}')
                return False
            if route.offroad > self.FALLBACK_OFFROAD or metres > self.FALLBACK_METRES:
                logger.info(f'Leg of {teleport.cn} skipped: from {candidate.cn} {metres:.0f} m, '
                            f'{route.offroad:.0f} off the roads')
                return False
            if self.teleport(candidate):
                return candidate
            tried.add(candidate)

    """
    Teleports this account cannot use yet, remembered between runs
    """

    def world_teleports_load(self):
        """
        Returns:
            TeleportRecord: Its locked teleports are now in teleport_locked, its activated ones in
                teleports_activated
        """
        record = TeleportRecord.for_config(self.config.config_name)
        locked = record.teleports()
        activated = record.activated_teleports()
        if locked:
            logger.attr('TeleportLocked', sorted(t.cn for t in locked))
        if activated:
            logger.attr('TeleportActivated', sorted(t.cn for t in activated))
        self.teleports_activated |= activated
        self.teleport_locked |= locked
        self.teleport_locked -= self.teleports_activated
        return record

    def world_teleports_save(self, record):
        record.update(self.teleport_locked, self.teleports_activated)
        record.save()

    def route_threshold(self, stop):
        """
        Returns:
            float: Metres from a stop that count as arrived, overridden for stops that need to be closer
        """
        return self.STOP_THRESHOLD

    def route_radius(self, threshold):
        """
        Returns:
            float: Metres round a stop where route_walk() arrives with this threshold: blocked within STOP_BLOCKED
                counts too, but for a stop that needs to be closer
        """
        return threshold if threshold < self.STOP_THRESHOLD else max(threshold, self.STOP_BLOCKED)

    def route_walk_log(self, stop, result, start, started):
        """One line per walk: time, straight distance, where it ended and how far from the stop"""
        end = self.minimap.position
        text = f'Walk {result} in {time.time() - started:.1f}s'
        if start is not None and end is not None:
            text += f', {math.dist(start, end):.1f} m straight'
        if end is not None:
            text += f', at ({end[0]:.1f}, {end[1]:.1f}), {math.dist(end, stop.position):.2f} m off'
        logger.info(text)

    def route_start(self, teleport, stop, trapped=False):
        """
        Start the walk to a stop where world_start() says, within the arrival range of route_walk().

        Args:
            teleport (Teleport): The landing the leg goes on with
            trapped (bool): Stuck on the way to the stop before: a landing as long as one has a way there

        Returns:
            tuple[Teleport, list | None] | None: The landing the leg goes on with (the one teleported to, else the
                one it had) and the via points from it, None to walk on with the via of the leg; None if no start
                has a way to the stop
        """
        height = (stop.target.height or None) if stop.target is not None else None
        pocket_ent = None
        if height is not None:
            pocket_ent = self.world_pocket_entrance(teleport.arrival_plane, stop.position, height)
            height = self.world_walk_floor_height(teleport.arrival_plane, stop.position, height)
        radius = self.route_radius(self.route_threshold(stop))
        aim_pos = pocket_ent[0] if pocket_ent is not None else stop.position
        aim_h = pocket_ent[1] if pocket_ent is not None else height
        aim_r = min(radius, 2.0) if pocket_ent is not None else radius
        choice = self.world_start(teleport.arrival_plane, aim_pos, self.minimap.position,
                                  radius=aim_r, landing=trapped, height=aim_h)
        if choice is None:
            # No walk grid on the plane: the landing of the leg again after a stuck stop
            return teleport, (self.route_restart(teleport, stop) if trapped else None)
        if choice.kind == 'unresolved':
            return None
        if choice.kind == 'teleport':
            if pocket_ent is not None:
                pts = (list(choice.path.points)
                       if choice.path is not None and (aim_h is not None or choice.path.reason == 'fly_fallback')
                       else (self.route_via(choice.teleport, aim_pos, height=aim_h, radius=aim_r) + [aim_pos]))
                if not pts or math.dist(pts[-1], aim_pos) > 1.8:
                    pts.append(aim_pos)
                return choice.teleport, pts
            via = (list(choice.path.points[:-1])
                   if choice.path is not None and (height is not None or choice.path.reason == 'fly_fallback')
                   else self.route_via(choice.teleport, stop.position, height=height, radius=radius))
            return choice.teleport, via
        if pocket_ent is not None:
            pts = (list(choice.path.points)
                   if choice.path is not None and (aim_h is not None or choice.path.reason == 'fly_fallback')
                   else [aim_pos])
            if not pts or math.dist(pts[-1], aim_pos) > 1.8:
                pts.append(aim_pos)
            return teleport, pts
        if choice.path is not None and (height is not None or choice.path.reason == 'fly_fallback'):
            return teleport, list(choice.path.points[:-1])
        return teleport, None

    def route_via(self, teleport, position, height=None, radius=None):
        """
        Returns:
            list: Via points from the landing of a teleport to a position: the roads where cheaper, the detours of
                the walk grid
        """
        walk = self.nav_walk(teleport.arrival_plane)
        if height is not None and walk is not None:
            pocket_ent = self.world_pocket_entrance(teleport.arrival_plane, position, height)
            if pocket_ent is not None:
                ent_xy, ent_y = pocket_ent
                found_ent = walk.plan(
                    teleport.landing,
                    ent_xy,
                    radius=min(radius or 2.0, 2.0),
                    heights=((getattr(teleport, 'landing_height', 0.) or None), ent_y),
                )
                if found_ent.ok:
                    pts = list(found_ent.points)
                    if not pts or math.dist(pts[-1], ent_xy) > 1.8:
                        pts.append(ent_xy)
                    return pts
            found = walk.plan(teleport.landing, position, radius=radius or 0.,
                              heights=((getattr(teleport, 'landing_height', 0.) or None), height))
            return list(found.points[:-1]) if found.ok else []
        roads = load_roads(teleport.arrival_plane) if walk is not None else None
        return route_points(walk, roads, teleport.landing, position).points[:-1]

    def route_restart(self, teleport, stop):
        """
        Teleport to the landing of the leg again.

        Returns:
            list: Via points from the landing to the stop, [] if the teleport failed (walk from where it stands)
        """
        logger.info(f'Stuck before, teleport to {teleport.cn} again')
        if not self.teleport(teleport):
            return []
        self.map_init(teleport.arrival_plane, teleport.landing)
        height = (stop.target.height or None) if stop.target is not None else None
        if height is not None:
            height = self.world_walk_floor_height(teleport.arrival_plane, stop.position, height)
        radius = self.route_radius(self.route_threshold(stop))
        return self.route_via(teleport, stop.position, height=height, radius=radius)

    def route_reteleport(self, teleport, stop):
        """
        The position is lost and the big map did not find it: teleport to the landing of the leg again and walk
        to the stop from there.

        Returns:
            str: Result of the walk, 'lost' if the teleport failed too
        """
        logger.warning(f'Position lost, teleport to {teleport.cn} again')
        if not self.teleport(teleport):
            return 'lost'
        self.map_init(teleport.arrival_plane, teleport.landing)
        height = (stop.target.height or None) if stop.target is not None else None
        if height is not None:
            height = self.world_walk_floor_height(teleport.arrival_plane, stop.position, height)
        radius = self.route_radius(self.route_threshold(stop))
        return self.route_walk(self.route_via(teleport, stop.position, height=height, radius=radius), stop)

    """
    Interruptions, extension points
    """

    def world_interrupts(self):
        """
        What stops a walk, checked on every frame (expected_end of its waypoints): the check that fires stops it,
        its handler runs, the walk goes on.

        Returns:
            list[tuple[callable, callable]]: (check() -> bool, handler() -> bool if handled)
        """
        return [(self.is_world_combat, self.handle_world_combat), (self.is_world_dead, self.handle_world_dead)]

    def world_hud_interrupts(self):
        """
        The same, checked only on the world HUD (MapControl.nav_interrupts): the checks that read the HUD, e.g. the
        chest indicator (ChestOpen)

        Returns:
            list[tuple[callable, callable]]:
        """
        return []

    def nav_interrupts(self):
        return super().nav_interrupts() + [check for check, _ in self.world_hud_interrupts()]

    def is_world_combat(self):
        """
        Returns:
            bool: If a fight started in the field, overridden by field combat
        """
        return False

    def handle_world_combat(self):
        """
        Fight until the world HUD is back, overridden by field combat

        Returns:
            bool: If handled
        """
        return False

    def is_world_dead(self):
        """
        Returns:
            bool: If the character fell and waits to be revived
        """
        from assets.combat.finish.asset import DEFEAT_CHECK, DEFEAT_REVIVE
        return self.appear(DEFEAT_CHECK) and self.appear(DEFEAT_REVIVE)

    def handle_world_dead(self, skip_first_screenshot=True):
        """
        Revive, the route then goes on from where the character stands

        Returns:
            bool: If handled
        """
        if not self.is_world_dead():
            return False
        logger.warning('World team wiped, reviving at nearest node')
        for _ in self.loop(skip_first=skip_first_screenshot):
            if self.is_in_main():
                break
            if self.handle_world_revive():
                continue
            if self.ui_additional():
                continue
        self.world_relocate()
        return True

    def handle_world_stuck(self, stop):
        """
        The walk made no progress to a stop (a wall, a cliff, a closed passage).

        Returns:
            str: 'failed' to give the stop up, the route goes on to the next one
        """
        logger.warning(f'Stuck on the way to {stop}')
        return FAILED
