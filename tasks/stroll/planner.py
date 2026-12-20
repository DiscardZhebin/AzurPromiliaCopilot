"""
The route of 全图逛街 (Stroll) over one map: a disc of radius R carried over all the ground the account can reach, in
as little time as the walk allows.

集中 scans R = 100 m around the character (game.SCAN_RANGE) and can be used again at once, walking or riding (live
12-04: two scans 2 s apart while riding both swept the scene): the walk uses it every SCAN_STEP metres, so a lane
sweeps a band of half-width sqrt(R^2 - (SCAN_STEP / 2)^2) on both sides (98.9 m). Without 集中 the disc is carried as
it is (R).

1. Lanes, region by region: parallel lines along the long axis of the region's ground (its principal axis), 2R *
   SPACING apart, a point every SWEEP_STEP metres, each snapped to walkable ground (the parts of the account's
   landings, outside the fog).
2. The way between two points of a lane is the navigation mesh's: lanes bend to the mesh. Where it is a long detour
   (a lake, a cliff between them) or there is none, the lane is cut into two legs.
3. A leg whose cells the other legs (or earlier runs) already sweep is dropped, the most redundant first.
4. What the legs still miss gets spots: the walkable cell whose disc covers most of the rest, again and again.
5. Order: from the nearest end of a leg (a leg can be walked either way, unless it takes a one-way link); before a
   leg the character rides on from the end of the leg before or teleports to the landing from which the leg's start
   is quickest, whichever is sooner (TELEPORT_SECONDS against riding at PLAN_SPEED).
6. Relocate whole legs if the reconnected mesh route is faster and loses no planned coverage.

Coverage is counted on the legs' own polylines, not on the ways between them (the walk plans those anew when it gets
there; a run counts its own track and scans). Ground farther than R from every walkable cell is listed with why
(ground.py Gap).

    plan = plan_stroll(100000, teleports=activated, radius=100., scan=True)
    print(plan.summary())
"""
import math
import time
from dataclasses import dataclass, field, replace
from typing import List

import cv2
import numpy as np

from tasks.map.keywords import MapPlane, Teleport
from tasks.map.route.navmesh import LinkPoint
from tasks.map.route.planner import cost_matrix
from tasks.map.route.walk import BLOCKED, WalkGrid
from tasks.stroll.ground import Gap, MISSED, STOP_CLASSES, STOP_CLASSES_FALLBACK, account_reach, map_ground

# Format of the plans (and of their cache): bump when the planning changes
PLANNER_VERSION = 4
# Lanes are planned this much closer than the radius allows: the walk passes 3 m off its points and is pushed aside
# by rocks and fights, a scan reaches 100 m in 3D (a slope takes some of it)
SPACING = 0.9
# A point of a lane every SWEEP_STEP metres; a lane starts and ends LANE_INSET metres inside its band
SWEEP_STEP = 40.
LANE_INSET = 30.
# 集中 is used every SCAN_STEP metres walked
SCAN_STEP = 30.
# A lane is cut where the way between two of its points is longer than DETOUR_FACTOR times the straight line plus
# DETOUR_EXTRA metres, or where no way is known
DETOUR_FACTOR = 2.
DETOUR_EXTRA = 40.
# The walk grid's A* (slow) is asked only for points this close when the mesh has no way: farther apart, the pair is a
# detour the lane is cut at anyway
GRID_FALLBACK_M = 80.
# Points of a lane closer than this to the point before are left out
MERGE_M = 8.
# Estimates: metres per second on the way (riding 7.8-8.1 m/s, less with its stalls and the turns), seconds of a
# teleport (15-28 s measured)
PLAN_SPEED = 5.
TELEPORT_SECONDS = 25.
# Spots are added while one sweeps at least GAP_MIN_AREA square metres the route misses
GAP_MIN_AREA = 64.


def effective_radius(radius, scan):
    """
    Returns:
        float: Metres a lane sweeps on each side: R carried along (集中 off), or the band the scans every SCAN_STEP
            metres leave (on)
    """
    if scan:
        return math.sqrt(max(radius * radius - (SCAN_STEP / 2) ** 2, 1.))
    return float(radius)


def _point(p):
    """A via point as stored: (x, z) or a LinkPoint"""
    if isinstance(p, LinkPoint):
        return p
    return float(p[0]), float(p[1])


def point_to_json(p):
    if isinstance(p, LinkPoint):
        return [round(p[0], 2), round(p[1], 2), p.kind, round(p.height, 2)]
    return [round(p[0], 2), round(p[1], 2)]


def point_from_json(row):
    if len(row) >= 4:
        return LinkPoint(float(row[0]), float(row[1]), row[2], float(row[3]))
    return float(row[0]), float(row[1])


def polyline_length(points, start=None):
    """Metres of the polyline start, *points"""
    out, here = 0., start
    for p in points:
        if here is not None:
            out += math.hypot(p[0] - here[0], p[1] - here[1])
        here = p
    return out


@dataclass
class StrollStop:
    # (x, z) metres the walk goes through
    position: tuple
    # Points walked through from the stop before (from the leg's origin for the first stop), LinkPoints kept; empty
    # for the first stop when the way to it is left to the walk
    via: list = field(default_factory=list)

    def to_json(self):
        out = {'p': point_to_json(self.position)}
        if self.via:
            out['via'] = [point_to_json(p) for p in self.via]
        return out

    @classmethod
    def from_json(cls, data):
        return cls(position=tuple(point_from_json(data['p'])), via=[point_from_json(p) for p in data.get('via', [])])


@dataclass
class StrollLeg:
    stops: List[StrollStop]
    # MapRegion id the leg was planned for, 0 for a spot
    region: int = 0
    # Teleport id taken before the leg, 0 to walk on from where the leg before ended
    teleport: int = 0
    # 'lane' or 'spot'
    kind: str = 'lane'
    # Where the way to the first stop starts: the landing of the teleport or the end of the leg before, None if unknown
    origin: tuple = None

    @property
    def start(self):
        return self.stops[0].position

    @property
    def end(self):
        return self.stops[-1].position

    def polyline(self, approach=True):
        """
        Args:
            approach (bool): With the way from the origin to the first stop

        Returns:
            list[tuple]: Points walked, in order
        """
        out = []
        if approach and self.origin is not None:
            out.append((self.origin[0], self.origin[1]))
        for k, stop in enumerate(self.stops):
            if k or approach:
                out += [(p[0], p[1]) for p in stop.via]
            out.append((stop.position[0], stop.position[1]))
        return out

    def length(self, approach=True):
        """Metres walked, an approach without a planned way counted as the straight line"""
        return polyline_length(self.polyline(approach=approach))

    def to_json(self):
        out = {'stops': [s.to_json() for s in self.stops], 'kind': self.kind}
        if self.region:
            out['region'] = self.region
        if self.teleport:
            out['teleport'] = self.teleport
        if self.origin is not None:
            out['origin'] = point_to_json(self.origin)
        return out

    @classmethod
    def from_json(cls, data):
        origin = data.get('origin')
        return cls(stops=[StrollStop.from_json(s) for s in data['stops']], region=int(data.get('region', 0)),
                   teleport=int(data.get('teleport', 0)), kind=data.get('kind', 'lane'),
                   origin=tuple(point_from_json(origin)) if origin else None)

    def __str__(self):
        return (f'StrollLeg({self.kind}, {len(self.stops)} stops, {self.length(approach=False):.0f} m'
                f'{", teleport " + str(self.teleport) if self.teleport else ""})')

    __repr__ = __str__


@dataclass
class StrollPlan:
    plane: int
    # Radius of the disc, as set
    radius: float
    # 集中 is used on the way
    scan: bool
    legs: List[StrollLeg] = field(default_factory=list)
    # Identity of the inputs: planner, data, radius, mode, landings, fog
    key: str = ''
    # Square metres of ground, of walkable ground, of ground within the radius of walkable ground
    ground: float = 0.
    walkable: float = 0.
    coverable: float = 0.
    # Square metres of ground the plan sweeps, with what earlier runs swept
    swept: float = 0.
    # Patches not swept, ground.Gap
    gaps: list = field(default_factory=list)
    seconds_planning: float = 0.

    @property
    def share(self):
        """Part of the ground the plan sweeps"""
        return self.swept / self.ground if self.ground else 1.

    @property
    def coverable_share(self):
        """Part of the ground within reach that the plan sweeps"""
        return min(self.swept, self.coverable) / self.coverable if self.coverable else 1.

    @property
    def length(self):
        return sum(leg.length() for leg in self.legs)

    @property
    def teleports(self):
        return sum(1 for leg in self.legs if leg.teleport)

    @property
    def seconds(self):
        """Estimate of the time the route takes"""
        return self.length / PLAN_SPEED + self.teleports * TELEPORT_SECONDS

    def summary(self):
        reasons = {}
        for gap in self.gaps:
            reasons[gap.reason] = reasons.get(gap.reason, 0.) + gap.area
        return {
            'plane': self.plane, 'radius': self.radius, 'scan': self.scan, 'legs': len(self.legs),
            'spots': sum(1 for leg in self.legs if leg.kind == 'spot'), 'teleports': self.teleports,
            'metres': round(self.length), 'minutes': round(self.seconds / 60, 1),
            'ground_km2': round(self.ground / 1e6, 3), 'walkable_km2': round(self.walkable / 1e6, 3),
            'swept': round(self.share, 4), 'swept_of_coverable': round(self.coverable_share, 4),
            'gaps_m2': {k: round(v) for k, v in reasons.items()}, 'planning_seconds': round(self.seconds_planning, 1),
        }

    def to_json(self):
        return {
            'plane': self.plane, 'radius': self.radius, 'scan': int(self.scan), 'key': self.key,
            'legs': [leg.to_json() for leg in self.legs],
            'stats': {'ground': self.ground, 'walkable': self.walkable, 'coverable': self.coverable,
                      'swept': self.swept,
                      'gaps': [[g.reason, g.position[0], g.position[1], g.area, g.region] for g in self.gaps]},
        }

    @classmethod
    def from_json(cls, data):
        stats = data.get('stats', {})
        plan = cls(plane=int(data['plane']), radius=float(data['radius']), scan=bool(data['scan']),
                   legs=[StrollLeg.from_json(leg) for leg in data.get('legs', [])], key=data.get('key', ''),
                   ground=stats.get('ground', 0.), walkable=stats.get('walkable', 0.),
                   coverable=stats.get('coverable', 0.), swept=stats.get('swept', 0.))
        plan.gaps = [Gap(reason=g[0], position=(g[1], g[2]), area=g[3], region=g[4]) for g in stats.get('gaps', [])]
        return plan


def plan_key(plane, radius, scan, landings, fogged):
    """
    Identity of a plan: the planner, the data of the plane, the radius and mode, the account's landings and fog
    """
    from tasks.map.resource.resource import load_map
    try:
        data = load_map(plane).meta.get('data', '')
    except FileNotFoundError:
        data = ''
    walk = map_ground(plane).walk
    return '|'.join([
        f'v{PLANNER_VERSION}', str(MapPlane.find(plane).id), data, f'{walk.width}x{walk.height}',
        f'r{radius:g}', 'scan' if scan else 'sweep',
        'l' + ','.join(str(t.id) for t in sorted(landings, key=lambda t: t.id)),
        'f' + ','.join(str(r) for r in sorted(fogged)),
    ])


"""
Where stops can be, ways between them
"""


def mesh_parts(walk, landings):
    """
    Returns:
        np.ndarray | None: bool on the walk grid, cells over a triangle of the navigation mesh parts the landings are
            on (their player links included); None if the plane has no mesh
    """
    mesh = walk.mesh
    if mesh is None:
        return None
    parts = set()
    for teleport in landings:
        t = mesh.locate(teleport.landing)
        if t >= 0:
            parts.add(int(mesh.parts[t]))
    raster, lo, hi = mesh._locator()
    xs = walk.origin[0] + (np.arange(walk.width) + 0.5) * walk.cell
    zs = walk.origin[1] - (np.arange(walk.height) + 0.5) * walk.cell
    i = np.clip(((xs - lo[0]) // 1).astype(np.int64), 0, raster.shape[1] - 1)
    j = np.clip(((hi[1] - zs) // 1).astype(np.int64), 0, raster.shape[0] - 1)
    triangles = raster[j[:, None], i[None, :]]
    part = np.where(triangles >= 0, mesh.parts[np.maximum(triangles, 0)], -1)
    return np.isin(part, list(parts))


class StopIndex:
    """
    Where a stop can be: the nearest walkable cell of the walk grid to any point, within a distance. Dry cells on the
    parts of the navigation mesh the landings are on first (the mesh has ways between them), then any walkable cell
    """

    def __init__(self, ground, fine_walkable, landings=(), avoid=(), avoid_m=15.):
        """
        Args:
            ground (MapGround):
            fine_walkable (np.ndarray): bool on the walk grid
            landings (list[Teleport]):
            avoid: [(x, z)] where stops failed: no stop within `avoid_m` of them
            avoid_m (float):
        """
        walk = ground.walk
        self.walk = walk
        classes = walk.classes
        good = fine_walkable & np.isin(classes, STOP_CLASSES)
        fallback = fine_walkable & np.isin(classes, STOP_CLASSES + STOP_CLASSES_FALLBACK)
        mesh = mesh_parts(walk, landings)
        if mesh is not None:
            good &= mesh
        r = int(math.ceil(avoid_m / walk.cell))
        for x, z in avoid:
            i, j = walk.cell_of(x, z)
            j0, i0 = max(0, j - r), max(0, i - r)
            j1, i1 = min(good.shape[0], j + r + 1), min(good.shape[1], i + r + 1)
            if j0 >= j1 or i0 >= i1:
                continue
            yy, xx = np.ogrid[j0:j1, i0:i1]
            disc = (xx - i) ** 2 + (yy - j) ** 2 <= r * r
            good[j0:j1, i0:i1] &= ~disc
            fallback[j0:j1, i0:i1] &= ~disc
        self.good = self._index(good)
        self.fallback = self._index(fallback)

    @staticmethod
    def _index(mask):
        if not mask.any():
            return None
        dist, labels = cv2.distanceTransformWithLabels(
            np.where(mask, 0, 255).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        ys, xs = np.nonzero(mask)
        cells = np.zeros((labels.max() + 1, 2), np.int32)
        cells[labels[ys, xs]] = np.stack([xs, ys], axis=1)
        return dist, labels, cells

    def snap_cell(self, ground, i, j):
        """
        Returns:
            tuple[float, float] | None: A stop cell inside coverage cell (i, j), a dry one on the landings' mesh first,
                the one nearest to the cell's centre; None if it has none
        """
        f = ground.factor
        centre = ground.centre(i, j)
        for index in (self.good, self.fallback):
            if index is None:
                continue
            dist = index[0]
            block = dist[j * f:(j + 1) * f, i * f:(i + 1) * f]
            ys, xs = np.nonzero(block == 0)
            if not len(xs):
                continue
            points = [self.walk.centre(i * f + int(x), j * f + int(y)) for x, y in zip(xs, ys)]
            best = min(points, key=lambda p: math.dist(p, centre))
            return round(best[0], 2), round(best[1], 2)
        return None

    def snap(self, point, metres):
        """
        Returns:
            tuple[float, float] | None: Centre of the nearest stop cell within `metres`, a dry one on the landings'
                mesh if there is one
        """
        walk = self.walk
        i, j = walk.cell_of(*point)
        i, j = min(max(i, 0), walk.width - 1), min(max(j, 0), walk.height - 1)
        for index in (self.good, self.fallback):
            if index is None:
                continue
            dist, labels, cells = index
            if dist[j, i] * walk.cell > metres:
                continue
            ci, cj = cells[labels[j, i]]
            return tuple(round(v, 2) for v in walk.centre(int(ci), int(cj)))
        return None


def planning_walk(ground, fog, blocked=None):
    """
    Args:
        fog (np.ndarray): bool on the coverage grid, ground under fog: the walk has no position there
        blocked (np.ndarray): bool on the walk grid, more ground not to walk on (the footprints of gates)

    Returns:
        WalkGrid: The walk grid with that ground blocked
    """
    walk = ground.walk
    if not fog.any() and (blocked is None or not blocked.any()):
        return walk
    extra = ground.expand(fog)
    if blocked is not None:
        extra = extra | blocked
    classes = walk.classes.copy()
    classes[extra] = BLOCKED
    out = WalkGrid(classes, walk.cell, walk.origin, plane=walk.plane)
    out.walked = walk.walked.copy()
    # Ways of the mesh are checked against it: the mesh knows nothing of the fog and the gates
    out.extra = extra
    return out


def _crosses_blocked(walk, a, points):
    """If a way of the mesh touches the ground the planning grid blocks on top of the generated grid (fog, gates)"""
    extra = getattr(walk, 'extra', None)
    if extra is None:
        return False
    here = a
    for point in points:
        length = math.hypot(point[0] - here[0], point[1] - here[1])
        n = max(2, int(math.ceil(length / (walk.cell / 2))))
        t = np.linspace(0., 1., n)
        i = np.floor((here[0] + (point[0] - here[0]) * t - walk.origin[0]) / walk.cell).astype(np.int64)
        j = np.floor((walk.origin[1] - (here[1] + (point[1] - here[1]) * t)) / walk.cell).astype(np.int64)
        inside = (i >= 0) & (i < walk.width) & (j >= 0) & (j < walk.height)
        if extra[j[inside], i[inside]].any():
            return True
        here = point
    return False


def way(walk, a, b, grid_m=GRID_FALLBACK_M):
    """
    The way from a to b: the straight line where it is good, else the navigation mesh (any detour: lanes are cut at
    long ones, and the walk goes around the bushes and stones on it by itself), the walk grid's A* where the mesh has
    no way or crosses the fog or the gates of the planning grid, for points up to `grid_m` apart.

    Returns:
        list | None: Points from a to b ending at b (LinkPoints kept), None if no way is known
    """
    a = (float(a[0]), float(a[1]))
    b = (float(b[0]), float(b[1]))
    if walk.line(a, b).is_straight:
        return [b]
    mesh = walk.mesh
    points = mesh.path(a, b) if mesh is not None else None
    if points is not None and _crosses_blocked(walk, a, points):
        points = None
    if points is None:
        if math.dist(a, b) > grid_m:
            return None
        points = walk.path(a, b)
        if len(points) == 1 and walk.line(a, b).is_blocked and math.dist(a, b) > 6.:
            # The walk planner of main gives the straight line when it finds nothing
            return None
    points = [_point(p) for p in points or []]
    return points or None


def is_detour(points, a, b):
    """If a way from a to b is a long detour, or there is none"""
    return points is None or polyline_length(points, a) > DETOUR_FACTOR * math.dist(a, b) + DETOUR_EXTRA


"""
Lanes and legs
"""


def principal_axis(points):
    """
    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: Centre, unit vector of the long axis, unit vector across it
    """
    centre = points.mean(axis=0)
    if len(points) < 3:
        return centre, np.array([1., 0.]), np.array([0., 1.])
    values, vectors = np.linalg.eigh(np.cov((points - centre).T))
    axis = vectors[:, int(np.argmax(values))]
    axis = axis / np.linalg.norm(axis)
    return centre, axis, np.array([-axis[1], axis[0]])


def lane_points(ground, target, index, radius):
    """
    Lanes over the target cells of one region, along the region's long axis, 2 * radius * SPACING apart.

    Args:
        ground (MapGround):
        target (np.ndarray): bool, cells the lanes are for
        index (StopIndex):
        radius (float): Metres a lane sweeps on each side

    Returns:
        list[list[tuple]]: Points of each lane, in order along the axis, snapped to walkable cells
    """
    js, is_ = np.nonzero(target)
    if not len(js):
        return []
    points = ground.to_world(np.stack([is_ + 0.5, js + 0.5], axis=1))
    centre, axis, across = principal_axis(points)
    u = (points - centre) @ axis
    v = (points - centre) @ across
    spacing = 2 * radius * SPACING
    count = max(1, int(math.ceil((v.max() - v.min()) / spacing - 1e-6)))
    centres = (v.max() + v.min()) / 2 + (np.arange(count) - (count - 1) / 2) * spacing
    lanes = []
    for vk in centres:
        band = np.abs(v - vk) <= spacing / 2 + ground.cell
        if not band.any():
            continue
        u0, u1 = float(u[band].min()), float(u[band].max())
        inset = min(LANE_INSET, (u1 - u0) / 2)
        a, b = u0 + inset, u1 - inset
        n = max(1, int(math.ceil((b - a) / SWEEP_STEP)))
        lane = []
        for x in ([a + (b - a) * t / n for t in range(n + 1)] if b > a else [a]):
            world = centre + x * axis + vk * across
            snapped = index.snap((float(world[0]), float(world[1])), spacing / 2)
            if snapped is None:
                continue
            if lane and math.dist(lane[-1], snapped) < MERGE_M:
                continue
            lane.append(snapped)
        if lane:
            lanes.append(lane)
    return lanes


def build_legs(lanes, walk, region, kind='lane'):
    """
    Join the points of each lane by the ways of the mesh, cut where a way is a long detour or unknown.

    Returns:
        list[StrollLeg]:
    """
    legs = []
    for lane in lanes:
        stops = [StrollStop(position=lane[0])]
        for a, b in zip(lane, lane[1:]):
            points = way(walk, a, b)
            if is_detour(points, a, b):
                legs.append(StrollLeg(stops=stops, region=region, kind=kind))
                stops = [StrollStop(position=b)]
                continue
            stops.append(StrollStop(position=b, via=points[:-1]))
        legs.append(StrollLeg(stops=stops, region=region, kind=kind))
    return legs


def has_links(leg):
    """If the ways between the stops of a leg take links of the mesh (a drop is one way, a jump up is a drop down)"""
    return any(isinstance(p, LinkPoint) for stop in leg.stops[1:] for p in stop.via)


def reversed_leg(leg):
    """
    The leg walked the other way, the ways between its stops reversed: it sweeps the same cells. Legs with links are
    not reversed (Order.order_legs)
    """
    stops = leg.stops
    out = [StrollStop(position=stops[-1].position)]
    for k in range(len(stops) - 2, -1, -1):
        came, stop = stops[k + 1], stops[k]
        # came.via goes from stop to came, without both ends
        out.append(StrollStop(position=stop.position, via=list(came.via[::-1])))
    return StrollLeg(stops=out, region=leg.region, kind=leg.kind)


def leg_cover(ground, leg, radius):
    """
    Returns:
        Cover: Cells a leg's own polyline sweeps
    """
    return ground.window(polylines=[leg.polyline(approach=False)], radius=radius)


def route_cover(ground, legs, radius, approach=False):
    """
    Returns:
        np.ndarray: bool, cells the legs' polylines sweep. The ways between legs are left out unless asked for: the
            walk plans them anew when it gets there, a run's own track and scans count what it really swept
    """
    return ground.sweep([leg.polyline(approach=approach) for leg in legs], radius)


def drop_redundant(ground, items, swept):
    """
    Leave out what others cover: of `items` (Cover masks), the one with the fewest cells first whose cells are all
    covered by the others or by earlier runs, until none is left.

    Returns:
        list[bool]: Kept, for each item
    """
    useful = ground.ground & ~swept
    masks = [item.mask & item.of(useful) for item in items]
    count = np.zeros(ground.shape, np.int32)
    for item, mask in zip(items, masks):
        count[item.slices] += mask
    alive = [True] * len(items)
    sizes = [int(np.count_nonzero(mask)) for mask in masks]
    while 1:
        best = None
        for n, (item, mask) in enumerate(zip(items, masks)):
            if not alive[n]:
                continue
            if (mask & (item.of(count) == 1)).any():
                continue
            if best is None or sizes[n] < sizes[best]:
                best = n
        if best is None:
            break
        alive[best] = False
        count[items[best].slices] -= masks[best]
    return alive


def drop_legs(ground, legs, radius, swept):
    """Leave out legs whose cells other legs or earlier runs sweep"""
    alive = drop_redundant(ground, [leg_cover(ground, leg, radius) for leg in legs], swept)
    return [leg for leg, keep in zip(legs, alive) if keep]


def gap_points(ground, covered, coverable, walkable, index, radius):
    """
    Spots for what is not covered: the walkable cell whose disc covers most of the rest, again and again, until a spot
    gains less than GAP_MIN_AREA.

    Returns:
        list[tuple]: (x, z) of the spots, the best first
    """
    todo = coverable & ~covered
    min_cells = GAP_MIN_AREA / ground.cell_area
    candidates = walkable.copy()
    spots = []
    while todo.any():
        gain = ground.gain_map(todo, radius)
        gain[~candidates] = 0
        j, i = np.unravel_index(int(np.argmax(gain)), gain.shape)
        if gain[j, i] < min_cells:
            break
        # Within the cell itself: ground just within the radius of the cell is reached from there only
        point = index.snap_cell(ground, i, j)
        candidates[j, i] = False
        if point is None:
            continue
        disc = ground.window(points=[point], radius=radius)
        if not (disc.mask & disc.of(todo)).any():
            continue
        todo[disc.slices] &= ~disc.mask
        spots.append(point)
    return spots


"""
Order and teleports
"""


class Geodesic:
    """
    Walking distances over the account's walkable ground on a grid of GEODESIC_CELL metres: a wave grown from a point
    one cell per step (a cross and a square in turn, within about 8 % of the straight line on open ground) until it
    reaches everything it can. A cell is passable when a quarter of its walk grid cells are walkable.
    """
    CELL = 8.
    SHARE = 0.25

    def __init__(self, walk, fine_walkable):
        f = max(1, int(round(self.CELL / walk.cell)))
        self.cell = walk.cell * f
        self.origin = walk.origin
        height, width = -(-walk.height // f), -(-walk.width // f)
        padded = np.zeros((height * f, width * f), np.float32)
        padded[:walk.height, :walk.width] = fine_walkable
        self.passable = (padded.reshape(height, f, width, f).mean(axis=(1, 3)) >= self.SHARE).astype(np.uint8)
        self.shape = (height, width)
        self._fields = {}
        self._cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        self._square = np.ones((3, 3), np.uint8)

    def cell_of(self, point):
        i = int((point[0] - self.origin[0]) // self.cell)
        j = int((self.origin[1] - point[1]) // self.cell)
        return min(max(i, 0), self.shape[1] - 1), min(max(j, 0), self.shape[0] - 1)

    def _seed(self, point):
        """The passable cell of a point, or the nearest one within 3 cells; None if none"""
        i, j = self.cell_of(point)
        if self.passable[j, i]:
            return i, j
        r = 3
        window = self.passable[max(0, j - r):j + r + 1, max(0, i - r):i + r + 1]
        ys, xs = np.nonzero(window)
        if not len(xs):
            return None
        k = int(np.argmin((xs + max(0, i - r) - i) ** 2 + (ys + max(0, j - r) - j) ** 2))
        return int(xs[k] + max(0, i - r)), int(ys[k] + max(0, j - r))

    def field(self, point):
        """
        Returns:
            np.ndarray: float32 metres from the point to every cell, inf where the wave does not get
        """
        key = (round(point[0]), round(point[1]))
        if key in self._fields:
            return self._fields[key]
        out = np.full(self.shape, np.inf, np.float32)
        seed = self._seed(point)
        if seed is not None:
            reached = np.zeros(self.shape, np.uint8)
            reached[seed[1], seed[0]] = 1
            out[seed[1], seed[0]] = 0.
            step = 0
            while 1:
                step += 1
                grown = cv2.dilate(reached, self._cross if step % 2 else self._square) & self.passable
                new = (grown > reached)
                if not new.any():
                    break
                out[new] = step * self.cell
                reached = grown
        self._fields[key] = out
        return out

    def distances(self, starts, ends):
        """
        Returns:
            np.ndarray: (len(starts), len(ends)) metres, inf where no way is known
        """
        cells = [self.cell_of(e) for e in ends]
        jj = np.array([c[1] for c in cells], np.int64)
        ii = np.array([c[0] for c in cells], np.int64)
        return np.stack([self.field(s)[jj, ii] for s in starts]) if len(starts) else np.zeros((0, len(ends)))


class Order:
    """
    Transitions between legs: walk on, or teleport to the quickest landing, by estimated seconds: walking distances of
    the Geodesic where it has them, the walk grid's line costs otherwise
    """

    def __init__(self, walk, landings, geodesic=None):
        self.walk = walk
        self.landings = landings
        self.geodesic = geodesic
        self._landing_points = np.array([t.landing for t in landings], np.float64).reshape(-1, 2)

    def walk_seconds(self, starts, ends):
        """
        Returns:
            np.ndarray: (len(starts), len(ends)) seconds on the way
        """
        starts = np.asarray(starts, np.float64).reshape(-1, 2)
        ends = np.asarray(ends, np.float64).reshape(-1, 2)
        lines = cost_matrix(starts, ends, self.walk)
        if self.geodesic is None or not len(starts) or not len(ends):
            return lines / PLAN_SPEED
        geodesic = self.geodesic.distances(starts, ends)
        # The wave is coarse: never less than the line on the walk grid
        return np.where(np.isfinite(geodesic), np.maximum(geodesic, lines), lines * DETOUR_FACTOR) / PLAN_SPEED

    def teleport_seconds(self, ends):
        """
        Returns:
            tuple[np.ndarray, np.ndarray]: Seconds of the best teleport to each end and the index of its landing
        """
        ends = np.asarray(ends, np.float64).reshape(-1, 2)
        if not len(self.landings):
            return np.full(len(ends), np.inf), np.zeros(len(ends), np.int64)
        d = self.walk_seconds(self._landing_points, ends)
        best = np.argmin(d, axis=0)
        return TELEPORT_SECONDS + d[best, np.arange(len(ends))], best

    def transition(self, a, b):
        """
        Returns:
            tuple[float, int]: Seconds from a to b and the landing index to teleport to, -1 to walk
        """
        walking = float(self.walk_seconds(np.array([a], np.float64), np.array([b], np.float64))[0, 0]) \
            if a is not None else math.inf
        tele, landing = self.teleport_seconds([b])
        if tele[0] < walking:
            return float(tele[0]), int(landing[0])
        return walking, -1

    def order_legs(self, legs, start=None):
        """
        Greedy: from where it stands (or a landing), the leg whose nearer end is quickest to get to, walking or by
        teleport; a leg can be walked either way, unless it takes links.

        Returns:
            list[tuple[int, bool]]: (leg index, reversed) in order
        """
        n = len(legs)
        if not n:
            return []
        # Ends: 2k is the start of leg k, 2k + 1 its end
        ends = np.array([p for leg in legs for p in (leg.start, leg.end)], np.float64)
        walk = self.walk_seconds(ends, ends)
        tele, _ = self.teleport_seconds(ends)
        from_start = self.walk_seconds(np.array([start], np.float64), ends)[0] if start is not None \
            else np.full(2 * n, np.inf)
        left = np.ones(n, bool)
        # A leg with links is walked as planned only
        oneway = np.zeros(2 * n, bool)
        oneway[1::2] = [has_links(leg) for leg in legs]
        out = []
        here = None
        while left.any():
            walking = from_start if here is None else walk[here]
            cost = np.minimum(walking, tele)
            cost[np.repeat(~left, 2) | oneway] = np.inf
            e = int(np.argmin(cost))
            k, rev = e // 2, bool(e % 2)
            out.append((k, rev))
            left[k] = False
            # The other end of the leg is where it ends
            here = e - 1 if rev else e + 1
        return out


def sequence(legs, order, start=None):
    """
    Returns:
        list[StrollLeg]: Legs in the order of Order.order_legs(), reversed where walked the other way
    """
    return [reversed_leg(legs[k]) if rev else legs[k] for k, rev in order.order_legs(legs, start=start)]


def choose_teleports(legs, order, landings, start=None):
    """Teleport before a leg where that is sooner than walking on from the leg before"""
    here = start
    for leg in legs:
        _, k = order.transition(here, leg.start)
        leg.teleport = landings[k].id if k >= 0 else 0
        here = leg.end
    return legs


def connect(legs, order, walk, landings, start=None):
    """
    The ways to the legs in order: walking on from the end of the leg before (or from `start`), or from the landing of
    the leg's teleport. Walking on is kept only while its way is quicker than the quickest teleport (the order chose
    on estimates, a real way may go round a cliff); a leg no landing has a way to is left out.

    Returns:
        list[StrollLeg]: The legs kept, with the origin, the teleport and the via of the first stop set
    """
    out = []
    here = start
    landing_points = np.array([t.landing for t in landings], np.float64).reshape(-1, 2)
    for leg in legs:
        teleports = []
        if landings:
            seconds = order.walk_seconds(landing_points, np.array([leg.start], np.float64))[:, 0]
            teleports = [landings[k] for k in np.argsort(seconds)]
            best = TELEPORT_SECONDS + float(seconds.min())
        else:
            best = math.inf
        candidates = []
        if here is not None and not leg.teleport:
            points = [leg.start] if math.dist(here, leg.start) <= 1. else way(walk, here, leg.start, grid_m=math.inf)
            if points is not None and polyline_length(points, here) / PLAN_SPEED <= best:
                candidates.append((None, points))
        if leg.teleport:
            teleports = [Teleport.instances[leg.teleport]] + [t for t in teleports if t.id != leg.teleport]
        for teleport in teleports:
            if candidates:
                break
            a = teleport.landing
            points = [leg.start] if math.dist(a, leg.start) <= 1. else way(walk, a, leg.start, grid_m=math.inf)
            if points is not None:
                candidates.append((teleport, points))
        if not candidates and here is not None:
            # No landing has a way there: walking on, however long
            points = way(walk, here, leg.start, grid_m=math.inf)
            if points is not None:
                candidates.append((None, points))
        if not candidates:
            continue
        teleport, points = candidates[0]
        leg.teleport = 0 if teleport is None else teleport.id
        a = here if teleport is None else teleport.landing
        leg.origin = (float(a[0]), float(a[1]))
        leg.stops[0].via = points[:-1]
        out.append(leg)
        here = leg.end
    return out


def improve_connections(legs, order, walk, landings, start=None):
    """Move whole legs to cheaper gaps in the greedy tour. Never alter a sweep or reverse a link.

    The last leg needs no return trip. The extra row/column is the start/finish sentinel.
    Reconnect on the mesh before accepting: the cost matrix alone can underestimate a cliff.
    """
    n = len(legs)
    if n < 3:
        return legs
    # Entries 2k and 2k+1 walk leg k forward and backward respectively.
    ends = np.array([p for leg in legs for p in (leg.start, leg.end)])
    tele, _ = order.teleport_seconds(ends)
    sentinel = 2 * n
    cost = np.zeros((sentinel + 1, sentinel + 1))
    cost[:-1, :-1] = np.minimum(order.walk_seconds(ends[np.arange(sentinel) ^ 1], ends), tele)
    cost[-1, :-1] = tele if start is None else np.minimum(order.walk_seconds([start], ends)[0], tele)
    tour = list(range(0, sentinel, 2))
    for _ in range(5):
        changed = False
        for entry in tour.copy():
            old = tour.index(entry)
            tour.pop(old)
            prev, following = [sentinel] + tour, tour + [sentinel]
            removed = cost[prev, following]
            delta = cost[prev, entry] + cost[entry, following] - removed
            best, best_pos = entry, old
            score = delta[old] - 0.5
            leg = legs[entry // 2]
            options = [entry] if leg.start == leg.end or has_links(leg) else [entry, entry ^ 1]
            for k in options:
                extra = cost[prev, k] + cost[k, following] - removed
                pos = int(extra.argmin())
                if extra[pos] < score:
                    best, best_pos, score = k, pos, extra[pos]
            tour.insert(best_pos, best)
            changed |= best != entry or best_pos != old
        if not changed:
            break
    # Only reconnect changed approaches; keep the baseline intact as a fallback.
    trial = []
    here = start
    for entry in tour:
        k = entry // 2
        leg = legs[k]
        original = legs[k - 1].end if k else start
        if entry % 2 or here != original:
            candidate = reversed_leg(leg) if entry % 2 else replace(
                leg, stops=[replace(leg.stops[0], via=[]), *leg.stops[1:]], teleport=0, origin=None)
            choose_teleports([candidate], order, landings, start=here)
            if not connect([candidate], order, walk, landings, start=here):
                return legs
            leg = candidate
        trial.append(leg)
        here = leg.end

    def seconds(route):
        return sum(leg.length() / PLAN_SPEED + (TELEPORT_SECONDS if leg.teleport else 0) for leg in route)

    return trial if seconds(trial) < seconds(legs) else legs


def plan_stroll(plane, teleports, radius=100., scan=True, swept=None, avoid=(), start=None):
    """
    Args:
        plane: MapPlane keyword or id
        teleports (iterable[Teleport]): Teleports the account has activated (any plane, the ones landing here used)
        radius (float): Metres of the disc
        scan (bool): 集中 on: used every SCAN_STEP metres; off: the disc is carried along the path
        swept (np.ndarray): bool on the coverage grid, swept by earlier runs
        avoid: [(x, z)] where stops failed, no new point near them
        start (tuple): (x, z) where the character is on this plane, None to begin with a teleport

    Returns:
        StrollPlan:
    """
    started = time.time()
    plane = MapPlane.find(plane)
    ground = map_ground(plane)
    reach = account_reach(plane, teleports)
    landings, fogged, fine, walkable = reach.landings, reach.fogged, reach.fine, reach.walkable
    plan = StrollPlan(plane=plane.id, radius=float(radius), scan=bool(scan),
                      key=plan_key(plane, radius, scan, landings, fogged))
    sweep = effective_radius(radius, scan)
    coverable = ground.ground & ground.within(walkable, sweep)
    swept = np.zeros(ground.shape, bool) if swept is None else swept
    plan.ground = ground.area(ground.ground)
    plan.walkable = ground.area(walkable & ground.ground)
    plan.coverable = ground.area(coverable)

    legs = []
    if walkable.any():
        walk = planning_walk(ground, ground.fog(fogged), reach.blocked)
        index = StopIndex(ground, fine, landings=landings, avoid=avoid)
        order = Order(walk, landings, geodesic=Geodesic(walk, fine))
        todo = coverable & ~swept
        for region in np.unique(ground.region[walkable]):
            lanes = lane_points(ground, todo & (ground.region == region), index, sweep)
            legs += build_legs(lanes, walk, int(region))
        legs = drop_legs(ground, legs, sweep, swept)
        covered = route_cover(ground, legs, sweep) | swept
        legs += [StrollLeg(stops=[StrollStop(position=p)], kind='spot')
                 for p in gap_points(ground, covered, coverable, walkable, index, sweep)]
        legs = sequence(legs, order, start=start)
        legs = choose_teleports(legs, order, landings, start=start)
        legs = connect(legs, order, walk, landings, start=start)
        trial = improve_connections(legs, order, walk, landings, start=start)
        # Reversed raster lines can round differently. No planned cell may be sacrificed for speed.
        if trial is not legs and not (route_cover(ground, legs, sweep) & ~route_cover(ground, trial, sweep)).any():
            legs = trial
    plan.legs = legs
    covered = route_cover(ground, legs, sweep) | swept
    plan.swept = ground.area(covered & ground.ground)
    plan.gaps = ground.gaps(covered, walkable, fogged, sweep, gated=reach.gated)
    plan.seconds_planning = time.time() - started
    return plan


def missed(plan):
    """Square metres the plan could sweep and does not"""
    return sum(g.area for g in plan.gaps if g.reason == MISSED)
