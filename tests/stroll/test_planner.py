"""
Coverage proofs of the stroll planner on the data maps (新芽山谷, 弗利斯城邦, 夏露露村): every cell counted as swept is
within the radius of the route by exact geometry, the ground within reach is swept, what is not is listed with why.
"""
import math

import numpy as np
import pytest
from shapely.geometry import LineString, MultiLineString, Point

from tasks.map.keywords import Teleport
from tasks.map.route.navmesh import LinkPoint
from tasks.map.keywords import WorldGate
from tasks.stroll.ground import (
    FOG, GATED, MISSED, NO_LANDING, account_reach, fogged_regions, gate_name, map_ground, nogo_gates, plane_landings,
    region_gate, star_nodes)
from tasks.stroll.planner import (
    GAP_MIN_AREA, SCAN_STEP, StrollLeg, StrollPlan, StrollStop, effective_radius, plan_key, plan_stroll,
    principal_axis, route_cover)

ALL = [t for t in Teleport.instances.values() if t.landing and not t.is_gate]
# An account that has activated 3 of the 5 regions of 新芽山谷 (狼嚎平原, 倚风林地, 缘岩山地) and a few simple nodes
ACCOUNT = [t for t in ALL if t.id not in {1000003, 1000005, 1000014, 1000015, 1000016, 1000017, 100101}]


@pytest.fixture(scope='module')
def plans():
    cache = {}

    def get(plane, teleports='all', scan=True, radius=100.):
        key = (plane, teleports, scan, radius)
        if key not in cache:
            cache[key] = plan_stroll(plane, ALL if teleports == 'all' else ACCOUNT, radius=radius, scan=scan)
        return cache[key]

    return get


def route_geometry(plan):
    lines = [leg.polyline(approach=False) for leg in plan.legs]
    parts = [LineString(line) if len(line) > 1 else Point(line[0]).buffer(1e-6).exterior for line in lines]
    return MultiLineString([p if isinstance(p, LineString) else LineString(p.coords) for p in parts])


@pytest.mark.parametrize('plane', [100000, 101000, 200000])
def test_coverage_all_landings(plans, plane):
    plan = plans(plane)
    summary = plan.summary()
    # Everything within reach is swept, up to slivers below the size of a spot
    assert plan.coverable_share >= (1. if plane == 200000 else 0.9995), summary
    missed = [g for g in plan.gaps if g.reason == MISSED]
    assert all(g.area < 4 * GAP_MIN_AREA for g in missed), missed
    # Nothing is under fog with every 星脉节点 activated
    assert not [g for g in plan.gaps if g.reason == FOG]
    assert plan.legs


def test_coverage_exact(plans):
    """Every cell the raster counts as swept has its centre within the radius of a leg, by exact geometry"""
    plan = plans(100000)
    ground = map_ground(100000)
    radius = effective_radius(plan.radius, plan.scan)
    swept = route_cover(ground, plan.legs, radius) & ground.ground
    js, is_ = np.nonzero(swept)
    rng = np.random.default_rng(1)
    pick = rng.choice(len(js), size=min(3000, len(js)), replace=False)
    geometry = route_geometry(plan)
    worst = max(geometry.distance(Point(*ground.centre(int(is_[k]), int(js[k])))) for k in pick)
    assert worst <= radius, worst


def test_unreachable_listed(plans):
    """Ground farther than the radius from every walkable cell is listed, not counted"""
    plan = plans(100000)
    ground = map_ground(100000)
    no_landing = [g for g in plan.gaps if g.reason == NO_LANDING]
    assert no_landing
    walkable = ground.walkable([t.landing for t in plane_landings(100000, ALL)])
    radius = effective_radius(plan.radius, plan.scan)
    for gap in no_landing:
        i, j = ground.cell_of(*gap.position)
        assert not ground.within(walkable, radius)[j, i]
    assert abs(plan.ground - plan.swept - sum(g.area for g in plan.gaps)) < 1.


def test_fog(plans):
    plan = plans(100000, teleports='account')
    ground = map_ground(100000)
    fogged = fogged_regions(100000, ACCOUNT)
    assert fogged == {100002, 100005}
    assert plan.coverable_share >= 0.999, plan.summary()
    fog = ground.fog(fogged)
    # The route stays out of the fog: the minimap has no fix there
    for leg in plan.legs:
        for x, z in leg.polyline(approach=False):
            i, j = ground.cell_of(x, z)
            assert not fog[j, i], (leg, (x, z))
    fog_area = sum(g.area for g in plan.gaps if g.reason == FOG)
    # Most of the two regions' ground waits for their 星脉节点, the border is swept from outside
    assert fog_area > 0.6e6
    assert ground.area(fog & ground.ground) > fog_area


def test_no_landing():
    """A map with no activated landing has nothing to walk, all of it waits"""
    plan = plan_stroll(101000, [t for t in ALL if t.arrival_plane_id != 101000])
    assert not plan.legs
    assert plan.swept == 0.
    assert {g.reason for g in plan.gaps} <= {FOG, NO_LANDING}


def test_sweep_mode(plans):
    plan = plans(100000, scan=False)
    # Slivers along the edges of the poison boxes are left below the size of a spot
    assert plan.coverable_share >= 0.999, plan.summary()
    assert effective_radius(100., False) == 100.
    # 集中 every SCAN_STEP metres leaves a band a little narrower than the radius
    assert effective_radius(100., True) == pytest.approx(math.sqrt(100 ** 2 - (SCAN_STEP / 2) ** 2))


def test_resume(plans):
    """What earlier runs swept is not walked again: the plan for the rest is shorter and sweeps the rest"""
    plan = plans(200000)
    ground = map_ground(200000)
    radius = effective_radius(plan.radius, plan.scan)
    half = plan.legs[:len(plan.legs) // 2]
    swept = route_cover(ground, half, radius)
    rest = plan_stroll(200000, ALL, radius=100., scan=True, swept=swept)
    assert rest.length < plan.length
    assert rest.coverable_share == 1.


def test_avoid(plans):
    plan = plans(200000)
    point = plan.legs[0].stops[0].position
    again = plan_stroll(200000, ALL, radius=100., scan=True, avoid=[point])
    for leg in again.legs:
        for stop in leg.stops:
            assert math.dist(stop.position, point) > 14., stop


def test_teleports_where_quicker(plans):
    plan = plans(100000)
    # The first leg starts with a teleport (no start given), the others teleport only to a landing of the account
    assert plan.legs[0].teleport
    landings = {t.id for t in plane_landings(100000, ALL)}
    assert all(leg.teleport in landings for leg in plan.legs if leg.teleport)
    for leg in plan.legs:
        if leg.teleport:
            assert leg.origin == pytest.approx(Teleport.instances[leg.teleport].landing)


def test_json(plans):
    plan = plans(200000)
    data = plan.to_json()
    again = StrollPlan.from_json(data)
    assert again.to_json() == data
    leg = StrollLeg(stops=[StrollStop(position=(1., 2.)),
                           StrollStop(position=(5., 6.), via=[LinkPoint(3., 4., 'drop', -2.5)])])
    back = StrollLeg.from_json(leg.to_json())
    link = back.stops[1].via[0]
    assert isinstance(link, LinkPoint) and link.kind == 'drop' and link.height == -2.5


def test_plan_key():
    landings = plane_landings(100000, ACCOUNT)
    fogged = fogged_regions(100000, ACCOUNT)
    key = plan_key(100000, 100., True, landings, fogged)
    assert key == plan_key(100000, 100., True, list(reversed(landings)), fogged)
    assert key != plan_key(100000, 80., True, landings, fogged)
    assert key != plan_key(100000, 100., False, landings, fogged)
    assert key != plan_key(100000, 100., True, landings[1:], fogged)
    assert key != plan_key(100000, 100., True, landings, fogged | {100001})


def test_star_nodes():
    nodes = star_nodes(100000)
    assert {r: t.cn for r, t in nodes.items()} == {
        100004: '狼嚎平原·星脉节点', 100001: '倚风林地·星脉节点', 100002: '雾叶密林·星脉节点',
        100003: '缘岩山地·星脉节点', 100005: '迹影崖谷·星脉节点'}
    # The node of 新芽山谷 that leads to 弗利斯城邦 opens no fog
    assert all(t.id != 1000101 for t in nodes.values())


def test_principal_axis():
    rng = np.random.default_rng(0)
    points = np.stack([rng.uniform(-500, 500, 2000), rng.uniform(-50, 50, 2000)], axis=1)
    angle = math.radians(30)
    rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    _, axis, across = principal_axis(points @ rotation.T)
    assert abs(abs(axis @ np.array([math.cos(angle), math.sin(angle)])) - 1) < 1e-3
    assert abs(axis @ across) < 1e-9


def test_gates(plans):
    """
    The poison boxes of 迹影崖谷 (buff 4001, until 圣树的职责 node 11) and the box walls are not walked: no point or way
    of the route inside them; their inside farther than the radius from outside is listed as gated
    """
    gates = {g.id for g in nogo_gates(100000)}
    assert {1800010, 1800017} <= gates
    plan = plans(100000)
    for leg in plan.legs:
        for x, z in leg.polyline(approach=True):
            for gate in (WorldGate.instances[k] for k in gates):
                assert not gate.covers(x, z), (gate, leg, (x, z))
    assert [g for g in plan.gaps if g.reason == GATED]
    # The walkable ground of the account leaves the boxes out
    reach = account_reach(100000, ALL)
    ground = map_ground(100000)
    for gate in (WorldGate.instances[k] for k in gates):
        inside = ground.fine_polygons([gate.footprint])
        assert inside.any() and not (inside & reach.fine).any()


def test_border_box_is_no_gate(plans):
    # 1400023 encloses the playable ground of 弗利斯城邦, it closes what is outside: not a no-go footprint
    assert 1400023 not in {g.id for g in nogo_gates(101000)}
    assert plans(101000).coverable_share >= 0.9995


def test_gate_names():
    assert gate_name(region_gate(100005)) == '歧路分途 node 4 (离开璐璐卡家)'
    assert gate_name(WorldGate.instances[1800010]) == '圣树的职责 node 11 (放置第三枚圣楔)'
    assert gate_name(WorldGate.instances[1001409]) == 'nothing'
    assert region_gate(100001) is None


def test_playable():
    """The ground is what the permanent walls leave: the raster of their loops agrees with in_playable"""
    from tasks.map.keywords.classes import in_playable
    rng = np.random.default_rng(0)
    for plane in (100000, 101000):
        ground = map_ground(plane)
        walk = ground.walk
        playable = ground.fine_playable()
        js, is_ = rng.integers(0, walk.height, 2000), rng.integers(0, walk.width, 2000)
        agree = sum(bool(playable[j, i]) == in_playable(plane, *walk.centre(int(i), int(j))) for i, j in zip(is_, js))
        assert agree >= 1990, (plane, agree)
        assert not (ground.fine_ground & ~playable).any()
    # The crystal ring at the centre of 新芽山谷 is no ground; 终战之痕's node and landing (inside the border) are
    ground = map_ground(100000)
    i, j = ground.cell_of(11., -44.)
    assert not ground.ground[j, i]
    node = Teleport.instances[1010005]
    ground = map_ground(101000)
    for x, z in (node.position, node.landing):
        i, j = ground.walk.cell_of(x, z)
        assert ground.fine_playable()[j, i]


def test_valley_connections_preserve_greedy_coverage(plans, monkeypatch):
    """Same twelve landings, 100 m passive sweep as the 12-13 run, against the old greedy tour."""
    import tasks.stroll.planner as planner

    improved = plans(100000, scan=False)
    monkeypatch.setattr(planner, 'improve_connections', lambda legs, *a, **kw: legs)
    greedy = plan_stroll(100000, ALL, scan=False)
    ground = map_ground(100000)
    assert len(improved.legs) == len(greedy.legs)
    assert improved.seconds <= greedy.seconds
    assert not (route_cover(ground, greedy.legs, 100.) & ~route_cover(ground, improved.legs, 100.)).any()
