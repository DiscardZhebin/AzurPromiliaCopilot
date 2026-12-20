import numpy as np
import pytest
from alasio.testing.screenshot_device import ScreenshotDevice

from module.config.config import Config
from tasks.combat.field import FieldCombat
from tasks.combat.world_fight import WorldFight, WorldFightOver, elite_boss, elite_options
from tasks.map.route.record import RouteRecord
from tasks.map.world.teleports import TeleportRecord
from tasks.map.world.world import DONE, FAILED, RouteRun, World
from module.config.config_file import ConfigFile


class TestWorldFight:
    def test_elites(self):
        names = {b.name: b.cn for b in elite_options()}
        assert names['WorldBoss_1001017'] == '钻山蜥'
        assert names['WorldBoss_1001010'] == '菜鸡'
        assert all(b.kind == 'elite' for b in elite_options())

    def test_hooks(self):
        # The field fight answers the interruptions of the world navigation
        assert WorldFight.is_world_combat is FieldCombat.is_world_combat
        assert WorldFight.handle_world_combat is FieldCombat.handle_world_combat
        # WorldFight remembers a fight on the way near the elite
        assert WorldFight.handle_walk_combat is not FieldCombat.handle_walk_combat
        assert World.is_world_combat is not FieldCombat.is_world_combat


class StubWorldFight(WorldFight):
    """WorldFight without the device: each fight gives a result, activity pages must never be opened."""

    def __init__(self, results=()):
        super().__init__(config=Config('template', task='WorldFight'),
                         device=ScreenshotDevice(np.zeros((720, 1280, 3), dtype=np.uint8)))
        self.results = list(results)
        self.fights = []
        self.provokes = []
        self.delays = []
        self.teleport_locked = set()

    def activity_tab_set(self, tab):
        pytest.fail('world fight must not check daily/weekly tasks')

    def activity_sweep(self, tab):
        pytest.fail('world fight must not check daily/weekly tasks')

    def world_fight_team_ok(self):
        return True

    def field_fight(self, timeout=240, skip_first_screenshot=True, provoke=False):
        result = self.results.pop(0) if self.results else 'none'
        self.fights.append(result)
        self.provokes.append(provoke)
        return result

    def ui_goto_main(self):
        pass


@pytest.fixture
def stub(monkeypatch):
    main = StubWorldFight()
    monkeypatch.setattr(type(main.config.WorldFightToday), 'update', lambda self: None)
    main.waits = []
    monkeypatch.setattr('tasks.combat.world_fight.interruptable_sleep', main.waits.append)
    main.world_fight_available = lambda: 10
    main.config.task_delay = lambda **kwargs: main.delays.append(kwargs)
    main.config.task_call = lambda *args, **kwargs: pytest.fail('world fight must not trigger activity tasks')
    return main


class TestWorldFightNeed:
    def test_no_maps_does_not_spin(self, stub):
        stub.config.WorldFight.Planes = ()
        stub.world_fight_hunt = lambda *a: pytest.fail('no maps selected')
        stub.run()
        assert stub.delays == [{'server_update': True}]
        assert stub.waits == []

    @pytest.mark.parametrize('today', [20, 25])
    def test_run_target_already_reached(self, stub, today):
        stub.config.WorldFight.Count = 20
        stub.config.WorldFightToday.set(today)
        stub.world_fight_hunt = lambda *a, **kw: pytest.fail('target already reached')
        stub.run()
        assert stub.fights == []
        assert stub.delays == [{'server_update': True}]

    def test_run_continues_beyond_ten_to_configured_count(self, stub):
        stub.config.WorldFight.Count = 30
        stub.config.WorldFightToday.set(10)
        wanted = []

        def hunt(need):
            wanted.append(need)
            stub.config.WorldFightToday.add(need)
            return need

        stub.world_fight_hunt = hunt
        stub.run()
        assert wanted == [20]
        assert stub.config.WorldFightToday.Value == 30
        assert stub.delays == [{'server_update': True}]

    @pytest.mark.parametrize('today', [0, 10, 40])
    def test_zero_means_unlimited(self, stub, today):
        stub.config.WorldFight.Count = 0
        stub.config.WorldFightToday.set(today)
        stub.world_fight_available = lambda: 10
        wanted = []

        def hunt(need):
            wanted.append(need)
            stub.config.WorldFightToday.add(need)
            return need

        stub.world_fight_hunt = hunt
        stub.run()
        assert wanted == [10]
        assert stub.delays == [{'minute': 0}]
        assert stub.waits == []

    @pytest.mark.parametrize('target', [0, 100])
    def test_waits_online_when_no_targets_available(self, stub, target):
        stub.config.WorldFight.Count = target
        stub.world_fight_available = lambda: 0
        stub.world_fight_hunt = lambda *a, **kw: pytest.fail('no elites available')
        stub.run()
        assert stub.delays == [{'minute': 0}]
        assert stub.waits == [60]


class TestWorldFightRoute:
    def test_plans(self, stub, tmp_path):
        record = RouteRecord(ConfigFile('apc', 'route', folder=str(tmp_path)))
        # An account past the story gates has all 18 elite spawners available.
        stub.nav_gates_closed = lambda plane: []
        plans = stub.world_fight_plans(record)
        assert [(p.plane, len(p.targets)) for p in plans] == [(100000, 10), (101000, 8)]
        assert {elite_boss(t).cn for t in plans[1].targets} == {
            '蓝羽西格尼', '蓝晶刺', '羊面悍狼', '猎燃狂鲨', '利牙虎', '森境鹿', '暗夜守望者', '环影猴',
        }
        for plan in plans:
            assert all(leg.targets and leg.teleport.arrival_plane_id == plan.plane for leg in plan.legs)
            assert all(t.plane == plan.plane and t.reborn == '6|60' for t in plan.targets)
        assert WorldFight.world_fight_available(stub, record) == 18
        record.done(plans[1].targets[0])
        stub.config.WorldFight.Planes = ('MapPlane_101000',)
        assert WorldFight.world_fight_available(stub, record) == 7
        city, = stub.world_fight_plans(record)
        assert city.plane == 101000 and len(city.targets) == 7
        assert plans[1].targets[0] not in city.targets

    def test_order_and_shared_quota(self, stub, tmp_path):
        record = RouteRecord(ConfigFile('apc', 'route', folder=str(tmp_path)))
        stub.config.WorldFight.Planes = ('MapPlane_101000', 'MapPlane_100000')
        stub.config.WorldFightToday.set(0)
        stub.results = ['win'] * 9
        visited = []
        tp_file = ConfigFile('apc', 'teleports', folder=str(tmp_path))
        stub.world_teleports_load = lambda: TeleportRecord(tp_file)

        def teleport(tp):
            stub.teleports_activated.add(tp)
            return True

        def walk(via, stop):
            visited.append(stop.target.plane)
            return 'arrive'

        stub.teleport = teleport
        stub.map_init = lambda *args: None
        stub.route_start = lambda tp, stop, trapped: (tp, None)
        stub.route_walk = walk
        stub.route_walk_log = lambda *args: None
        assert stub.world_fight_hunt(9, record) == 9
        assert visited == [101000] * 8 + [100000]
        assert stub.config.WorldFightToday.Value == 9
        assert len(RouteRecord(record.file)) == 9
        assert TeleportRecord(tp_file).activated_teleports() == stub.teleports_activated

    @pytest.mark.parametrize('reason', ['teleports', 'misses'])
    def test_map_failure_still_visits_next_map(self, stub, tmp_path, reason):
        record = RouteRecord(ConfigFile('apc', 'route', folder=str(tmp_path)))
        stub.world_teleports_load = lambda: TeleportRecord(ConfigFile('apc', 'teleports', folder=str(tmp_path)))
        stub.FAILURES_IN_ROW = 2
        visited = []

        def run_leg(plan, handler, record):
            visited.append(plan.plane)
            if plan.plane == 100000 and reason == 'misses':
                return RouteRun(failed=1)
            return RouteRun(aborted='teleports')

        stub.route_run = run_leg
        assert stub.world_fight_hunt(1, record) == 0
        assert visited == [100000] * (2 if reason == 'misses' else 1) + [101000]

    def test_stop(self, stub, tmp_path):
        record = RouteRecord(ConfigFile('apc', 'route', folder=str(tmp_path)))
        plans = stub.world_fight_plans(record)
        stops = [s for leg in plans[0].legs for s in leg.stops if s.target is not None]
        stub.world_fight_record = record
        stub.world_fight_need = 2
        stub.world_fight_wins = 0
        stub.results = ['none', 'win', 'win']
        # Not there (respawning, or walked to the wrong place): the route goes on
        assert stub.world_fight_stop(stops[0]) == FAILED
        assert stub.world_fight_stop(stops[1]) == DONE
        # Enough: the route stops
        with pytest.raises(WorldFightOver):
            stub.world_fight_stop(stops[2])
        assert stub.world_fight_wins == 2
        assert stub.config.WorldFightToday.Value == 2
        # At its spot an elite is provoked (field_fight's own kibo guard still applies)
        assert stub.provokes == [True, True, True]

    def test_stop_retreat(self, stub, tmp_path):
        record = RouteRecord(ConfigFile('apc', 'route', folder=str(tmp_path)))
        stops = [s for leg in stub.world_fight_plans(record)[0].legs for s in leg.stops if s.target is not None]
        stub.world_fight_record = record
        stub.world_fight_need = 1
        stub.results = ['retreat']
        with pytest.raises(WorldFightOver):
            stub.world_fight_stop(stops[0])

    def test_beaten_on_way(self, stub, tmp_path):
        record = RouteRecord(ConfigFile('apc', 'route', folder=str(tmp_path)))
        stops = [s for leg in stub.world_fight_plans(record)[0].legs for s in leg.stops if s.target is not None]
        stub.world_fight_record = record
        stub.world_fight_need = 2
        stub.world_fight_wins = 0
        # The elite met the character 8 m before its spawner, nothing left there
        stub.results = ['win', 'none']
        stub.world_fight_walking = stops[0]
        x, z = stops[0].target.position
        stub.minimap.position = (x + 8., z)
        assert stub.handle_walk_combat()
        assert stub.world_fight_stop(stops[0]) == DONE
        assert stub.world_fight_wins == 1
        # A fight far from the next elite is not counted
        stub.results = ['win', 'none']
        stub.world_fight_walking = stops[1]
        x, z = stops[1].target.position
        stub.minimap.position = (x + 60., z)
        assert stub.handle_walk_combat()
        assert stub.world_fight_stop(stops[1]) == FAILED

    def test_elite_elements_set_and_cleared(self, stub, tmp_path):
        # Known elites pass their game-data element ids to CombatController, cleared afterwards
        record = RouteRecord(ConfigFile('apc', 'route', folder=str(tmp_path)))
        stops = [s for leg in stub.world_fight_plans(record)[0].legs for s in leg.stops if s.target is not None]
        by_group = {s.target.ref: s for s in stops}
        seen = []

        def capture_fight(timeout=240, skip_first_screenshot=True, provoke=False):
            seen.append(stub.combat_enemy_elements())
            return 'win'

        stub.field_fight = capture_fight
        stub.world_fight_record = record
        stub.world_fight_need = 5
        stub.world_fight_wins = 0

        # 钻山蜥 (9002) = 地 (3,), 音霸蛙 (9009) = 风+雷 (2, 7)
        assert stub.world_fight_stop(by_group[9002]) == DONE
        assert stub.world_fight_stop(by_group[9009]) == DONE
        assert stub.combat_enemy_elements() == ()

        # Walk combat near 音霸蛙 sets its elements, far from the elite keeps ()
        stub.world_fight_walking = by_group[9009]
        x, z = by_group[9009].target.position
        stub.minimap.position = (x + 5., z)
        stub.handle_walk_combat()
        stub.minimap.position = (x + 80., z)
        stub.handle_walk_combat()
        assert seen == [(3,), (2, 7), (2, 7), ()]
        assert stub.combat_enemy_elements() == ()


class TestWorldFightConfirm:
    @pytest.mark.parametrize('beaten', [0, 6, 10])
    def test_incomplete_pass_retries_until_target(self, stub, beaten):
        stub.config.WorldFight.Count = 30
        stub.config.WorldFightToday.set(10)

        def hunt(need):
            assert need == 20
            stub.config.WorldFightToday.add(beaten)
            return beaten

        stub.world_fight_hunt = hunt
        stub.run()
        assert stub.delays == [{'minute': 0}]
        assert stub.waits == ([] if beaten else [60])

    def test_replan_until_target_without_idle(self, stub):
        stub.config.WorldFight.Count = 24
        stub.config.WorldFightToday.set(15)
        wanted = []

        def hunt(need):
            wanted.append(need)
            beaten = min(need, 5)
            stub.config.WorldFightToday.add(beaten)
            return beaten

        stub.world_fight_hunt = hunt
        stub.run()
        stub.run()
        assert wanted == [9, 4]
        assert stub.config.WorldFightToday.Value == 24
        assert stub.delays == [{'minute': 0}, {'server_update': True}]
        assert stub.waits == []

    def test_interrupted_pass_does_not_immediately_retry(self, stub):
        stub.config.WorldFight.Count = 100

        def hunt(need):
            stub.config.WorldFightToday.add()
            stub.world_fight_interrupted = True
            return 1

        stub.world_fight_hunt = hunt
        stub.run()
        assert stub.waits == [60]
        assert stub.delays == [{'minute': 0}]

    def test_no_cards_still_pauses(self, stub):
        stub.config.WorldFight.Count = 30
        stub.config.WorldFightToday.set(10)

        def hunt(need):
            stub.world_fight_no_cards = True
            return 0

        stub.world_fight_hunt = hunt
        stub.run()
        assert stub.delays == [{'server_update': True}]
