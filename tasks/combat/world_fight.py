"""
Fight open-world elites (头目) until the configured daily count is reached; 0 means unlimited.
Only successful defeats or catches count. Activity quests do not determine or confirm the target count.
The elites stand where the game data puts them (select_targets bosses), come back 60 s after their fight
(spawnerReborn 6|60), start their fight within 3 m (enterBattleRange) and can be left by running 20 m away.

Not targets: the 未知气息 markers of the big map. A 未知气息·头目 is a tribe camp challenge (挑战目标 清理部落内的奇波
0/3, 寻找奇波宝物 0/1) with an elite among its groups; a 未知气息·影 showed a red aura and nothing to fight (live
12-02 / 12-03). There are 10 fixed elites on 新芽山谷 and 8 on 弗利斯城邦.
"""
import math

from alasio.base.scheduler.scheduler import interruptable_sleep
from alasio.base.scheduler.task_entry import alasio_task
from alasio.logger import logger

from tasks.combat.boss_catch import BossCatchMixin, is_boss_catchable
from tasks.combat.field import FIELD_RETREAT_HP, FIELD_SWITCH_HP, FieldCombat, FieldWorldGuard
from tasks.kibo.catch import KiboCatchUI
from tasks.map.keywords import MapPlane
from tasks.map.route.planner import RoutePlan, plan_route
from tasks.map.route.record import RouteRecord
from tasks.map.route.target import select_targets
from tasks.map.world.world import DONE, FAILED, World
from tasks.world.keywords import WorldBoss

# Seconds of a leg: running at about 6 m/s, a teleport, a fight
TELEPORT_SECONDS = 20.
FIGHT_SECONDS = 60.
# Split long approaches before detours (森境鹿 → 蓝羽西格尼 can turn into a 1.37 km leg).
LEG_LENGTH = 700.
# Elite spawnerReborn 6|60, independent of the route-time estimate above
RESPAWN_SECONDS = 60
# An elite guards 20 m around its spawner (domainRange): a fight this close on the way may be the elite's
ELITE_DOMAIN = 20.


class WorldFightOver(Exception):
    pass


def elite_options():
    """
    Returns:
        list[WorldBoss]: Elites (头目) of the open world, by map
    """
    return sorted([b for b in WorldBoss.all() if b.kind == 'elite'], key=lambda b: (b.plane_id, b.id))


def elite_boss(target):
    """
    Returns:
        WorldBoss | None: WorldBoss / elite keyword of `target`, None if unknown
    """
    if target is None or not target.ref:
        return None
    return next((b for b in WorldBoss.all() if b.enemy_group == target.ref), None)


def elite_elements(target):
    """
    Returns:
        tuple[int, ...]: Element ids of the WorldBoss / elite of `target`, () if unknown
    """
    boss = elite_boss(target)
    return boss.element if boss is not None else ()


class WorldFight(BossCatchMixin, FieldWorldGuard, FieldCombat, World, KiboCatchUI):
    # Elites start their fight within 3 m, a walk blocked closer than 12 m fights from there
    STOP_THRESHOLD = 3.
    STOP_BLOCKED = 12.

    world_fight_need = 0
    world_fight_wins = 0
    world_fight_no_cards = False
    world_fight_interrupted = False
    world_fight_record: RouteRecord = None
    # If the follower kibo was out before boss catching put it away
    world_fight_follower_was_out = None
    # The stop the route walks to, and the elite a fight on the way near it may have beaten
    world_fight_walking = None
    world_fight_beaten_on_way = None

    def world_fight_team_ok(self):
        """
        Look at the HP of the team before a fight: the member on the field on the big bar, the two others on the
        bars beside their portraits. A low member on the field gives way to the healthiest one; the fight is
        skipped when everyone is low, downed members included (no revive item is used).

        Returns:
            bool: If the team can fight

        Pages:
            in: page_main
        """
        self.device.screenshot()
        active = self.hp_ratio() if self.is_hp_bar() else None
        sides = self.team_side_slots()
        side_hp = self.team_side_hp()
        logger.attr('TeamHP', f'field={active} sides={list(zip(sides, side_hp))}')
        known = [hp for hp in [active] + side_hp if hp is not None]
        if known and max(known) < FIELD_RETREAT_HP + 0.1:
            logger.warning('The whole team is low, no fight now')
            return False
        if active is not None and active < FIELD_SWITCH_HP:
            best = max(((hp, slot) for slot, hp in zip(sides, side_hp) if slot is not None and hp is not None),
                       default=None)
            if best is not None and best[0] > active:
                logger.info(f'Member on the field is low, slot {best[1]} comes in')
                self.team_active_set(best[1])
        return True

    def world_fight_targets(self, record):
        """One snapshot per selected map in the user's order, excluding elites still on cooldown."""
        bosses = elite_options()
        for name in dict.fromkeys(self.config.WorldFight.Planes):
            plane = MapPlane.find(name)
            elites = [b.name for b in bosses if b.plane_id == plane.id]
            yield plane, record.filter(select_targets(plane.id, bosses=elites))

    def world_fight_plans(self, record):
        """
        Returns:
            list[RoutePlan]: One per map, the legs with the most elites per minute first
        """
        def value(leg):
            seconds = leg.length / 6 + TELEPORT_SECONDS + len(leg.targets) * FIGHT_SECONDS
            return len(leg.targets) / seconds

        plans = []
        for plane, targets in self.world_fight_targets(record):
            if not targets:
                continue
            teleports = self.world_teleports(plane.id)
            if not teleports:
                logger.info(f'World fight {plane.cn}: no usable teleport, skip this map')
                continue
            # Prefer confirmed landings, but allow the normal teleport probe on a new map.
            activated = [t for t in teleports if t in self.teleports_activated]
            plan = plan_route(targets, activated or teleports, plane=plane.id, walk=self.nav_walk(plane.id),
                              max_leg_length=LEG_LENGTH)
            # A lazy detour may drop an unreachable target. Rank actual paths and never teleport for an empty leg.
            plan.legs = [leg for leg in plan.legs if leg.resolve().targets]
            plan.legs.sort(key=value, reverse=True)
            logger.info(f'World fight {plane.cn}: {len(plan.targets)}/{len(targets)} targets, '
                        f'{len(plan.legs)} legs, {plan.length:.0f} m')
            if plan.unreachable:
                logger.info(f'World fight {plane.cn}: no route to {[elite_boss(t).cn for t in plan.unreachable]}')
            if plan.legs:
                plans.append(plan)
        return plans

    def route_walk(self, via, stop, threshold=None, height=None):
        self.world_fight_walking = stop
        try:
            return super().route_walk(via, stop, threshold=threshold, height=height)
        finally:
            self.world_fight_walking = None

    def handle_walk_combat(self):
        """
        A fight on the way, close to the elite the route goes to: the elite may have come to meet the character
        """
        stop = self.world_fight_walking
        here = self.minimap.position
        near_elite = (stop is not None and stop.target is not None and here is not None
                      and math.dist(here, stop.target.position) <= ELITE_DOMAIN)
        self.combat_enemies = elite_elements(stop.target) if near_elite else ()
        try:
            result = self.field_fight()
        finally:
            self.combat_enemies = ()
        here = self.minimap.position
        if result == 'win' and stop is not None and stop.target is not None and here is not None:
            if math.dist(here, stop.target.position) <= ELITE_DOMAIN:
                self.world_fight_beaten_on_way = stop.target
        # Away from a kibo next to the fight, the walk goes on
        return result in ('win', 'none', 'avoid', 'shiny')

    def _world_fight_follower_away(self):
        if hasattr(self.device, 'screenshot'):
            self.device.screenshot()
        state = self.follower_state() if hasattr(self, 'follower_state') else 'none'
        if self.world_fight_follower_was_out is None:
            self.world_fight_follower_was_out = state == 'out'
        if state == 'out':
            self.follower_set(False)

    def world_fight_stop(self, stop):
        """
        Route handler at an elite: weaken & catch it if `CatchBoss` is enabled, otherwise fight it.

        Returns:
            str: 'done' if beaten or caught, 'failed' if not (not there, respawning, lost, shiny)

        Raises:
            WorldFightOver: When enough elites are beaten/caught, no boss cards remain, or the team cannot go on

        Pages:
            in: page_main, next to the elite
            out: page_main
        """
        elite = stop.target
        logger.hr(f'World fight at {stop}', level=2)
        if not self.world_fight_team_ok():
            raise WorldFightOver('team low')
        boss = elite_boss(elite)
        if self.config.WorldFight.CatchBoss and is_boss_catchable(boss):
            self._world_fight_follower_away()
            outcome = self.boss_weaken_and_catch(
                boss,
                card=self.config.WorldFight.CatchCard,
                reserve=self.config.WorldFight.CardReserve,
                max_throws=self.config.WorldFight.MaxThrows,
                shiny_action=self.config.WorldFight.ShinyBossAction,
            )
            self.world_fight_beaten_on_way = None
            logger.attr('WorldFightCatch', outcome.status)
            if outcome.status in ('caught', 'died'):
                self.world_fight_wins += 1
                self.config.WorldFightToday.add()
                if self.world_fight_wins >= self.world_fight_need:
                    self.world_fight_record.done(elite)
                    raise WorldFightOver(f'{outcome.status} {self.world_fight_wins}')
                return DONE
            if outcome.status == 'no_boss_cards':
                self.world_fight_no_cards = True
                if self.config.cross_get('HomeProduce', 'HomeProduce', 'CraftCards', default=True):
                    self.config.task_call('HomeProduce', force_call=False)
                raise WorldFightOver('no_boss_cards')
            if outcome.status == 'box_full':
                logger.warning('奇波小屋已满，停止星结（不会自动放生）')
                raise WorldFightOver('box_full')
            if outcome.status == 'retreat':
                self.world_fight_record.failed(elite, reached=True)
                raise WorldFightOver('retreat')
            return FAILED

        # The elite stands at its spot: provoked if it does not come, never with a kibo plate in sight
        self.combat_enemies = elite_elements(elite)
        self._field_fight_boss = boss
        self._field_fight_shiny_action = self.config.WorldFight.ShinyBossAction
        try:
            result = self.field_fight(provoke=True)
        finally:
            self.combat_enemies = ()
            self._field_fight_boss = None
            self._field_fight_shiny_action = 'abort'
        if result == 'none' and self.world_fight_beaten_on_way is elite:
            logger.info('Nothing here, the fight on the way was the elite')
            result = 'win'
        self.world_fight_beaten_on_way = None
        logger.attr('WorldFightResult', result)
        if result == 'win':
            self.world_fight_wins += 1
            self.config.WorldFightToday.add()
            if self.world_fight_wins >= self.world_fight_need:
                # The route stops here, the stop is not counted by route_run
                self.world_fight_record.done(elite)
                raise WorldFightOver(f'Beaten {self.world_fight_wins}')
            return DONE
        if result == 'retreat':
            self.world_fight_record.failed(elite, reached=True)
            raise WorldFightOver('retreat')
        return FAILED

    def world_fight_hunt(self, need, record=None):
        """
        Args:
            need (int): Elites to beat
            record (RouteRecord): The route record of the config if None

        Returns:
            int: Elites beaten

        Pages:
            in: Any
            out: page_main
        """
        if record is None:
            record = RouteRecord.for_config(self.config.config_name)
        self.world_fight_need = need
        self.world_fight_wins = 0
        self.world_fight_no_cards = False
        self.world_fight_interrupted = False
        self.world_fight_follower_was_out = None
        self.world_fight_record = record
        teleports = self.world_teleports_load()
        try:
            for plan in self.world_fight_plans(record):
                misses = 0
                name = MapPlane.find(plan.plane).cn
                for index, leg in enumerate(plan.legs, 1):
                    destinations = ' → '.join(elite_boss(t).cn for t in leg.targets)
                    logger.info(f'World fight {name} {index}/{len(plan.legs)}: '
                                f'{leg.teleport.cn} → {destinations} ({leg.length:.0f} m)')
                    run = self.route_run(RoutePlan(plane=plan.plane, legs=[leg], unreachable=[]),
                                         self.world_fight_stop, record=record)
                    # A teleport in the fog of an unexplored area leaves the big map lost there, the next teleport
                    # would not find its way either: the big map opens on the player again (live 12-03)
                    self.ui_goto_main()
                    if run.aborted == 'teleports':
                        logger.info(f'World fight {name}: no activated teleport, skip remaining legs')
                        break
                    # Legs skipped for their teleport (not activated, in the fog) are no misses
                    if run.done:
                        misses = 0
                    elif run.failed or run.unresolved:
                        misses += 1
                    if run.aborted == 'failures' or misses >= self.FAILURES_IN_ROW:
                        logger.warning(f'World fight {name}: repeated misses, skip remaining legs')
                        self.world_fight_interrupted = True
                        break
        except WorldFightOver as e:
            self.world_fight_interrupted = self.world_fight_wins < need
            logger.info(f'World fight over: {e}')
        finally:
            self.world_teleports_save(teleports)
        if self.world_fight_follower_was_out:
            self.ui_goto_main()
            self.follower_set(True)
        record.save()
        return self.world_fight_wins

    def world_fight_available(self, record=None):
        """
        Elites that are up now. One pass of the route; a beaten elite stays down until its respawn.
        """
        if record is None:
            record = RouteRecord.for_config(self.config.config_name)
        return sum(len(targets) for _, targets in self.world_fight_targets(record))

    def world_fight_retry(self, wait=False):
        # A future NextRun sends the scheduler through CloudWeb.on_idle(), closing the stream.
        # Wait in this task only when needed, then yield to the queue for a fresh plan/config.
        if wait:
            logger.info(f'World fight: wait {RESPAWN_SECONDS}s online before replanning')
            interruptable_sleep(RESPAWN_SECONDS)
        logger.info('World fight: replan now')
        self.config.task_delay(minute=0)

    @alasio_task('WorldFight')
    def run(self):
        self.config.WorldFightToday.update()
        target = self.config.WorldFight.Count
        today = self.config.WorldFightToday.Value
        unlimited = target == 0
        logger.attr('WorldFightProgress', f'{today}/{target if target else "unlimited"}')
        if not unlimited and today >= target:
            logger.info('Configured world fight count reached')
            self.config.task_delay(server_update=True)
            return

        if not self.config.WorldFight.Planes:
            logger.warning('野外头目未选择地图，请在「地图顺序」中选择至少一张地图')
            self.config.task_delay(server_update=True)
            return

        available = self.world_fight_available()
        if not available:
            logger.info('No elite up, check again after they respawn')
            self.world_fight_retry(wait=True)
            return
        need = available if unlimited else target - today

        self.ui_goto_main()
        beaten = self.world_fight_hunt(need)
        logger.attr('WorldFightBeaten', f'{beaten}/{need}')
        logger.attr('WorldFightProgress',
                    f'{self.config.WorldFightToday.Value}/{target if target else "unlimited"}')
        self.ui_goto_main()
        if self.world_fight_no_cards:
            self.config.task_delay(server_update=True)
        elif not unlimited and self.config.WorldFightToday.Value >= target:
            self.config.task_delay(server_update=True)
        else:
            # Do not spin on empty routes, retreats or repeated misses.
            self.world_fight_retry(wait=not beaten or self.world_fight_interrupted)
