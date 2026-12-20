import math
from datetime import datetime, timezone, timedelta

from module.config.config_file import ConfigFile
from tasks.map.keywords import Teleport
from tasks.stroll.ground import map_ground
from tasks.stroll.planner import StrollLeg, StrollPlan, StrollStop
from tasks.stroll.progress import DONE, FIRST, LEG_DONE, REPLAN, TRACK_GAP, TRACK_STEP, StrollProgress


def progress(tmp_path):
    return StrollProgress(ConfigFile('test', 'stroll', folder=str(tmp_path)))


def plan(legs=3):
    return StrollPlan(plane=200000, radius=100., scan=True, key=f'k{legs}',
                      legs=[StrollLeg(stops=[StrollStop(position=(float(k), 0.))]) for k in range(legs)])


def test_sweep_lifecycle(tmp_path):
    p = progress(tmp_path)
    assert not p.running
    p.start(100., True, now=1000)
    assert p.running
    p.set_plan(200000, plan(3))
    assert p.next_leg(200000) == 0
    p.set_leg(200000, 0, LEG_DONE)
    p.set_leg(200000, 1, 'stuck')
    assert p.next_leg(200000) == 2
    p.save()

    # A rerun goes on from the first leg not done
    again = progress(tmp_path)
    assert again.running and again.next_leg(200000) == 2
    assert again.plan(200000).key == 'k3'
    assert again.plane(200000)['planned']['legs'] == 3
    again.set_leg(200000, 2, LEG_DONE)
    assert again.next_leg(200000) == 3
    again.next_round(200000)
    assert again.plane(200000)['round'] == REPLAN and again.next_leg(200000) == -1
    again.next_round(200000)
    assert again.is_done(200000) and again.plane(200000)['round'] == DONE
    # The first plan's numbers stay
    again.set_plan(200000, plan(1))
    assert again.plane(200000)['planned']['legs'] == 3
    again.finish(now=2000)
    assert not again.running

    # The next start is a new sweep
    again.start(100., True, now=3000)
    assert again.plane(200000)['round'] == FIRST and not again.scans(200000)


def test_unfinished_sweep_resets_at_server_day_boundary(tmp_path):
    p = progress(tmp_path)
    tz = timezone(timedelta(hours=8))
    before_reset = datetime(2026, 12, 18, 3, 59, 59, tzinfo=tz).timestamp()
    after_reset = datetime(2026, 12, 18, 4, 0, 0, tzinfo=tz).timestamp()

    p.start(100., True, now=before_reset)
    assert not p.needs_daily_reset(before_reset)
    assert p.needs_daily_reset(after_reset)

    p.finish(now=after_reset)
    assert not p.needs_daily_reset(after_reset)


def test_track(tmp_path):
    p = progress(tmp_path)
    p.add_fix(200000, (0., 0.))
    p.add_fix(200000, (TRACK_STEP / 2, 0.))
    p.add_fix(200000, (TRACK_STEP * 2, 0.))
    p.add_fix(200000, (TRACK_STEP * 2 + TRACK_GAP + 1, 0.))
    p.add_fix(200000, (TRACK_STEP * 4 + TRACK_GAP + 1, 0.))
    p.break_track(200000)
    p.add_fix(200000, (-50., -50.))
    track = p.track(200000)
    # A fix closer than TRACK_STEP is left out, a jump longer than TRACK_GAP starts a new polyline, so does a teleport
    assert track == [[(0., 0.), (TRACK_STEP * 2, 0.)], [(TRACK_STEP * 2 + TRACK_GAP + 1, 0.),
                                                       (TRACK_STEP * 4 + TRACK_GAP + 1, 0.)], [(-50., -50.)]]


def test_swept(tmp_path):
    p = progress(tmp_path)
    ground = map_ground(200000)
    assert p.share(200000, 100., True) == 0.
    # One scan in the middle of the village sweeps most of it
    p.add_scan(200000, (20., -2.))
    share = p.share(200000, 100., True)
    assert 0.5 < share <= 1.
    # Without 集中, the track counts, not the scans
    assert p.share(200000, 100., False) == 0.
    p.add_fix(200000, (20., -2.))
    p.add_fix(200000, (24., -2.))
    assert p.share(200000, 100., False) > 0.5
    assert ground.share(p.swept(200000, 100., True)) == share


def test_teleports(tmp_path):
    p = progress(tmp_path)
    node = Teleport.instances[1000003]
    assert p.teleport_known(node) is None
    p.set_teleport(node, False, now=1000)
    assert p.teleport_known(node, now=1001) is False
    # Locked until the next daily reset (04:00 UTC+8), then checked again
    assert p.teleport_known(node, now=1000 + 86400 + 1) is None
    p.set_teleport(node, True)
    assert p.teleport_known(node, now=math.inf) is True
    p.save()
    assert progress(tmp_path).teleport_known(node) is True


def test_first_nonempty_plan_after_teleport_recheck(tmp_path):
    p = progress(tmp_path)
    p.set_plan(200000, plan(0))
    p.set_plan(200000, plan(3))
    p.set_plan(200000, plan(1))
    assert p.plane(200000)['planned']['legs'] == 3
