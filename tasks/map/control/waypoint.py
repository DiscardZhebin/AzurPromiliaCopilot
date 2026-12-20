"""
Waypoints and the closed-loop walk to them, in world metres.

`GotoController` is the decision of one frame, without any device: it gets the position of the minimap
(or None when unknown) and the time of the frame, and answers what the joystick should do. MapControl
(control.py) runs it on the device. It is designed for 2 to 5 frames per second:

- steer by the joystick angle, `bearing - camera`; the camera is the view cone of the minimap, learnt from the
  measured travel while the cone is not readable;
- predictive stop: release when the travel during the age of the fix plus the coasting reaches the target;
- stall detection: no progress for a while, jump (bounded), then give up;
- dead-man: release the joystick when no fresh fix arrives;
- release on any discontinuity of the position.
"""
from dataclasses import dataclass, field

import numpy as np

from alasio.logger import logger

from tasks.map.resource.resource import angle_diff, bearing, distance


@dataclass
class Waypoint:
    # Position to go to, (x, z) world metres
    position: tuple
    # Position diff < threshold is considered as arrived, `threshold` first if it is set
    threshold: float = None
    waypoint_threshold: float = 3.
    endpoint_threshold: float = 1.5
    # Max move speed, 'run' or 'walk'
    speed: str = 'run'
    # Blocked by something this close to the target is an arrival too: a gatherable on a bush or a ledge
    blocked_threshold: float = 0.
    # A list of expected events at the end, e.g. ['item']; callables that return True to stop
    expected_end: list = field(default_factory=list)
    # Seconds allowed, None for an estimate from the distance
    timeout: float = None
    # Height (y) of the position where known, e.g. a quest's target: the plan keeps to the mesh layer nearest it
    # (the 灯炭矿场 entrance at 208.7 m under a cliff at 300 m); None plans in 2D as before
    height: float = None

    def __str__(self):
        return f'Waypoint(({self.position[0]:.1f}, {self.position[1]:.1f}), {self.speed})'

    __repr__ = __str__

    def run(self) -> 'Waypoint':
        self.speed = 'run'
        return self

    def walk(self) -> 'Waypoint':
        self.speed = 'walk'
        return self

    def set_threshold(self, threshold) -> 'Waypoint':
        self.threshold = threshold
        return self

    def get_threshold(self, end):
        if self.threshold is not None:
            return self.threshold
        return self.endpoint_threshold if end else self.waypoint_threshold

    @staticmethod
    def expected_to_str(results):
        return [result.__name__ if callable(result) else str(result) for result in results]

    def match_results(self, results):
        if not results and not self.expected_end:
            return []
        return list(set(self.expected_to_str(results)) & set(self.expected_to_str(self.expected_end)))


def ensure_waypoint(point) -> Waypoint:
    if isinstance(point, Waypoint):
        return point
    return Waypoint(point if isinstance(point, tuple) else tuple(point))


def ensure_waypoints(points) -> list:
    if isinstance(points, Waypoint) or (isinstance(points, tuple) and len(points) == 2
                                        and not isinstance(points[0], (tuple, list, Waypoint))):
        points = [points]
    return [ensure_waypoint(point) for point in points]


@dataclass
class Command:
    # 'steer': push the joystick to `bearing`; 'release': lift it; 'jump': tap jump, the joystick stays;
    # 'wait': keep what is going on; 'arrive': done; 'stuck' / 'lost' / 'timeout': give up
    action: str
    bearing: float = 0.
    run: bool = False
    # Camera to steer with, `screen angle = bearing - camera`
    camera: float = 0.

    @property
    def is_end(self):
        return self.action in ('arrive', 'stuck', 'lost', 'timeout')


class MotionModel:
    """
    Speeds and delays of the character on foot, metres and seconds, measured on the device:
    the joystick walks below a push of 60 px and runs from 70 px on, the speed does not depend on the push
    beyond that. A mount runs about 7.2 m/s (varies widely by player kibo species, IV and DNA speed buffs).
    """
    WALK_SPEED = 1.3
    RUN_SPEED = 4.25
    # From the release of the joystick taking effect to standing still, metres. Measured from the release
    # command: 1.4-2.7 m running, 0.7 m walking, including the input lag
    COAST_RUN = 1.5
    COAST_WALK = 0.45
    # From a touch command to the character reacting
    INPUT_LAG = 0.1
    # A stall is jumped over once before it counts as stuck
    JUMP = True
    # Upper bounds for discontinuity rejection and travel-based camera learning
    SPEED_MAX = 12.
    TRAVEL_SPEED_MAX = 9.
    # Adapt braking/timeout online from measured minimap speed (for player-varying mount speeds)
    ADAPTIVE_SPEED = False


class FlyMotion(MotionModel):
    """
    Universal flying/gliding mount motion model.
    Player flying mounts span starter hang-fly gliders (`moveType=5`, ~3.2-5.4 m/s) up to fast speed-DNA
    aerial mounts (`moveType=2/6`, ~8-15+ m/s). `ADAPTIVE_SPEED = True` lets `GotoController` converge online
    to the active mount's real speed for braking, dead reckoning and timeouts.
    """
    WALK_SPEED = 3.5
    RUN_SPEED = 5.5
    COAST_RUN = 2.0
    COAST_WALK = 1.0
    INPUT_LAG = 0.1
    JUMP = False
    # Aerial mounts turn on a ~5 m arc without an intermediate jump chance, so allow a ~180 deg U-turn
    # to complete before firing a stall recovery.
    STALL_TIME = 2.8
    SPEED_MAX = 26.
    TRAVEL_SPEED_MAX = 22.
    ADAPTIVE_SPEED = True


class DeadReckoning:
    """
    Where the character is while the minimap can not tell (fog of war: unexplored ground is drawn black):
    from the last fix along the bearing the joystick pushes to, at the speed measured before the fix was lost
    (swimming and riding have their own), or the speed of the motion model. Nothing moves while released.
    """
    # Measured speeds below this are a stall, not a speed to go on with
    SPEED_MIN = 0.5

    def __init__(self, position, now):
        self.position = (float(position[0]), float(position[1]))
        self.time = now
        # Metres reckoned since the last fix
        self.metres = 0.

    def update(self, controller, now):
        """
        Args:
            controller (GotoController): The walk, its joystick state and the speed it measured
            now: Time of the frame

        Returns:
            tuple[float, float]: The position reckoned
        """
        dt = max(now - self.time, 0.)
        self.time = now
        if controller.down and controller.steer_bearing is not None:
            speed = controller.speed
            if speed < self.SPEED_MIN:
                est = getattr(controller, 'speed_est', None)
                if est is not None and est >= self.SPEED_MIN:
                    speed = est
                else:
                    motion = controller.motion
                    speed = motion.RUN_SPEED if controller.run else motion.WALK_SPEED
            step = speed * dt
            rad = np.radians(controller.steer_bearing)
            self.position = (self.position[0] + step * float(np.sin(rad)), self.position[1] + step * float(np.cos(rad)))
            self.metres += step
        return self.position


class GotoController:
    # Closer than this, walk
    WALK_DISTANCE = 5.
    # Release the joystick when the last fix is older than this
    DEADMAN = 0.5
    # Give up when no fix for this long
    LOST_TIMEOUT = 12.
    # The camera is the view cone of the minimap. The joystick's up is CONE_OFFSET from the cone: travel against
    # cone on 1100 free runs of the nav soak, -2.9 deg, sd 6.9. A reading within CONE_JUMP of the camera
    # moves it half way; one further off only counts when the reading before agrees with it within CONE_AGREE,
    # the camera turned; else it is a misread (on water up to 3 of 5 readings were off by 60-110 deg).
    # The travel only teaches the camera after CONE_FRAMES frames without a readable cone: learnt from the
    # travel, a slide along a wall or the turn of a mount gave cameras 40-100 deg off for whole walks
    CONE_OFFSET = -3.
    CONE_JUMP = 25.
    CONE_AGREE = 15.
    CONE_FRAMES = 2
    # A free run, a move of TRAVEL_DISTANCE m between two fixes at the angle held (not faster than a mount), tells
    # the camera for TRAVEL_FRESH frames: a cone reading off by more than CONE_JUMP is taken only if it agrees with
    # it within TRAVEL_AGREE
    TRAVEL_DISTANCE = 1.
    WALK_TRAVEL_SPAN = 0.50
    WALK_TRAVEL_WINDOW = 1.5
    TRAVEL_SPEED_MAX = 9.
    TRAVEL_FRESH = 3
    TRAVEL_AGREE = 45.
    # A camera this far from a free run's is a flip; standing, a flip of the cone needs CONE_FLIP_FRAMES readings
    TRAVEL_FLIP = 135.
    CONE_FLIP_FRAMES = 7
    # Learn the camera from moves longer than this between two fixes, held this long at the same angle
    LEARN_DISTANCE = 0.6
    LEARN_HOLD = 0.35
    # A camera estimate off by more than this after learning, or after the cone, is a side slide along a wall,
    # not learnt
    LEARN_OUTLIER = 50.
    # Stall: the best distance has to improve by STALL_PROGRESS within STALL_TIME
    STALL_PROGRESS = 0.6
    STALL_TIME = 1.6
    # Jumps before the walk gives up as stuck: one clears a fence or a step, more rarely help, going around does
    JUMP_MAX = 1
    # Progress that resets the jump counter
    JUMP_RESET_PROGRESS = 2.5
    # A fix further than this from the motion bound is a discontinuity
    DISCONTINUITY_MARGIN = 3.
    # A confirmed global minimap fix can be reported as global even when it is
    # effectively the same place (for example, after a local-match miss). Do
    # not stop the character for sub-pixel/relocalisation noise.
    GLOBAL_FIX_SAME_POSITION_TOLERANCE = 0.25
    SPEED_MAX = 12.
    # Standing still: moves less than this between two fixes
    STILL_DISTANCE = 0.25
    # The first touch after the character stood idle for a while is sometimes ignored by the game:
    # no move at all this long after the finger went down, lift it and put it down again
    # Going on this much further from the target after a release is a release the game did not take
    SETTLE_DRIFT = 3.
    RETOUCH_TIME = 1.5
    RETOUCH_DISTANCE = 0.5
    RETOUCH_MAX = 1

    def __init__(self, waypoint: Waypoint, end=True, camera=None, motion=MotionModel):
        self.waypoint = waypoint
        self.end = end
        self.threshold = waypoint.get_threshold(end)
        self.motion = motion
        # Bearing that the joystick up pushes to; None until the minimap cone or a move tells
        self.camera = camera
        self.camera_learnt = 0
        # Last reading of the view cone as a camera, frames since it
        self.cone_last = None
        self.cone_age = self.CONE_FRAMES + 1
        # Camera the travel of the last free run says, frames since it
        self.travel_camera = None
        self.travel_age = self.TRAVEL_FRESH + 1
        # Readings in a row that agree with each other
        self.cone_run = 1
        self.start_time = None
        self.start_distance = None
        self.last_position = None
        self.last_time = None
        self.fix_history = []
        self.speed = 0.
        # Online EMA of free-running horizontal speed (adapts to any player's mount speed/IV/DNA)
        self.speed_est = None
        # Joystick
        self.down = False
        self.down_time = 0.
        self.steer_bearing = None
        self.steer_camera = None
        self.last_screen = None
        self.steer_time = 0.
        # When the current command took effect on the device
        self.steer_effect = 0.
        # (time the command took effect, joystick angle or None when released)
        self.screen_history = []
        self.run = False
        # Stall
        self.best = None
        self.best_time = 0.
        self.jumps = 0
        self.jump_best = None
        # After a predictive release, wait for the character to stop before deciding, the distance left then
        self.settling = False
        self.settle_remain = 0.
        self.predictive_stops = 0
        self.approach_bearing = None
        self.overshot = False
        self.last_via_bearing = None
        self.via_orbit_sweep = 0.
        # Position when the finger went down, and the number of times it was put down again
        self.down_position = None
        self.retouches = 0
        # Seconds between two frames, learnt
        self.interval = 0.4
        self.results = []

    """
    Camera
    """

    def camera_hint(self, camera):
        """
        The view cone of the minimap, once per frame

        Args:
            camera (float): Bearing of the cone, None if not readable
        """
        if camera is None:
            return
        camera = (camera + self.CONE_OFFSET) % 360
        last, self.cone_last = self.cone_last, camera
        self.cone_age = 0
        if self.camera is None:
            self.camera = camera
            return
        diff = angle_diff(camera, self.camera)
        if abs(diff) <= self.CONE_JUMP:
            self.camera = (self.camera + 0.5 * diff) % 360
        elif self.travel_camera is not None and self.travel_age <= self.TRAVEL_FRESH:
            # The character runs freely: the way it goes tells which of the two is right. The cone flips to the
            # opposite side now and then (bench 12-03 14:29 at 灰石遗迹: readings 300 and 120 by turns, the walk ran
            # back and forth and was stuck 23 m off)
            if abs(angle_diff(camera, self.travel_camera)) <= self.TRAVEL_AGREE:
                self.camera = camera
        elif last is not None and abs(angle_diff(camera, last)) <= self.CONE_AGREE:
            # Standing: two readings that agree, four for the opposite side, the flip of the cone lasts 2-5 frames
            self.cone_run = self.cone_run + 1 if abs(diff) > self.TRAVEL_FLIP else 2
            if self.cone_run >= (self.CONE_FLIP_FRAMES if abs(diff) > self.TRAVEL_FLIP else 2):
                self.camera = camera
                self.cone_run = 1
        else:
            self.cone_run = 1

    def screen_during(self, t0, t1):
        """
        Joystick angle that drove the character between two times

        Returns:
            float: Time weighted angle, None if released or turned more than 25 degrees meanwhile
        """
        history = self.screen_history
        if not history or history[0][0] > t0:
            return None
        angles, weights = [], []
        for i, (effect, screen) in enumerate(history):
            end = history[i + 1][0] if i + 1 < len(history) else t1
            start, end = max(effect, t0), min(end, t1)
            if end <= start:
                continue
            if screen is None:
                return None
            angles.append(screen)
            weights.append(end - start)
        if not angles:
            return None
        rad = np.radians(angles)
        mean = float(np.degrees(np.arctan2(np.average(np.sin(rad), weights=weights),
                                           np.average(np.cos(rad), weights=weights))) % 360)
        if max(abs(angle_diff(a, mean)) for a in angles) > 25:
            return None
        return mean

    def _speed_max(self):
        return max(self.SPEED_MAX, getattr(self.motion, 'SPEED_MAX', self.SPEED_MAX))

    def _travel_speed_max(self):
        return max(self.TRAVEL_SPEED_MAX, getattr(self.motion, 'TRAVEL_SPEED_MAX', self.TRAVEL_SPEED_MAX))

    def _update_walk_travel_camera(self, position, now):
        """
        Walking at WALK_SPEED (~1.3 m/s) moves ~0.35 m per 0.28 s frame (< TRAVEL_DISTANCE = 1.0 m),
        so integrate over a rolling <=1.3 s multi-frame walk span (>= 0.65 m) to keep `travel_camera`
        fresh against 180 deg bright-sky cone inversions during final 5 m walk-ins.
        """
        if self.run or now - self.down_time < self.LEARN_HOLD:
            return None
        for t0, p0 in self.fix_history:
            dt = now - t0
            if dt <= 0.05 or dt > self.WALK_TRAVEL_WINDOW:
                continue
            span = distance(p0, position)
            if span < self.WALK_TRAVEL_SPAN or span > self._travel_speed_max() * dt:
                continue
            screen = self.screen_during(t0, now)
            if screen is None:
                continue
            observed = (bearing(p0, position) - screen) % 360
            self.travel_camera = observed
            self.travel_age = 0
            return observed
        return None

    def learn(self, position, now):
        """
        Learn the camera from the travel between the last fix and this one
        """
        if self.last_position is None:
            return
        # Past the acceleration, the direction only settles after a short hold
        if now - self.down_time < self.LEARN_HOLD:
            return
        moved = distance(self.last_position, position)
        if moved < self.LEARN_DISTANCE:
            obs_walk = self._update_walk_travel_camera(position, now)
            if (
                obs_walk is not None
                and self.cone_age > self.CONE_FRAMES
                and self.camera is not None
                and abs(angle_diff(obs_walk, self.camera)) > self.TRAVEL_FLIP
            ):
                logger.info(f'Camera {self.camera:.0f} against walk travel {obs_walk:.0f}, take the travel')
                self.camera = obs_walk
            return
        if moved > self._travel_speed_max() * max(now - self.last_time, 0.05):
            return
        screen = self.screen_during(self.last_time, now)
        if screen is None:
            return
        travel = bearing(self.last_position, position)
        observed = (travel - screen) % 360
        if moved >= self.TRAVEL_DISTANCE:
            # A free run: its camera judges cone readings far from the camera of now
            self.travel_camera = observed
            self.travel_age = 0
        elif not self.run:
            self._update_walk_travel_camera(position, now)
        if self.cone_age <= self.CONE_FRAMES:
            # The cone reads: it is the camera, camera_hint() takes a far reading the run backs. The run alone does
            # not turn the camera then: carried by a river the character goes where the joystick does not push
            # (bench 12-03 19:19 at 残迹深涧: the camera taken from the run swung 100-180 deg every frame while the
            # cone read 0-5 deg the whole time)
            return
        if self.camera is not None and moved >= self.TRAVEL_DISTANCE \
                and abs(angle_diff(observed, self.camera)) > self.TRAVEL_FLIP:
            # No cone, and a free run the opposite way of the camera: the camera was taken from a flipped reading
            logger.info(f'Camera {self.camera:.0f} against the travel {observed:.0f}, take the travel')
            self.camera = observed
            return
        if self.camera is None:
            self.camera = observed
            self.camera_learnt = 1
            return
        diff = angle_diff(observed, self.camera)
        if (self.camera_learnt >= 2 or self.cone_last is not None) and abs(diff) > self.LEARN_OUTLIER:
            return
        weight = 0.6 if self.camera_learnt < 2 else 0.35
        self.camera = (self.camera + weight * diff) % 360
        self.camera_learnt += 1

    """
    Decision
    """

    def _steer(self, target_bearing, run, now, age=0.):
        camera = 0. if self.camera is None else self.camera
        screen = (target_bearing - camera) % 360
        if not self.down or self.steer_bearing is None:
            turn = 180.
        else:
            turn = abs(angle_diff(screen, (self.steer_bearing - self.steer_camera) % 360))
        if turn > 3 or run != self.run:
            self.steer_time = now
            self.steer_effect = now + age + self.motion.INPUT_LAG
            self._history(self.steer_effect, screen)
        if self.last_screen is None or abs(angle_diff(screen, self.last_screen)) > 20:
            # A genuinely new direction, the stall timer starts again; re-pressing the same direction
            # after a predictive release or retouch must keep stall progress intact.
            self.best_time = now
        if not self.down:
            self.down_time = now
            self.down_position = self.last_position
        self.down = True
        self.steer_bearing = target_bearing
        self.steer_camera = camera
        self.last_screen = screen
        self.run = run
        return Command('steer', bearing=target_bearing, run=run, camera=camera)

    def _release(self, age=0.):
        self.down = False
        self.steer_bearing = None
        self._history((self.last_time or 0.) + age + self.motion.INPUT_LAG, None)
        return Command('release')

    def _history(self, effect, screen):
        history = self.screen_history
        while history and history[-1][0] >= effect:
            history.pop()
        history.append((effect, screen))
        del history[:-8]

    def timeout(self):
        """
        Seconds allowed: twice the travel time from the first fix, and some margin
        """
        if self.waypoint.timeout is not None:
            return self.waypoint.timeout
        if self.start_distance is None:
            return 30.
        speed = self.motion.RUN_SPEED if self.waypoint.speed == 'run' else self.motion.WALK_SPEED
        if getattr(self.motion, 'ADAPTIVE_SPEED', False) and self.speed_est is not None and self.speed_est >= 1.5:
            speed = min(speed, self.speed_est)
        return 10. + 2. * self.start_distance / speed

    def step(self, position, now, age=0.15, local=True):
        """
        Args:
            position: (x, z) of the minimap, None if unknown
            now: Time of the frame the position comes from
            age: Seconds from the frame to the command reaching the device (processing)
            local: False if the tracker found the position again by a global search, a discontinuity

        Returns:
            Command:
        """
        if self.start_time is None:
            self.start_time = now
        self.cone_age += 1
        self.travel_age += 1
        if position is None:
            return self._step_unknown(now)

        # Discontinuity: a fix that the motion cannot explain, or a meaningful
        # global relocalisation. A global fix at essentially the same position
        # is only a tracker recovery and must not release the joystick.
        speed_max = self._speed_max()
        if self.last_position is not None:
            dt = max(now - self.last_time, 0.)
            jump = distance(self.last_position, position)
            global_relocalisation = (not local and jump > self.GLOBAL_FIX_SAME_POSITION_TOLERANCE)
            if global_relocalisation or jump > speed_max * dt + self.DISCONTINUITY_MARGIN:
                logger.warning(f'Position jumped {jump:.1f}m in {dt:.2f}s, release')
                self.last_position, self.last_time = position, now
                self.fix_history.clear()
                self.speed = 0.
                self.best = None
                self.settling = False
                if self.down:
                    return self._release()
                return Command('wait')

        self.learn(position, now)
        # Nothing pushed the character before the first fix, it stands
        moved = self.down
        if self.last_position is not None:
            dt = now - self.last_time
            step = distance(self.last_position, position)
            moved = step >= self.STILL_DISTANCE
            if 0 < dt <= 1.5:
                self.speed = step / dt
                self.interval = 0.7 * self.interval + 0.3 * dt
                if self.down and not self.settling and 0.8 <= self.speed <= speed_max:
                    self.speed_est = self.speed if self.speed_est is None else 0.65 * self.speed_est + 0.35 * self.speed
            else:
                self.speed = 0.
        self.last_position, self.last_time = position, now
        self.fix_history.append((now, position))
        del self.fix_history[:-6]

        target = self.waypoint.position
        remain = distance(position, target)
        target_bearing = bearing(position, target)
        if self.start_distance is None:
            self.start_distance = remain
        if not self.end and remain <= 7.5:
            if self.last_via_bearing is not None:
                self.via_orbit_sweep += abs(angle_diff(target_bearing, self.last_via_bearing))
            self.last_via_bearing = target_bearing
        else:
            self.via_orbit_sweep = 0.
            self.last_via_bearing = None

        # Arrive (or break out of a >=150 deg mounted orbit loop around an unpinned intermediate via point)
        if remain <= self.threshold or (
            not self.end and self.waypoint.threshold is None and remain <= 6.5 and self.via_orbit_sweep >= 150.
        ):
            if not self.end:
                return Command('arrive')
            if self.down:
                self.settling = True
                self.settle_remain = remain
                return self._release()
            if not moved:
                return Command('arrive')
            return Command('wait')
        if self.settling:
            # Released before the target, wait until the character stands, then go on. One that goes on away
            # from the target did not take the release: steer it again (bench 12-03 07:28: a mount ran on 78 m
            # at 7.8 m/s after the release, the walk waited for it to stop)
            if moved and remain <= self.settle_remain + self.SETTLE_DRIFT:
                return Command('wait')
            if moved:
                logger.info(f'Goto {self.waypoint}: goes on {remain - self.settle_remain:.1f}m after the release, '
                            f'steer again')
            self.settling = False

        # Timeout
        if now - self.start_time > self.timeout():
            if remain <= self.waypoint.blocked_threshold:
                logger.info(f'Goto {self.waypoint}: timeout at {remain:.1f}m, within blocked_threshold')
                self.down = False
                return Command('arrive')
            logger.warning(f'Goto {self.waypoint} timeout')
            return Command('timeout')

        # The game ignored the touch: lift and touch again, the next frame steers
        if self.down and self.down_position is not None and self.retouches < self.RETOUCH_MAX \
                and now - self.down_time >= self.RETOUCH_TIME \
                and distance(self.down_position, position) < self.RETOUCH_DISTANCE:
            self.retouches += 1
            logger.info(f'The character does not move, touch the joystick again ({self.retouches}/{self.RETOUCH_MAX})')
            return self._release()

        # Stall
        stall_time = getattr(self.motion, 'STALL_TIME', self.STALL_TIME)
        if self.best is None or remain < self.best - self.STALL_PROGRESS:
            self.best, self.best_time = remain, now
            self.predictive_stops = 0
            if remain > 3.0:
                self.approach_bearing = None
                self.overshot = False
            if self.jump_best is not None and remain < self.jump_best - self.JUMP_RESET_PROGRESS:
                self.jumps = 0
                self.jump_best = None
        elif self.down and now - self.best_time > stall_time and now - self.down_time > stall_time:
            if remain <= self.waypoint.blocked_threshold:
                logger.info(f'Goto {self.waypoint}: blocked at {remain:.1f}m, close enough')
                self.down = False
                return Command('arrive')
            if self.jumps >= self.JUMP_MAX or not self.motion.JUMP:
                logger.warning(f'Goto {self.waypoint} stuck at {remain:.1f}m after {self.jumps} jumps')
                return Command('stuck')
            self.jumps += 1
            self.jump_best = self.best
            self.best_time = now
            logger.info(f'No progress, jump ({self.jumps}/{self.JUMP_MAX})')
            return Command('jump', bearing=target_bearing, run=self.run, camera=self.steer_camera or 0.)

        # Predictive stop at the end point. Released now, the character goes on for the age of the fix and the
        # input lag, then coasts; not released, it goes on for another frame interval at least.
        # Only coast-brake while actually moving: a standstill character (speed < 0.5) has zero momentum,
        # and firing predictive stop while blocked within `threshold + coast` caused steer/release oscillation.
        # If the character actually crossed past the target (bearing flipped >90 deg), re-arm predictive braking
        # with an overshoot damping margin instead of disabling braking and ping-ponging across small thresholds.
        if (
            self.end
            and self.approach_bearing is not None
            and abs(angle_diff(target_bearing, self.approach_bearing)) > 90.
        ):
            self.predictive_stops = 0
            self.approach_bearing = target_bearing
            self.overshot = True
        if (
            self.end
            and self.down
            and self.speed >= 0.5
            and self.predictive_stops < 2
            and self.steer_bearing is not None
            and abs(angle_diff(target_bearing, self.steer_bearing)) <= 45.
        ):
            coast = self.motion.COAST_RUN if self.run else (
                self.motion.COAST_WALK + (0.35 if self.overshot else 0.)
            )
            if self.run and getattr(self.motion, 'ADAPTIVE_SPEED', False) and self.speed_est is not None:
                coast = max(coast, 0.28 * self.speed_est)
            stop_now = remain - self.speed * (age + self.motion.INPUT_LAG) - coast
            stop_next = stop_now - self.speed * self.interval
            if stop_next < -self.threshold or (abs(stop_now) <= self.threshold and abs(stop_next) >= abs(stop_now)):
                self.settling = True
                self.settle_remain = remain
                self.predictive_stops += 1
                self.approach_bearing = target_bearing
                return self._release()
        # Run far away, walk the last metres so a frame interval of travel stays within the threshold.
        # Full-speed ground mounts (~8 m/s at >=30% satiety) have a ~4.8m run turning radius (>3.5m via threshold),
        # so throttle down to inner-ring walk tilt on sharp close-range turns or tangential orbits around vias.
        run = self.waypoint.speed == 'run' and (not self.end or remain > self.walk_distance())
        if run and not self.end and self.motion.RUN_SPEED > 6.5 and remain <= 7.5:
            sharp_steer = (
                self.steer_bearing is not None
                and (
                    abs(angle_diff(target_bearing, self.steer_bearing)) >= 50.
                    or (remain <= 6.2 and abs(angle_diff(target_bearing, self.steer_bearing)) >= 22.)
                )
            )
            tangential_orbit = False
            if len(self.fix_history) >= 2:
                prev_pos = self.fix_history[-2][1]
                if distance(prev_pos, position) >= 0.35:
                    travel_b = bearing(prev_pos, position)
                    tangential_orbit = abs(angle_diff(target_bearing, travel_b)) >= 42.
            if sharp_steer or tangential_orbit:
                run = False
        return self._steer(target_bearing, run, now, age=age)

    def walk_distance(self):
        """
        Distance from the target where running stops: one frame interval and the lag at run speed, the coasting
        """
        motion = self.motion
        run_speed = motion.RUN_SPEED
        coast = motion.COAST_RUN
        if getattr(motion, 'ADAPTIVE_SPEED', False) and self.speed_est is not None:
            run_speed = max(run_speed, self.speed_est)
            coast = max(coast, 0.28 * self.speed_est)
        return max(self.WALK_DISTANCE,
                   run_speed * (self.interval + motion.INPUT_LAG + 0.15) + coast + self.threshold)

    def _step_unknown(self, now):
        last = self.last_time if self.last_time is not None else self.start_time
        if now - last > self.LOST_TIMEOUT:
            logger.warning(f'Goto {self.waypoint}: no position for {now - last:.1f}s')
            return Command('lost')
        if self.down and now - last > self.DEADMAN:
            logger.info('No fresh position, release the joystick')
            return self._release()
        return Command('wait')
