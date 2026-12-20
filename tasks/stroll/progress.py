"""
Progress of a sweep (全图逛街), kept next to the config: config/<config name>.stroll.json (ConfigFile 'stroll').

Per map: the plan and its key, the legs done or failed, where 集中 was used and the polylines walked (the fixes of the
minimap), where stops failed, the round (the plan, then one more plan for what the first one missed). What a map has
swept is computed from the scans (集中 on) or the walked polylines (off) whenever it is asked, so a change of the
radius counts again. A rerun goes on from the first leg not done; a new plan key (a landing activated, other game
data, another radius or mode) plans what is left anew.

A sweep starts with the first run after the last one finished, and ends when every map of it is DONE.

    progress = StrollProgress(ConfigFile(self.config, 'stroll'))
    state = progress.plane(100000)
    progress.add_scan(100000, (x, z))
    progress.save()
"""
import math
import time

import numpy as np

from tasks.stroll.ground import map_ground
from tasks.stroll.planner import StrollPlan

# Rounds of a map: the plan, the plan for what the first missed, done
FIRST, REPLAN, DONE = 1, 2, 3
# Metres between two fixes kept in the track, and the step that starts a new polyline (a teleport, a fix found again
# far away): the ground between them was not walked
TRACK_STEP = 4.
TRACK_GAP = 30.
# A leg's result
LEG_DONE = 'done'


class StrollProgress:
    def __init__(self, file):
        """
        Args:
            file (ConfigFile): config/<config>.stroll.json
        """
        self.file = file
        data = file.load() if file.exists() else {}
        # Unix time the sweep started, 0 if none is going on; when the last one finished
        self.started = data.get('started', 0)
        self.finished = data.get('finished', 0)
        # Radius and mode the sweep runs with
        self.radius = data.get('radius', 0.)
        self.scan = bool(data.get('scan', True))
        # Plane id -> its state (dict, as stored)
        self.planes = {int(k): v for k, v in data.get('planes', {}).items()}
        # Teleport ids found activated (they stay so), and the ones found locked -> unix time until which they count
        self.activated = set(int(k) for k in data.get('activated', []))
        self.locked = {int(k): v for k, v in data.get('locked', {}).items()}

    def save(self):
        self.file.save({
            'started': self.started, 'finished': self.finished, 'radius': self.radius, 'scan': int(self.scan),
            'planes': {str(k): v for k, v in sorted(self.planes.items())},
            'activated': sorted(self.activated), 'locked': {str(k): v for k, v in sorted(self.locked.items())},
        })

    """
    The sweep
    """

    @property
    def running(self):
        return bool(self.started) and not self.finished

    def needs_daily_reset(self, now=None):
        """Whether this unfinished sweep belongs to the previous server day.

        The game refreshes wild kibo at 04:00 (UTC+8), so an interrupted sweep
        must not carry its coverage into the next server day.  The check is
        intentionally made when a task starts; it does not mutate the saved
        record until the caller starts the new sweep.
        """
        if not self.running:
            return False
        from tasks.stroll.census import server_date

        current = time.time() if now is None else now
        return server_date(self.started) != server_date(current)

    def start(self, radius, scan, now=None):
        """
        Begin a sweep: the maps start over, what is known of the teleports stays
        """
        self.started = int(time.time() if now is None else now)
        self.finished = 0
        self.radius = float(radius)
        self.scan = bool(scan)
        self.planes = {}

    def finish(self, now=None):
        self.finished = int(time.time() if now is None else now)

    """
    One map
    """

    def plane(self, plane):
        """
        Returns:
            dict: State of a map: 'round', 'key', 'plan', 'legs' (index -> result), 'scans' [[x, z, t]], 'track'
                [[[x, z], ...]], 'failed' [[x, z]], 'seconds' walking, 'planned' (the first plan's numbers)
        """
        plane = int(plane)
        if plane not in self.planes:
            self.planes[plane] = {'round': FIRST, 'key': '', 'plan': None, 'legs': {}, 'scans': [], 'track': [],
                                  'failed': [], 'seconds': 0., 'planned': {}, 'done': 0, 'given_up': 0}
        return self.planes[plane]

    def is_done(self, plane):
        return self.plane(plane)['round'] >= DONE

    def set_plan(self, plane, plan):
        """
        A new plan for the map: its legs start over, what was swept stays
        """
        state = self.plane(plane)
        state['key'] = plan.key
        state['plan'] = plan.to_json()
        state['legs'] = {}
        # An initial empty plan can be superseded when the teleport recheck finds a landing.
        if not state['planned'] or (plan.legs and not state['planned'].get('legs')):
            state['planned'] = {'swept': round(plan.share, 4), 'swept_of_coverable': round(plan.coverable_share, 4),
                                'metres': round(plan.length), 'seconds': round(plan.seconds),
                                'legs': len(plan.legs), 'teleports': plan.teleports}

    def plan(self, plane):
        """
        Returns:
            StrollPlan | None: The plan stored for the map
        """
        data = self.plane(plane)['plan']
        return StrollPlan.from_json(data) if data else None

    def next_round(self, plane):
        state = self.plane(plane)
        state['round'] = min(state['round'] + 1, DONE)
        state['plan'] = None
        state['key'] = ''
        state['legs'] = {}

    def leg_state(self, plane, index):
        return self.plane(plane)['legs'].get(str(index), '')

    def set_leg(self, plane, index, result):
        """The result of a leg of the plan; legs done and given up are counted over the rounds of the sweep"""
        state = self.plane(plane)
        state['legs'][str(index)] = result
        key = 'done' if result == LEG_DONE else 'given_up'
        state[key] = state.get(key, 0) + 1

    def next_leg(self, plane):
        """
        Returns:
            int: Index of the first leg not done or failed, the number of legs if none is left, -1 without a plan
        """
        state = self.plane(plane)
        plan = state['plan']
        if not plan:
            return -1
        for k in range(len(plan['legs'])):
            if str(k) not in state['legs']:
                return k
        return len(plan['legs'])

    def add_seconds(self, plane, seconds):
        state = self.plane(plane)
        state['seconds'] = round(state['seconds'] + seconds, 1)

    """
    What was swept
    """

    def add_scan(self, plane, position, now=None):
        """集中 was used at a position"""
        now = int(time.time() if now is None else now)
        self.plane(plane)['scans'].append([round(position[0], 1), round(position[1], 1), now])

    def add_fix(self, plane, position):
        """
        A fix of the minimap while walking: kept every TRACK_STEP metres, a new polyline after a jump of TRACK_GAP
        """
        track = self.plane(plane)['track']
        point = [round(position[0], 1), round(position[1], 1)]
        if track and track[-1]:
            last = track[-1][-1]
            step = math.hypot(point[0] - last[0], point[1] - last[1])
            if step < TRACK_STEP:
                return
            if step > TRACK_GAP:
                track.append([point])
                return
            track[-1].append(point)
            return
        track.append([point])

    def break_track(self, plane):
        """The next fix starts a new polyline (a teleport)"""
        track = self.plane(plane)['track']
        if track and track[-1]:
            track.append([])

    def add_failed(self, plane, position):
        """A stop the walk did not get to: no new stop near it in this sweep"""
        self.plane(plane)['failed'].append([round(position[0], 1), round(position[1], 1)])

    def failed(self, plane):
        return [tuple(p) for p in self.plane(plane)['failed']]

    def scans(self, plane):
        return [(p[0], p[1]) for p in self.plane(plane)['scans']]

    def track(self, plane):
        return [[tuple(p) for p in line] for line in self.plane(plane)['track'] if line]

    def swept(self, plane, radius, scan):
        """
        Returns:
            np.ndarray: bool on the coverage grid of the map: the discs of the scans (集中 on) or of the polylines
                walked (off)
        """
        ground = map_ground(plane)
        if scan:
            return ground.discs(self.scans(plane), radius)
        return ground.sweep(self.track(plane), radius)

    def share(self, plane, radius, scan):
        """
        Returns:
            float: Part of the map's ground swept, 0 to 1
        """
        ground = map_ground(plane)
        return ground.share(self.swept(plane, radius, scan))

    """
    Teleports
    """

    def teleport_known(self, teleport, now=None):
        """
        Returns:
            bool | None: True if found activated, False if found locked since the last daily reset, None if unknown
        """
        if teleport.id in self.activated:
            return True
        until = self.locked.get(teleport.id)
        if until is not None and until > (time.time() if now is None else now):
            return False
        return None

    def set_teleport(self, teleport, activated, now=None):
        from tasks.map.route.record import next_daily_reset
        now = time.time() if now is None else now
        if activated:
            self.activated.add(teleport.id)
            self.locked.pop(teleport.id, None)
        else:
            self.activated.discard(teleport.id)
            self.locked[teleport.id] = int(next_daily_reset(now))


def swept_mask(ground, scans, track, radius, scan):
    """What scans or polylines sweep, for a run that is not stored (tests, the planner's check)"""
    if scan:
        return ground.discs(scans, radius)
    return ground.sweep(track, radius) if track else np.zeros(ground.shape, bool)
