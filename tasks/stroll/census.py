"""
What a sweep saw on the way, for the other tasks: config/<config name>.census.json (ConfigFile 'census').

Per map, rows [kind, x, z, first seen, last seen, times seen, object id]. Kinds:
- 'chest': a closed field chest by the chest indicator of the world HUD (tasks/chest/indicator.py), where it was
  estimated from the distance under the indicator and its bearing on screen (the estimates scatter by 10-15 m, their
  mean converges: live 12-04, rows seen 14-17 times lay 1-3 m from a chest of the data). A sighting within
  CENSUS_SNAP metres of a one-time chest of the map data is that chest (its object id, still closed); the others
  are merged within CENSUS_MERGE metres, object id 0: random chests, placed by the server and in no table, where
  the Chest task can look for them (the weekly 开启10个野外随机宝箱).
- 'special_kibo': 稀有奇波, the purple icon on the world-HUD minimap (not drawn on the big map).
- 'rare_kibo': 珍迹奇波, the big-map marker world_filter_mark type 97 ("出现了非常稀有的奇波"), and only when
  the 扫描珍迹 switch is on. Types 92 / 99 are not recorded from the big map.
  The owner's rule: neither is attacked (special_kibo_near() is the check). Wild eggs (91) are not recorded: their
  white icon matches plain ground on the big map (offline 12-04, 0.75 on grass).

    census = Census(ConfigFile(self.config, 'census'))
    census.add(100000, 'chest', (x, z))
    census.save()
    rows = census.rows(100000, 'chest', since=time.time() - 86400)
"""
import math
import time
from datetime import datetime, timedelta

from tasks.map.route.record import DAILY_RESET_HOUR, SERVER_TZ

# Metres within which a sighting is a chest of the data, or else the row already there
CENSUS_SNAP = 10.
CENSUS_MERGE = 20.
# Big-map marker types recorded by the optional 珍迹 scan. 稀有奇波 is not among them.
KIBO_KINDS = {97: 'rare_kibo'}
# Kinds that are never attacked
PROTECTED_KINDS = ('special_kibo', 'rare_kibo')
# Metres around a protected kibo where nothing is fought
PROTECTED_M = 40.


def server_date(now=None) -> str:
    """
    Server calendar date (`YYYY-MM-DD`) whose day boundary is the 04:00 UTC+8 daily reset.
    For example, 03:59 UTC+8 belongs to the previous day and 04:00 UTC+8 begins the new server day.
    """
    ts = time.time() if now is None else float(now)
    shifted = datetime.fromtimestamp(ts, SERVER_TZ) - timedelta(hours=DAILY_RESET_HOUR)
    return shifted.strftime('%Y-%m-%d')


def hours_since_daily_reset(now=None) -> float:
    """Elapsed hours in `[0.0, 24.0)` since the most recent 04:00 UTC+8 daily reset."""
    ts = time.time() if now is None else float(now)
    shifted = datetime.fromtimestamp(ts, SERVER_TZ) - timedelta(hours=DAILY_RESET_HOUR)
    return shifted.hour + shifted.minute / 60.0 + shifted.second / 3600.0


class Census:
    def __init__(self, file):
        """
        Args:
            file (ConfigFile): config/<config>.census.json
        """
        self.file = file
        data = file.load() if file.exists() else {}
        # Plane id -> rows [kind, x, z, first, last, count]
        self.planes = {int(k): v for k, v in data.get('planes', {}).items()}
        # Last server date (04:00 UTC+8 day) whose first-wave 5x shiny sweep completed, '' if never
        self.first_wave_date: str = str(data.get('first_wave_date', '') or '')
        self.first_wave_at: int = int(data.get('first_wave_at', 0) or 0)

    def add(self, plane, kind, position, now=None, ref=0):
        """
        A sighting of a kind at a position.

        Args:
            ref (int): Object id of the thing of the map data it is, 0 if none: rows of an object merge by its id and
                keep its position, the others by distance with the mean of the sightings

        Returns:
            bool: If it is a new row
        """
        now = int(time.time() if now is None else now)
        rows = self.planes.setdefault(int(plane), [])
        # A rim projection moves with the player. Keep a trail of protection points rather than
        # dragging a 20 m average away from earlier sightings. Reports use independent HUD tracks.
        projection = kind == 'special_kibo' and not ref
        merge = 4. if projection else CENSUS_MERGE
        for row in rows:
            if row[0] != kind or row[6] != ref:
                continue
            if ref or math.hypot(row[1] - position[0], row[2] - position[1]) <= merge:
                count = row[5]
                if not ref and not projection:
                    # The mean of the sightings, the estimate is off by a few metres each time
                    row[1] = round((row[1] * count + position[0]) / (count + 1), 1)
                    row[2] = round((row[2] * count + position[1]) / (count + 1), 1)
                row[4] = now
                row[5] = count + 1
                return False
        rows.append([kind, round(position[0], 1), round(position[1], 1), now, now, 1, int(ref)])
        return True

    def rows(self, plane, kind=None, since=0):
        """
        Returns:
            list[list]: Rows of a map, of a kind if given, last seen since `since`
        """
        return [row for row in self.planes.get(int(plane), [])
                if (kind is None or row[0] == kind) and row[4] >= since]

    def near(self, plane, position, kinds, metres, since=0):
        """
        Returns:
            list | None: The nearest row of the kinds within `metres` of a position, last seen since `since`
        """
        best, best_d = None, metres
        for row in self.rows(plane, since=since):
            if row[0] not in kinds:
                continue
            d = math.hypot(row[1] - position[0], row[2] - position[1])
            if d <= best_d:
                best, best_d = row, d
        return best

    def first_wave_done(self, now=None) -> bool:
        """True if today's post-04:00 UTC+8 first-wave 5x shiny sweep has already been recorded."""
        return bool(self.first_wave_date) and self.first_wave_date == server_date(now)

    def mark_first_wave_done(self, now=None) -> str:
        """Record today's post-04:00 first-wave sweep as completed and return the server date."""
        ts = time.time() if now is None else float(now)
        self.first_wave_date = server_date(ts)
        self.first_wave_at = int(ts)
        return self.first_wave_date

    def reset_first_wave(self):
        """Clear the stored first-wave completion record."""
        self.first_wave_date = ''
        self.first_wave_at = 0

    def save(self):
        payload = {'planes': {str(k): v for k, v in sorted(self.planes.items())}}
        if self.first_wave_date:
            payload['first_wave_date'] = self.first_wave_date
        if self.first_wave_at:
            payload['first_wave_at'] = self.first_wave_at
        self.file.save(payload)


def special_kibo_near(config, plane, position, metres=PROTECTED_M, since=0):
    """
    The check of the owner's rule: a special or rare kibo (异色 / 珍迹) seen within `metres` of a position.

    Args:
        config (Config | str): The config or its name, the census is config/<config>.census.json
        plane (int): MapPlane id
        position (tuple[float, float]): World (x, z)
        metres (float):
        since (float): Unix time, sightings older than it do not count (the server moves them)

    Returns:
        tuple[str, float, float, int] | None: The nearest one (kind, x, z, unix time last seen), None if none
    """
    from module.config.config_file import ConfigFile
    row = Census(ConfigFile(config, 'census')).near(plane, position, PROTECTED_KINDS, metres, since=since)
    if row is None:
        return None
    return row[0], row[1], row[2], row[4]
