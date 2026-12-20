"""
The big map (冒险地图): open it, choose the map, see where it looks, teleport.

    from tasks.map.bigmap.bigmap import BigMap
    from tasks.map.keywords import Teleport

    teleport = Teleport.find('狼嚎平原·星脉节点')
    if self.teleport(teleport):
        tracker.set_plane(teleport.arrival_plane, teleport.landing)

The map opens on the map the player is on, centred on the player, at MapPlane.enter_scale with the slider
knob in the middle. Selecting a marker centres it on screen and opens its detail on the right: the title
(Teleport.cn), the map name, and 传送 for an activated teleport, 追踪 for one that is not. A tap on the empty
map opens 标记点 instead, to place a marker of one's own. Dragging moves the map 2/3 of the finger's way,
markers far from the player show up a few seconds after the map opens, unexplored regions are black fog.
Other maps are chosen on the world map (世界地图).
"""
import numpy as np

from alasio.base.exception import GameStuckError
from alasio.base.timer import Timer
from alasio.ext.cache import cached_property
from alasio.logger import logger

from assets.base.popup.asset import POPUP_CANCEL, POPUP_CONFIRM
from assets.map.bigmap.asset import (
    BIGMAP_DETAIL_CHECK,
    BIGMAP_GOTO_WORLD,
    BIGMAP_MARK_CHECK,
    BIGMAP_PLANE_100000,
    BIGMAP_PLANE_101000,
    BIGMAP_PLANE_200000,
    BIGMAP_PLANE_HOME,
    BIGMAP_TELEPORT,
    BIGMAP_TRACK,
    BIGMAP_UNTRACK,
    BIGMAP_ZOOM_KNOB,
    WORLDMAP_CHECK,
)
from module.base.button import ClickButton, get_button
from module.exception import ScriptError
from module.ocr.keyword import normalize
from module.ocr.ocr import Ocr
from tasks.base.page import (
    MAIN_GOTO_BIGMAP,
    Page,
    page_bigmap,
    page_bigmap_detail,
    page_bigmap_mark,
    page_main,
    page_worldmap,
)
from tasks.base.ui import UI
from tasks.map.keywords import MapPlane, Teleport
from tasks.map.bigmap.markers import overlays
from tasks.map.bigmap.track import bigmap_tracked_edge
from tasks.map.bigmap.view import (
    SCREEN_CENTRE, BigmapView, NodeIcon, default_scale, find_player, fog_ratio, locate_labels, locate_texture)

# Map name at the top centre of the big map, its row only: the name is drawn over the map, an area label of the
# map can lie under it (live: "新风障山坞", "新幢谷坞" near 风障山坞)
OCR_PLANE = Ocr((572, 32, 708, 58), name='OCR_BIGMAP_PLANE')
# Reads of the map name, the map moved by PLANE_DRAG screen px in between, before the name counts as unreadable
PLANE_READS = 3
PLANE_DRAG = (0, 150)
# Reads in a row of the map just chosen on the world map that may stay unreadable
PLANE_UNKNOWN = 3
# Times another map may open after choosing one on the world map before giving up
PLANE_SWITCHES = 3
# Zoom (percent of the slider) a goto falls back to when the map does not scroll to its target
GOTO_ZOOM_OUT = 15
# Simple nodes (MarkerType 44 简易节点) have visibility zoom=(33, 100) and disappear at 15%:
# keep their fallback zoom above 33% so cross-map teleports never misread activated simple nodes as locked.
SIMPLE_NODE_ZOOM_OUT = 40
# Taps on the minimap, BIGMAP_OPEN_INTERVAL s apart, before the big map counts as not available here
BIGMAP_OPEN_TAPS = 3
BIGMAP_OPEN_INTERVAL = 2.5
# Screen px around the point of a view predicted under the fog where the icon of a teleport is looked for
PREDICTED_ICON_RADIUS = 100
# Title of the detail panel, left aligned after the marker icon, wide enough for the longest name
OCR_TITLE = Ocr((945, 28, 1255, 64), name='OCR_BIGMAP_TITLE')
# Area labels written on the map
OCR_LABELS = Ocr((0, 0, 1280, 720), name='OCR_BIGMAP_LABELS')
# Area names on the world map
OCR_WORLDMAP = Ocr((260, 120, 1100, 640), name='OCR_WORLDMAP')

# Where a marker can be tapped, away from the buttons of the big map
MAP_TAP_AREA = (160, 110, 1100, 600)
# Last resort near the edges of the map, where it cannot be dragged further (above bottom zoom bar at y=661)
MAP_TAP_AREA_WIDE = (150, 75, 1170, 645)
# Where drags start and end, clear of the pinned-marker bands at all four edges
DRAG_AREA = (150, 145, 1135, 575)
# The map moves this much of the finger's way
DRAG_RATIO = 2 / 3
# Where a drag that did not move the map starts again, from the centre of DRAG_AREA
DRAG_RETRY_SHIFT = ((-180, -110), (180, 110), (180, -110), (-180, 110))
# The map is under the fog of war if this much of it is black
FOG_MIN = 0.3
# Drags to look around when the map shows nothing but fog, how far the content moves in screen px:
# east, south, west, north of the first view
BLIND_DRAGS = ((-600, 0), (0, -300), (600, 0), (600, 0), (0, 300), (0, 300), (-600, 0), (-600, 0))
# Slider knob x: 501 at the smallest zoom, 779 at the largest, the map opens in the middle
ZOOM_KNOB_DEFAULT = 640
ZOOM_KNOB_MIN = 501
ZOOM_KNOB_MAX = 779
ZOOM_KNOB_Y = 661
# Screen px per texture px of 新芽山谷 at the two ends of the slider and where the map opens
ZOOM_SCALE_MIN = 0.168
ZOOM_SCALE_MAX = 0.922
ZOOM_SCALE_DEFAULT = 0.5438
# A teleport not found on the map this many times in a row is taken as locked for the run
TELEPORT_MISSES = 2
# Visual classification thresholds on the matched node sprite's crystal (B - R, B) and white base luminance
ICON_ACTIVATED_BR = 115
ICON_ACTIVATED_B = 190
ICON_ACTIVATED_WHITE = 180
ICON_LOCKED_BR = 100
ICON_LOCKED_B = 175
ICON_LOCKED_WHITE = 170


def is_teleport_title(text, teleport):
    """
    The detail title is the teleport's name, the whole of it: '夏露露村' is the node of 新芽山谷 that goes
    to the village, '夏露露村·星脉节点' the one in the village.

    Args:
        text (str): OCR of the detail title
        teleport (Teleport):
    """
    return bool(text) and normalize(text) == normalize(teleport.cn)


def is_icon_covered(image, view, point):
    """
    A node icon the match does not see may still be there, under something else: the player's arrow when the
    player stands on the node, or another marker drawn over it. The texture tells that something is drawn there.

    Args:
        image (np.ndarray): Screenshot, RGB
        view (BigmapView | None):
        point (tuple[float, float]): Where the icon should be

    Returns:
        bool:
    """
    arrow = find_player(image)
    if arrow is not None and np.hypot(arrow[0] - point[0], arrow[1] - point[1]) <= 30:
        return True
    if view is None:
        return False
    for _, (x1, y1, x2, y2) in overlays(image, view):
        if x1 - 8 <= point[0] <= x2 + 8 and y1 - 8 <= point[1] <= y2 + 8:
            return True
    return False


def _teleport_icon_file(kind):
    if isinstance(kind, Teleport):
        return kind.icon_file
    for teleport in Teleport.instances.values():
        if teleport.kind == kind and teleport.icon_file:
            return teleport.icon_file
    return ''


def classify_teleport_icon(image, point, kind):
    """
    Classify a teleport icon drawn on the big map as 'activated', 'locked', or None (not drawn / occluded /
    ambiguous), without clicking it.

    An activated node renders its sprite at full contrast (vivid cyan crystal on a bright white base); a locked
    node renders desaturated and dimmed.

    Args:
        image (np.ndarray): Screenshot of page_bigmap, RGB
        point (tuple[float, float]): Expected screen (x, y) of the icon
        kind (str | Teleport): 'star_node', 'simple_node', or a Teleport instance

    Returns:
        str | None: 'activated', 'locked', or None
    """
    file = _teleport_icon_file(kind)
    if not file:
        return None
    icon = NodeIcon.get(file)
    similarity, centre, idx = icon.match(image, point)
    if similarity < NodeIcon.SIMILARITY or idx < 0:
        return None
    template, _ = icon.templates[idx]
    crystal, white = icon.masks[idx]
    h, w = template.shape[:2]
    x0, y0 = int(round(centre[0] - w / 2)), int(round(centre[1] - h / 2))
    if x0 < 0 or y0 < 0 or x0 + w > image.shape[1] or y0 + h > image.shape[0]:
        return None
    patch = image[y0:y0 + h, x0:x0 + w]
    if not crystal.any() or not white.any():
        return None
    r = patch[..., 0].astype(np.int16)
    b = patch[..., 2].astype(np.int16)
    br = float((b - r)[crystal].mean())
    blue = float(b[crystal].mean())
    base = float(patch[white].mean())
    if br >= ICON_ACTIVATED_BR and blue >= ICON_ACTIVATED_B and base >= ICON_ACTIVATED_WHITE:
        return 'activated'
    if br <= ICON_LOCKED_BR and blue <= ICON_LOCKED_B and base <= ICON_LOCKED_WHITE:
        return 'locked'
    return None


def nearest_teleport(plane, position, exclude=(), current=None):
    """
    The teleport landing nearest to a position, for "go to (plane, x, z)".

    Args:
        plane (MapPlane | int | str): Map of the position
        position (tuple[float, float]): World (x, z)
        exclude (iterable[Teleport]): Teleports not to use, e.g. the ones found locked
        current (MapPlane): Map the big map shows, preferred when two teleports land on the same spot

    Returns:
        Teleport | None: None if no teleport lands on that map
    """
    plane = MapPlane.find(plane)
    exclude = set(exclude)
    candidates = [
        t for t in Teleport.instances.values()
        if t.kind != 'gate' and t.landing and t.arrival_plane_id == plane.id and t not in exclude
    ]
    if not candidates:
        return None

    def key(t):
        distance = np.hypot(t.landing[0] - position[0], t.landing[1] - position[1])
        return round(float(distance), 1), current is None or t.plane_id != current.id

    return min(candidates, key=key)


class BigmapUnavailable(Exception):
    """
    The big map does not open from here: inside a building of 弗利斯城邦 (弗利斯领主家, 拍卖行, 对战场馆, the rooms of
    the airship) the minimap shows a texture of its own and a tap on it does nothing. Where the player is, is unknown
    to the big map then.
    """
    pass


class BigMap(UI):
    # Map the big map shows, read by bigmap_plane()
    plane: MapPlane = None
    # Last localisation
    view: BigmapView = None
    # Screen px per texture px when the zoom was set by bigmap_zoom_set(), None at the opening zoom
    bigmap_scale: float = None
    # Teleports found locked during this run of the scheduler, nearest_teleport() skips them
    teleport_locked = set()
    # Teleports not found on the map, by how many times in a row; locked after TELEPORT_MISSES
    teleport_missing = {}
    # Teleports tracked (追踪) by teleport_track(), their icon on the map looks different then
    teleport_tracked = set()

    @cached_property
    def teleports_activated(self):
        # Teleports confirmed activated in this run or loaded from TeleportRecord
        return set()

    """
    Map and zoom
    """

    def bigmap_open(self):
        """
        Raises:
            BigmapUnavailable: If the big map does not open after BIGMAP_OPEN_TAPS taps on the minimap

        Pages:
            in: Any
            out: page_bigmap, no marker selected
        """
        self.ui_get_current_page()
        if self.ui_current in (page_bigmap, page_bigmap_detail, page_bigmap_mark, page_worldmap):
            self.ui_ensure(page_bigmap)
            return
        self.ui_goto_main()
        # A tap on the minimap opens the big map, except where it does nothing (inside a building): a few taps, not
        # until GameTooManyClickError
        taps = 0
        unknown_timer = Timer(4.0, count=6)
        self.interval_clear(MAIN_GOTO_BIGMAP, interval=BIGMAP_OPEN_INTERVAL)
        for _ in self.loop():
            if self.ui_page_appear(page_bigmap):
                break
            if self.ui_additional():
                unknown_timer.clear()
                continue
            if not self.is_in_main():
                other_page = next(
                    (
                        p for p in Page.iter_pages()
                        if p != page_main and p.check_button is not None and self.ui_page_appear(p)
                    ),
                    None,
                )
                if other_page is not None:
                    unknown_timer.clear()
                    if other_page in (page_bigmap_detail, page_bigmap_mark, page_worldmap):
                        self.ui_ensure(page_bigmap, skip_first_screenshot=True)
                        return
                    logger.info(f'Bigmap open saw {other_page}, returning to page_main')
                    self.ui_goto_main()
                else:
                    unknown_timer.start()
                    if unknown_timer.reached():
                        logger.warning('Bigmap open stuck on unrecognized overlay (>4s), recovering to page_main')
                        unknown_timer.clear()
                        self.ui_goto_main()
                continue
            unknown_timer.clear()
            if not self.interval_is_reached(MAIN_GOTO_BIGMAP, interval=BIGMAP_OPEN_INTERVAL):
                continue
            if taps >= BIGMAP_OPEN_TAPS:
                self.device.click_record_remove(MAIN_GOTO_BIGMAP)
                logger.warning(f'Bigmap does not open from here after {taps} taps')
                raise BigmapUnavailable(f'The big map does not open from here after {taps} taps')
            self.device.click(MAIN_GOTO_BIGMAP)
            self.interval_reset(MAIN_GOTO_BIGMAP, interval=BIGMAP_OPEN_INTERVAL)
            taps += 1
        self.device.click_record_remove(MAIN_GOTO_BIGMAP)
        self.ui_current = page_bigmap
        # Opened again: at the opening zoom
        self.bigmap_scale = None

    def bigmap_plane(self):
        """
        Returns:
            MapPlane | None: Map the big map shows, from its name at the top centre, matched against the names of
                the top-level maps; None if it does not match one (an area label under it)

        Pages:
            in: page_bigmap
        """
        plane = None
        if 'ocr_single_line' not in OCR_PLANE.__dict__:
            for asset, plane_id in (
                (BIGMAP_PLANE_100000, 100000),
                (BIGMAP_PLANE_101000, 101000),
                (BIGMAP_PLANE_200000, 200000),
                (BIGMAP_PLANE_HOME, 701001),
            ):
                if self.appear(asset):
                    plane = MapPlane.find(plane_id)
                    break
        if plane is None:
            text = OCR_PLANE.ocr_single_line(self.device.image)
            candidates = [p for p in MapPlane.instances.values() if not p.parent_id]
            plane = MapPlane.find_ocr(text, candidates=candidates)
        logger.attr('BigmapPlane', plane)
        self.plane = plane
        return plane

    def bigmap_plane_read(self):
        """
        The map the big map shows. The name stays where it is when the map moves, an area label under it does not:
        an unreadable name is read again after a short drag.

        Returns:
            MapPlane | None: None if still unreadable after PLANE_READS reads

        Pages:
            in: page_bigmap
        """
        for trial in range(PLANE_READS):
            if trial:
                logger.info('Bigmap name unreadable, move the map and read again')
                self._bigmap_drag_counted(*PLANE_DRAG)
                self.view = None
                self.device.screenshot()
            plane = self.bigmap_plane()
            if plane is not None:
                return plane
        return None

    def _worldmap_entry(self, plane):
        """
        Returns:
            ClickButton | None: The area name of the plane on the world map, None if it is not there,
                the world map only shows the unlocked areas

        Pages:
            in: page_worldmap
        """
        name = normalize(plane.cn)
        for result in OCR_WORLDMAP.detect_and_ocr(self.device.image):
            # '新芽山谷NEW' when the area has something new; an icon before the name may be read as a glyph (live 12-04:
            # '人新芽山谷' seen from 弗利斯城邦, so 新芽山谷 was "not on the world map"). No area name contains another
            text = normalize(result.ocr_text).replace('new', '')
            if text == name or (name in text and len(text) - len(name) <= 2):
                return ClickButton(result.box, name=f'WORLDMAP_{plane.id}')
        return None

    def bigmap_plane_set(self, plane):
        """
        Args:
            plane (MapPlane | int | str): 新芽山谷, 弗利斯城邦, 夏露露村, ...

        Returns:
            bool | None: If the big map shows the plane, False if the world map does not have it (locked),
                None if another map keeps opening instead, or the big map does not open from here (inside a
                building of 弗利斯城邦)

        Pages:
            in: Any
            out: page_bigmap
        """
        plane = MapPlane.find(plane)
        logger.info(f'Bigmap plane set: {plane.cn}')
        try:
            self.bigmap_open()
            self._bigmap_unavail_streak = 0
        except BigmapUnavailable:
            streak = getattr(self, '_bigmap_unavail_streak', 0) + 1
            self._bigmap_unavail_streak = streak
            if getattr(self.device, 'is_cloud_web', False):
                if streak == 1 and hasattr(self.device, 'recover_input_stream'):
                    logger.warning('Bigmap unavailable on CloudWeb (streak=1), attempting in-place stream recovery')
                    self.device.recover_input_stream()
                    recover_wait = Timer(2.5, count=4).start()
                    for _ in self.loop():
                        if recover_wait.reached():
                            break
                    try:
                        self.bigmap_open()
                        self._bigmap_unavail_streak = 0
                    except BigmapUnavailable:
                        self._bigmap_unavail_streak = 2
                        raise GameStuckError('CloudWeb input channel unresponsive after stream recovery')
                elif streak >= 2:
                    self._bigmap_unavail_streak = 0
                    raise GameStuckError(f'CloudWeb input channel unresponsive (bigmap failed {streak}x in a row)')
                else:
                    return None
            else:
                if streak >= 4:
                    self._bigmap_unavail_streak = 0
                    raise GameStuckError(f'Bigmap failed to open {streak}x in a row')
                return None
        # Another map, or the name unreadable: choose it on the world map, never switch on an unreadable name
        if self.bigmap_plane_read() == plane:
            return True

        self.ui_goto(page_worldmap)
        entry = None
        # The area names fade in with the world map
        timeout = Timer(3, count=2)
        for _ in self.loop():
            if not self.appear(WORLDMAP_CHECK):
                continue
            if not timeout.started():
                timeout.start()
            entry = self._worldmap_entry(plane)
            if entry is not None or timeout.reached():
                break
        if entry is None:
            logger.warning(f'{plane.cn} is not on the world map')
            self.ui_goto(page_bigmap)
            return False

        unknown = 0
        switches = 0
        for _ in self.loop():
            if self.appear(BIGMAP_GOTO_WORLD):
                current = self.bigmap_plane()
                if current == plane:
                    break
                if current is None:
                    # The map chosen on the world map with its name spoilt, or still fading in: the world map said
                    # which one it is
                    unknown += 1
                    if unknown >= PLANE_UNKNOWN:
                        logger.info(f'Bigmap name unreadable, {plane.cn} as chosen on the world map')
                        self.plane = plane
                        break
                    continue
                unknown = 0
                # Opened another map
                if self.appear_then_click(BIGMAP_GOTO_WORLD, interval=3):
                    switches += 1
                    if switches > PLANE_SWITCHES:
                        logger.warning(f'Bigmap shows {current.cn} after choosing {plane.cn} {switches} times')
                        return None
                    continue
            if self.appear(WORLDMAP_CHECK, interval=3):
                self.device.click(entry)
                continue
        self.view = None
        return True

    def bigmap_zoom_changed(self):
        """
        Returns:
            bool: If the zoom is not the one the map opens with, the slider knob is off the middle.
                The localisation assumes the opening zoom.

        Pages:
            in: page_bigmap
        """
        x = self.bigmap_zoom_knob()
        if x is None:
            logger.warning('Bigmap zoom slider not found')
            return True
        if abs(x - ZOOM_KNOB_DEFAULT) <= 2:
            self.bigmap_scale = None
            return False
        logger.info(f'Bigmap zoom changed, slider knob at {x:.0f}')
        return True

    def bigmap_zoom_knob(self):
        """
        Returns:
            float | None: Screen x of the zoom slider knob, None if not found

        Pages:
            in: page_bigmap
        """
        knob = get_button(BIGMAP_ZOOM_KNOB)
        for _ in self.loop(timeout=3):
            if self.match_template(BIGMAP_ZOOM_KNOB, similarity=0.7):
                return (knob.area[0] + knob.area[2]) / 2
        return None

    def _bigmap_zoom_knob_settled(self):
        """
        Returns:
            float | None: Knob x once two new screenshots agree, the map zooms for a moment after a drag
        """
        last = None
        for _ in self.loop(skip_first=False, timeout=4):
            x = self.bigmap_zoom_knob()
            if x is not None and last is not None and abs(x - last) <= 1:
                return x
            last = x
        return last

    def bigmap_zoom_set(self, percent):
        """
        Zoom out (or in) with the slider, to see more of the map at once. The markers of most types show from 33 %,
        the map opens at 50 %. The scale of the new zoom is measured on the texture, bigmap_locate() then uses it.
        A teleport opens the map again at its own zoom.

        Args:
            percent (float): 0 to 100

        Returns:
            bool: If the new zoom was measured

        Pages:
            in: page_bigmap
            out: page_bigmap
        """
        target = ZOOM_KNOB_MIN + (ZOOM_KNOB_MAX - ZOOM_KNOB_MIN) * percent / 100
        x = None
        for _ in range(3):
            x = self._bigmap_zoom_knob_settled()
            if x is None:
                return False
            if abs(x - target) <= 2:
                break
            self.device.drag((x, ZOOM_KNOB_Y), (target, ZOOM_KNOB_Y), point_random=(0, 0, 0, 0), name='BIGMAP_ZOOM')
            self.device.click_record_remove('BIGMAP_ZOOM')
        else:
            x = self._bigmap_zoom_knob_settled()
        if x is None or abs(x - target) > 3:
            logger.warning(f'Bigmap zoom knob at {x}, not at {target:.0f}')
            return False
        # Linear in the knob, measured on 新芽山谷: 0.168 screen px per texture px at the left end, 0.922 at the right
        ratio = (x - ZOOM_KNOB_MIN) / (ZOOM_KNOB_MAX - ZOOM_KNOB_MIN)
        guess = ZOOM_SCALE_MIN + (ZOOM_SCALE_MAX - ZOOM_SCALE_MIN) * ratio
        guess *= default_scale(self.plane) / ZOOM_SCALE_DEFAULT
        best = None
        for _ in self.loop(timeout=4):
            for factor in (1.0, 0.98, 1.02, 0.96, 1.04):
                view = locate_texture(self.device.image, self.plane, scale=guess * factor)
                if view is not None and (best is None or view.similarity > best.similarity):
                    best = view
            if best is None:
                for factor in (0.94, 0.92, 1.06, 1.08):
                    view = locate_texture(self.device.image, self.plane, scale=guess * factor)
                    if view is not None and (best is None or view.similarity > best.similarity):
                        best = view
            if best is not None:
                break
        if best is None:
            logger.warning(f'Bigmap zoom {percent}% not measured')
            return False
        # If the peak landed at the edge of [0.96, 1.04], step further outward (zoom 15% on 101000 is ~7% off guess)
        extra = (0.94, 0.92) if best.scale <= guess * 0.965 else (
            (1.06, 1.08) if best.scale >= guess * 1.035 else ())
        if extra:
            u, v = self.plane.world_to_map(*best.centre)
            for factor in extra:
                scale = guess * factor
                prior = BigmapView(self.plane, scale, (SCREEN_CENTRE[0] - scale * u, SCREEN_CENTRE[1] - scale * v))
                view = locate_texture(self.device.image, self.plane, scale=scale, prior=prior)
                if view is not None and view.similarity > best.similarity:
                    best = view
        # A finer step around the best one
        u, v = self.plane.world_to_map(*best.centre)
        for factor in (0.99, 1.01):
            scale = best.scale * factor
            prior = BigmapView(self.plane, scale, (SCREEN_CENTRE[0] - scale * u, SCREEN_CENTRE[1] - scale * v))
            view = locate_texture(self.device.image, self.plane, scale=scale, prior=prior)
            if view is not None and view.similarity > best.similarity:
                best = view
        self.bigmap_scale = best.scale
        self.view = best
        logger.info(f'Bigmap zoom {percent}%: {best.px_per_m:.3f} px/m')
        return True

    """
    Localisation
    """

    def bigmap_readable(self, plane):
        """
        If the big map of a plane shows enough of it to be located where it opens: a map never explored is all fog.

        Returns:
            bool:

        Pages:
            in: Any
            out: page_main
        """
        readable = False
        if self.bigmap_plane_set(plane):
            for _ in self.loop(timeout=4):
                if self.bigmap_locate(labels=False) is not None:
                    readable = True
                    break
        logger.attr('BigmapReadable', f'{MapPlane.find(plane).cn}: {readable}')
        self.ui_goto_main()
        return readable

    def bigmap_locate(self, prior=None, labels=True):
        """
        Where the big map looks, on the current screenshot.

        Args:
            prior (BigmapView): Expected view, to search near it
            labels (bool): Fit the area labels if the texture does not match (OCR, ~4 s)

        Returns:
            BigmapView | None:

        Pages:
            in: page_bigmap or page_bigmap_detail, zoom of bigmap_zoom_reset()
        """
        if self.plane is None and self.bigmap_plane() is None:
            return None
        panel = self.appear(BIGMAP_DETAIL_CHECK)
        view = locate_texture(self.device.image, self.plane, scale=self.bigmap_scale, panel=panel, prior=prior)
        if view is None and labels:
            view = locate_labels(
                OCR_LABELS.detect_and_ocr(self.device.image), self.plane, scale=self.bigmap_scale, panel=panel)
        if view is not None:
            self.view = view
        return view

    def _bigmap_drag(self, dx, dy, retry=0):
        """
        Drag the map content by (dx, dy) screen px, as far as one drag goes.

        Args:
            dx, dy: Screen px
            retry (int): A drag that starts on a marker does not move the map, a retry starts elsewhere
                with a shorter drag

        Returns:
            tuple[float, float]: How far the content should have moved
        """
        x1, y1, x2, y2 = DRAG_AREA
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        length = 1.
        if retry:
            sx, sy = DRAG_RETRY_SHIFT[(retry - 1) % len(DRAG_RETRY_SHIFT)]
            cx, cy, length = cx + sx, cy + sy, 0.6
        fx = float(np.clip(dx / DRAG_RATIO, (x1 - x2) * length, (x2 - x1) * length))
        fy = float(np.clip(dy / DRAG_RATIO, (y1 - y2) * length, (y2 - y1) * length))
        # Keep both ends inside the drag area
        cx = float(np.clip(cx, x1 + abs(fx) / 2, x2 - abs(fx) / 2))
        cy = float(np.clip(cy, y1 + abs(fy) / 2, y2 - abs(fy) / 2))
        self.device.drag((cx - fx / 2, cy - fy / 2), (cx + fx / 2, cy + fy / 2), point_random=(0, 0, 0, 0),
                         name='BIGMAP_DRAG')
        return fx * DRAG_RATIO, fy * DRAG_RATIO

    def _bigmap_drag_counted(self, *args, **kwargs):
        """
        A drag of bigmap_goto(). The goto limits its own drags, a scan makes many in a row: keep them out of the
        record of repeated clicks
        """
        moved = self._bigmap_drag(*args, **kwargs)
        self.device.click_record_remove('BIGMAP_DRAG')
        return moved

    def _bigmap_goto_zoom_out(self, zoomed, percent=GOTO_ZOOM_OUT):
        """
        The drags of a goto do not bring the target: the map does not scroll there (live: 弗利斯城邦 explored only in
        part stops scrolling north of a centre at z 140, 贡多洛镇 lies 430 m further). Zoomed out the target is on
        screen without scrolling, once per goto.

        Returns:
            bool: If zoomed out now
        """
        if zoomed or (self.bigmap_scale is not None and self.bigmap_scale <= ZOOM_SCALE_MIN * 1.1):
            return False
        logger.info(f'Bigmap goto: the map does not scroll there, zoom out to {percent}%')
        return self.bigmap_zoom_set(percent)

    def bigmap_goto(self, position, area=MAP_TAP_AREA, drags=8, prior=None, allow_zoom_out=True,
                    zoom_out=GOTO_ZOOM_OUT):
        """
        Drag the big map until a world position is inside an area of the screen.

        Args:
            position (tuple[float, float]): World (x, z) on the current plane
            area (tuple): Screen area
            drags (int): At most
            prior (BigmapView): Where the map is known to look, e.g. the end of the last goto: under the fog of
                war it is the only way to know
            allow_zoom_out (bool): Whether to zoom out to 15% when an edge or drag cap is hit. Must be False
                during marker scans because markers with zoom=(33, 100) (eggs, special/rare kibos) vanish at 15%.

        Returns:
            tuple[float, float] | None: Screen position, None if the map could not be localised
                or the position cannot be brought there

        Pages:
            in: page_bigmap, page_bigmap_detail or page_bigmap_mark
            out: page_bigmap
        """
        logger.info(f'Bigmap goto {position}')
        last = None
        count = 0
        # Target on screen before the last drag, and where the drag should have put it
        moved = None
        expected = None
        retry = 0
        blind = 0
        zoomed = False
        recovery = False
        for _ in self.loop():
            # A panel open on the right turns a drag into a tap that closes it
            if self.appear(BIGMAP_DETAIL_CHECK) or self.appear(BIGMAP_MARK_CHECK):
                self.ui_goto(page_bigmap)
                last = None
                recovery = False
                continue
            # Search near the last reading or the prediction of the drag, whole map on initial or recovery pass
            near = last if recovery else (prior if prior is not None else last)
            view = self.bigmap_locate(prior=near, labels=near is None)
            if view is None and prior is not None and fog_ratio(self.device.image) < FOG_MIN:
                if not recovery:
                    # Not the fog: the map may still be moving, or the prediction is off, try the whole map once
                    logger.info('Bigmap lost after a drag, search the whole map')
                    recovery = True
                    last = None
                    continue
                # Whole-map search also failed (e.g. storm cloud over the whole screen): trust the drag prediction
                logger.info('Bigmap occluded after a drag, use the predicted view')
                view = prior
            elif view is not None and recovery:
                prior = None
                recovery = False
            if view is None:
                if prior is None:
                    # Nothing but fog, look around for the explored part of the map
                    if blind >= len(BLIND_DRAGS):
                        logger.warning('Bigmap cannot be localised')
                        return None
                    logger.info('Bigmap cannot be localised, drag to look around')
                    self._bigmap_drag_counted(*BLIND_DRAGS[blind])
                    blind += 1
                    last = None
                    continue
                # Under the fog of war the drag tells where the map is
                logger.info('Bigmap under the fog, use the predicted view')
                view = prior
            # The map settles after a drag, two readings must agree
            if last is None or np.hypot(view.origin[0] - last.origin[0], view.origin[1] - last.origin[1]) > 2:
                if view.method != 'predict':
                    last = view
                    continue
            last = view
            point = view.screen(*position)
            logger.attr('BigmapTarget', f'({point[0]:.0f}, {point[1]:.0f})')
            x1, y1, x2, y2 = area
            if x1 <= point[0] <= x2 and y1 <= point[1] <= y2:
                self.view = view
                return point
            if moved is not None and np.hypot(point[0] - moved[0], point[1] - moved[1]) < max(
                    10., 0.15 * np.hypot(expected[0] - moved[0], expected[1] - moved[1])):
                if np.hypot(expected[0] - moved[0], expected[1] - moved[1]) >= 30 and retry < len(DRAG_RETRY_SHIFT):
                    # The drag should have moved the map: it started on a marker, drag again elsewhere
                    retry += 1
                    logger.info('Bigmap did not move, drag again from another place')
                    prior = view.moved(*self._bigmap_drag_counted(
                        SCREEN_CENTRE[0] - point[0], SCREEN_CENTRE[1] - point[1], retry=retry)).clamped()
                    expected = prior.screen(*position)
                    last = None
                    recovery = False
                    continue
                # At the edge of the map the drag does nothing
                x1, y1, x2, y2 = MAP_TAP_AREA_WIDE
                if x1 <= point[0] <= x2 and y1 <= point[1] <= y2:
                    logger.info('Bigmap at its edge, target near the edge of the screen')
                    self.view = view
                    return point
                if allow_zoom_out and self._bigmap_goto_zoom_out(zoomed, percent=zoom_out):
                    zoomed = True
                    prior, last, moved, expected, retry, count, recovery = None, None, None, None, 0, 0, False
                    continue
                logger.warning(f'Bigmap cannot bring {position} on screen')
                return None
            if count >= drags:
                if allow_zoom_out and self._bigmap_goto_zoom_out(zoomed, percent=zoom_out):
                    zoomed = True
                    prior, last, moved, expected, retry, count, recovery = None, None, None, None, 0, 0, False
                    continue
                logger.warning(f'Bigmap goto {position}: too many drags')
                return None
            moved = point
            prior = view.moved(*self._bigmap_drag_counted(
                SCREEN_CENTRE[0] - point[0], SCREEN_CENTRE[1] - point[1])).clamped()
            expected = prior.screen(*position)
            retry = 0
            last = None
            recovery = False
            count += 1

    """
    Teleport
    """

    def bigmap_title(self):
        """
        Returns:
            str: Title of the detail panel, '' if no marker is selected

        Pages:
            in: page_bigmap_detail
        """
        if not self.appear(BIGMAP_DETAIL_CHECK):
            return ''
        return OCR_TITLE.ocr_single_line(self.device.image)

    def teleport_unlocked(self):
        """
        Returns:
            bool | None: On the detail of a teleport, True for 传送 (activated), False for 追踪
                (not activated yet), None if neither shows

        Pages:
            in: page_bigmap_detail
        """
        if self.appear(BIGMAP_TELEPORT):
            return True
        if self.appear(BIGMAP_TRACK):
            return False
        return None

    def bigmap_detail_close(self):
        """
        Pages:
            in: page_bigmap_detail
            out: page_bigmap
        """
        self.ui_goto(page_bigmap)

    def bigmap_view_at(self, plane, position):
        """
        The view of the big map opened with the player at a world position: the map opens centred on the player, at
        its own zoom; near an edge it stops at the edge.

        Args:
            plane (MapPlane | int | str):
            position (tuple[float, float]): World (x, z) of the player

        Returns:
            BigmapView: A predicted view
        """
        plane = MapPlane.find(plane)
        scale = self.bigmap_scale or default_scale(plane)
        u, v = plane.world_to_map(*position)
        origin = (SCREEN_CENTRE[0] - scale * u, SCREEN_CENTRE[1] - scale * v)
        return BigmapView(plane, scale, origin, method='predict').clamped()

    def _teleport_select(self, teleport, trials=3, prior=None):
        """
        Tap the teleport on the map until its detail opens.

        Args:
            teleport (Teleport):
            trials (int):
            prior (BigmapView): Where the map is known to look, bigmap_view_at(): on a map all fog the only start

        Returns:
            bool | None: If selected, False if nothing with its name could be selected,
                None if the map could not be localised

        Pages:
            in: page_bigmap
            out: page_bigmap_detail of the teleport if True
        """
        clicked = 0
        # If the last tap opened a detail, else it hit nothing or a list of overlapping markers
        opened = False
        confirm = Timer(2, count=4)
        for _ in self.loop():
            if self.appear(BIGMAP_DETAIL_CHECK):
                opened = True
                title = self.bigmap_title()
                if is_teleport_title(title, teleport):
                    logger.info(f'Teleport selected: {teleport.cn}')
                    return True
                # Another marker, or the title still animating
                if not confirm.started():
                    confirm.start()
                if confirm.reached():
                    logger.info(f'Selected {title!r}, not {teleport.cn}')
                    self.bigmap_detail_close()
                    confirm.clear()
                continue
            confirm.clear()
            # The tap hit the empty map: nothing is drawn there
            if self.appear(BIGMAP_MARK_CHECK):
                logger.info('Tapped the empty map, close 标记点')
                self.bigmap_detail_close()
                logger.warning(f'{teleport.cn} is not drawn on the map')
                return False

            # The map without a selection, 3 s after the last tap
            if self.appear(BIGMAP_GOTO_WORLD, interval=3):
                if clicked and not opened and self._teleport_overlap(teleport):
                    self.interval_reset(BIGMAP_GOTO_WORLD, interval=3)
                    continue
                if clicked >= trials:
                    logger.warning(f'Cannot select {teleport.cn}')
                    return False
                # Simple nodes (MarkerType 44, zoom=(33, 100)) vanish at 15% zoom: allow 16 drags across a full
                # 2 km plane and keep any fallback zoom at 40% so activated simple nodes stay visible.
                simple = getattr(teleport, 'kind', '') == 'simple_node'
                point = self.bigmap_goto(
                    teleport.position,
                    prior=prior,
                    drags=16 if simple else 8,
                    zoom_out=SIMPLE_NODE_ZOOM_OUT if simple else GOTO_ZOOM_OUT,
                )
                prior = None
                if point is None:
                    return None
                # Tap the icon, never the empty map: a tap there opens a panel to place a marker of one's own
                if teleport.icon_file:
                    point = self._teleport_icon(teleport, point)
                    if point is None:
                        # A view predicted under the fog can be off: no icon there proves nothing (live: 沐风小径,
                        # activated, "not drawn" after a long drag from a view at the edge of the fog)
                        return None if self.view is not None and self.view.method == 'predict' else False
                x, y = (int(round(v)) for v in point)
                self.device.click(ClickButton((x - 2, y - 2, x + 3, y + 3), name='BIGMAP_TELEPORT_NODE'))
                self.interval_reset(BIGMAP_GOTO_WORLD, interval=3)
                clicked += 1
                opened = False
                continue

    def _teleport_icon(self, teleport, point):
        """
        Wait for the icon of the teleport where the map draws it, markers far from the player show up
        a few seconds after the map opens.

        Args:
            teleport (Teleport):
            point (tuple[float, float]): Projected position on screen

        Returns:
            tuple[float, float] | None: Centre of the icon, None if it is not drawn (not unlocked yet)
        """
        icon = NodeIcon.get(teleport.icon_file)
        similarity = 0.
        # A view predicted under the fog drifts with every drag: look wider, the title of the detail tells the node
        radius = PREDICTED_ICON_RADIUS if self.view is not None and self.view.method == 'predict' else 24
        for _ in self.loop(timeout=6):
            similarity, centre = icon.find(self.device.image, point, radius=radius)
            if similarity >= NodeIcon.SIMILARITY:
                logger.info(f'Teleport icon at ({centre[0]:.0f}, {centre[1]:.0f}), similarity {similarity:.3f}')
                return centre
        # Covered is told by the map texture under the point, only right where the view is localised
        predicted = self.view is not None and self.view.method == 'predict'
        if not predicted and is_icon_covered(self.device.image, self.view, point):
            logger.info(f'Teleport icon covered at ({point[0]:.0f}, {point[1]:.0f}), tap it all the same')
            return point
        if predicted and teleport in self.teleport_tracked:
            # A node tracked has another icon on the map (live: 融冬湖 0.82 before 追踪, 0.20 after): tap where the
            # view puts it, the title of the detail tells
            logger.info(f'Teleport icon of {teleport.cn} tracked, tap ({point[0]:.0f}, {point[1]:.0f})')
            return point
        logger.warning(f'{teleport.cn} is not drawn at ({point[0]:.0f}, {point[1]:.0f}), similarity {similarity:.3f}')
        return None

    def _teleport_overlap(self, teleport):
        """
        The list the game shows when several markers overlap: click the row with the teleport's name.

        Returns:
            bool: If clicked
        """
        if self.view is None:
            return False
        x, y = self.view.screen(*teleport.position)
        area = (int(max(0, x - 320)), int(max(0, y - 240)), int(min(1280, x + 320)), int(min(720, y + 240)))
        for result in Ocr(area, name='OCR_BIGMAP_OVERLAP').detect_and_ocr(self.device.image):
            if is_teleport_title(result.ocr_text, teleport):
                logger.info(f'Overlapping markers, select {teleport.cn}')
                self.device.click(result.button)
                return True
        return False

    def _teleport_confirm(self):
        """
        Pages:
            in: page_bigmap_detail of an activated teleport
            out: page_main, at the landing point
        """
        logger.info('Teleport confirm')
        # A stroll teleports every leg. Each one clicks the node and then 传送, and those clicks stay in the
        # record. Six successful hops in a row look like one button pair stuck bouncing, and the next confirm
        # is refused before 传送 is even pressed. Drop the previous hops; clicks of this confirm still count.
        self.device.click_record_remove('BIGMAP_TELEPORT_NODE')
        self.device.click_record_remove('BIGMAP_TELEPORT')
        for _ in self.loop():
            if self.is_in_main():
                break
            if self.appear_then_click(BIGMAP_TELEPORT, interval=5):
                continue
            # Loading screen in between
            if self.ui_additional():
                continue

    def _teleport_state(self, teleport, centre=None):
        """
        Select a teleport on the big map and read its detail.

        Returns:
            bool | None: True if activated (传送, the detail stays open), False if locked (追踪, or not drawn:
                not on the world map, or the icon missing twice), None if the big map is not localised

        Pages:
            in: Any
            out: page_bigmap_detail if True, else page_bigmap
        """
        plane_set = self.bigmap_plane_set(teleport.plane)
        if plane_set is None:
            return None
        if not plane_set:
            self.teleport_locked.add(teleport)
            self.teleports_activated.discard(teleport)
            return False
        if self.bigmap_zoom_changed():
            # The map opens at its own zoom, dragging the knob back is not as exact
            self.ui_goto_main()
            self.bigmap_scale = None
            self.bigmap_plane_set(teleport.plane)

        prior = self.bigmap_view_at(teleport.plane, centre) if centre is not None else None
        selected = self._teleport_select(teleport, prior=prior)
        if selected is None:
            logger.warning(f'Teleport {teleport.cn}: the big map is not localised')
            return None
        if not selected:
            # Not drawn on the map: not unlocked yet, e.g. by 星识等级. One miss can be a covered icon or a
            # map still drawing, it takes two in a row
            misses = self.teleport_missing.get(teleport, 0) + 1
            self.teleport_missing[teleport] = misses
            if misses >= TELEPORT_MISSES:
                self.teleport_locked.add(teleport)
                self.teleports_activated.discard(teleport)
            return False
        unlocked = None
        for _ in self.loop(timeout=3):
            unlocked = self.teleport_unlocked()
            if unlocked is not None:
                break
        if not unlocked:
            logger.info(f'Teleport locked: {teleport.cn}')
            self.teleport_locked.add(teleport)
            self.teleports_activated.discard(teleport)
            self.bigmap_detail_close()
            return False
        self.teleport_locked.discard(teleport)
        self.teleports_activated.add(teleport)
        self.teleport_missing.pop(teleport, None)
        return True

    def teleport(self, teleport):
        """
        Args:
            teleport (Teleport | int | str):

        Returns:
            bool: True if arrived on the world HUD at the landing point,
                False if the teleport is locked: not activated, or not on the map yet

        Pages:
            in: Any
            out: page_main if True, page_bigmap if False
        """
        teleport = Teleport.find(teleport)
        logger.hr(f'Teleport {teleport.cn}', level=2)
        if teleport.kind == 'gate' or not teleport.landing:
            raise ScriptError(f'{teleport} is a scene gate, not a teleport')
        if not self._teleport_state(teleport):
            return False
        self._teleport_confirm()
        self.view = None
        logger.info(f'Teleport arrived: {teleport.cn}, landing {teleport.landing} on {teleport.arrival_plane.cn}')
        return True

    def teleport_activated(self, teleport, centre=None):
        """
        If a teleport is activated, read on the big map without teleporting: its detail shows 传送, not 追踪.
        teleport_locked follows what it reads.

        Args:
            teleport (Teleport | int | str):

        Returns:
            bool | None: True if activated, False if not (追踪, or not drawn), None if the big map is not localised

        Pages:
            in: Any
            out: page_main. The next check opens the map again centred on the player: a map left over a node in
                the fog cannot be localised (live: 4 of 12 checks in a row came back None)
        """
        teleport = Teleport.find(teleport)
        logger.hr(f'Teleport check {teleport.cn}', level=2)
        if teleport.kind == 'gate' or not teleport.landing:
            raise ScriptError(f'{teleport} is a scene gate, not a teleport')
        state = self._teleport_state(teleport, centre=centre)
        logger.attr('TeleportActivated', f'{teleport.cn}: {state}')
        self.ui_goto_main()
        return state

    def _teleport_select_tracked(self, teleport):
        """
        Select the node tracked by its marker pinned to the edge of the map: a tap there centres the map on it, a tap
        at the centre opens its detail. Under the fog the view is not known, the marker is.

        Returns:
            bool: If its detail opened

        Pages:
            in: page_bigmap
        """
        for _ in self.loop(timeout=4):
            edge = bigmap_tracked_edge(self.device.image)
            if edge is None:
                continue
            logger.info(f'Teleport tracked {teleport.cn} pinned at ({edge[0]:.0f}, {edge[1]:.0f})')
            x, y = (int(round(v)) for v in edge)
            self.device.click(ClickButton((x - 4, y - 4, x + 5, y + 5), name='BIGMAP_TRACKED_EDGE'))
            self.view = None
            for _ in self.loop(timeout=3):
                pass
            self.device.click(ClickButton((636, 354, 645, 363), name='BIGMAP_TRACKED_NODE'))
            for _ in self.loop(timeout=3):
                if self.appear(BIGMAP_DETAIL_CHECK) and is_teleport_title(self.bigmap_title(), teleport):
                    logger.info(f'Teleport selected: {teleport.cn}')
                    return True
            if self.appear(BIGMAP_DETAIL_CHECK) or self.appear(BIGMAP_MARK_CHECK):
                self.ui_goto(page_bigmap)
            return False
        return False

    def teleport_track(self, teleport, track=True, centre=None):
        """
        追踪 a node that is not activated, or 取消追踪 again: its marker on the world HUD gives the distance and the
        bearing to it where nothing else gives a position (tasks/map/bigmap/track.py). Tracking a node takes the
        place of the quest's marker, 取消追踪 brings that back.

        Args:
            teleport (Teleport | int | str):
            track (bool): True to track, False to stop tracking
            centre (tuple[float, float]): Where the player stands, the map opens centred there: on a map all fog
                the view to start from (a 星脉节点 is drawn grey in the fog, a 简易节点 is not drawn)

        Returns:
            bool: If it is tracked (track) or not (not track) afterwards; False also for a node of another map than
                the one the character is on, the game would teleport there first

        Pages:
            in: Any
            out: page_main
        """
        teleport = Teleport.find(teleport)
        logger.hr(f'Teleport {"track" if track else "untrack"} {teleport.cn}', level=2)
        done = False
        if self.bigmap_plane_set(teleport.plane) and (
                not track and self._teleport_select_tracked(teleport)
                or self._teleport_select(
                    teleport, prior=self.bigmap_view_at(teleport.plane, centre) if centre is not None else None)):
            for _ in self.loop(timeout=8):
                # The game offers a teleport: 是否传送至目标附近? (tracked all the same), or
                # 当前并未身处「...」，是否传送至附近? (a node of another map, not tracked). 取消 both, the dialog has
                # both buttons
                if self.appear(POPUP_CONFIRM) and self.appear_then_click(POPUP_CANCEL, interval=2):
                    logger.info('Teleport track: no teleport to it')
                    continue
                # Activated already: 传送, nothing to track (live: 丰饶谷地, activated by a walk passing it)
                if self.appear(BIGMAP_TELEPORT):
                    logger.info(f'Teleport track: {teleport.cn} is activated')
                    self.teleport_locked.discard(teleport)
                    self.teleports_activated.add(teleport)
                    break
                # 追踪 is inside 取消追踪: the tracked state first
                tracked = self.appear(BIGMAP_UNTRACK)
                if tracked == track:
                    done = True
                    break
                if tracked:
                    self.appear_then_click(BIGMAP_UNTRACK, interval=2)
                else:
                    self.appear_then_click(BIGMAP_TRACK, interval=2)
        tracked = track if done else not track
        if tracked:
            self.teleport_tracked.add(teleport)
        else:
            self.teleport_tracked.discard(teleport)
        logger.attr('TeleportTracked', f'{teleport.cn}: {tracked}')
        self.ui_goto_main()
        return done

    def teleport_nearest(self, plane, position):
        """
        Teleport to the activated teleport that lands nearest to a position.

        Args:
            plane (MapPlane | int | str): Map of the position
            position (tuple[float, float]): World (x, z)

        Returns:
            Teleport | None: Where it went, None if no teleport on that map is activated

        Pages:
            in: Any
            out: page_main if a teleport was used
        """
        plane = MapPlane.find(plane)
        tried = set()
        while 1:
            teleport = nearest_teleport(plane, position, exclude=self.teleport_locked | tried, current=self.plane)
            if teleport is None:
                logger.warning(f'No activated teleport on {plane.cn}')
                return None
            if self.teleport(teleport):
                return teleport
            tried.add(teleport)

    def bigmap_player(self):
        """
        Where the player is: the big map opens centred on the player.

        Returns:
            tuple[MapPlane, tuple[float, float]] | None: Map and world (x, z), None if not localised or the big map
                does not open from here (inside a building)

        Pages:
            in: Any
            out: page_bigmap, page_main if the big map does not open
        """
        self.ui_goto_main()
        try:
            self.bigmap_open()
        except BigmapUnavailable:
            return None
        self.bigmap_plane()
        view = None
        last = None
        for _ in self.loop(timeout=10):
            if not self.appear(BIGMAP_GOTO_WORLD):
                return None
            view = self.bigmap_locate(prior=last, labels=last is None)
            # The map may still be moving in, two readings must agree
            if view is not None and last is not None and \
                    np.hypot(view.origin[0] - last.origin[0], view.origin[1] - last.origin[1]) <= 2:
                break
            last = view
        else:
            return None
        arrow = find_player(self.device.image)
        if arrow is not None and view.at_edge():
            # The map stops at its edge, it cannot centre a player near it: read the arrow
            position = view.world(*arrow)
        else:
            position = view.centre
        logger.attr('BigmapPlayer', f'{self.plane.cn} ({position[0]:.1f}, {position[1]:.1f})')
        return self.plane, position
