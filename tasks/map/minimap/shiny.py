"""
稀有奇波 (异色) on the world-HUD minimap.

The icon is a fixed sprite: a saturated violet body on a small yellow base. It is drawn on the
minimap while walking and is not drawn on the big map (珍迹奇波 is the marker that scan finds there).
The HUD is 1280x720 and the minimap is locked north-up.

RGB template correlation cannot decide this. On cloud frames the real icon and purple fog, portraits
and terrain all peak around 0.50-0.60, so a similarity threshold either misses the icon or accepts
the fog. The check below ignores that score. A hit needs the violet silhouette and the yellow base
in the same place.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from alasio.ext import env

from tasks.map.resource.const import ARROW_RADIUS, MINIMAP_CENTER, MINIMAP_CENTER_OFFSET, POSITION_RADIUS

SPECIAL_ICON = 'assets/map/icons/d3f6505dda21b1ab.webp'
# Sprite pixels to screen pixels on a 1280x720 HUD. Fitted on a minimap disc scaled to the standard radius.
SHINY_SCALE = 0.29
# How much of the sprite's violet body must sit on violet pixels. A clean icon is about 1.0,
# one a little smaller or softer is still above 0.75. Purple fog that merely fills the window stays under this
# once the yellow base is also required; the base is what rejects the fog.
SHINY_RECALL = 0.62
# Share of the sprite's yellow base that lands on yellow pixels. Fog, crystals and terrain have none.
SHINY_GOLD = 0.40
# Share of all yellow pixels in the candidate window that are part of the base. This rejects a
# yellow road/terrain patch that happens to overlap enough isolated base pixels.
SHINY_GOLD_PRECISION = 0.30
# Of the violet pixels in the window, how many belong to the body. Drops when the icon is drawn on purple
# terrain, so this floor is low; a window that is violet everywhere falls through it.
SHINY_PRECISION = 0.28
# Accept partial overlap with the arrow if both body and base still pass.
SHINY_MIN_RADIUS = float(ARROW_RADIUS)
SHINY_MAX_RADIUS = float(POSITION_RADIUS)


def minimap_centre():
    """Player position on the minimap, screen pixels."""
    return (MINIMAP_CENTER[0] + MINIMAP_CENTER_OFFSET[0], MINIMAP_CENTER[1] + MINIMAP_CENTER_OFFSET[1])


def _body_masks(rgb, alpha=None):
    """
    Violet body and yellow base of the special icon.

    The body is light periwinkle, not the blue-grey of unexplored fog and not a cyan crystal.
    The base is the saturated yellow platform under the body, not a pale path.

    Args:
        rgb (np.ndarray): RGB image
        alpha (np.ndarray | None): Optional alpha; only opaque sprite pixels count

    Returns:
        tuple[np.ndarray, np.ndarray]: Boolean masks
    """
    red = rgb[:, :, 0].astype(np.int16)
    green = rgb[:, :, 1].astype(np.int16)
    blue = rgb[:, :, 2].astype(np.int16)
    violet = (
        (blue >= 190) & (blue >= red + 30) & (blue >= green + 30)
        & (red >= 90) & (green >= 90) & (red <= 235) & (green <= 235)
    )
    gold = (red >= 175) & (green >= 130) & (blue <= 150) & (red + 10 >= green) & (green >= blue + 35)
    if alpha is not None:
        opaque = alpha >= 200
        violet &= opaque
        gold &= opaque
    return violet, gold


@lru_cache(maxsize=1)
def _silhouettes():
    """Violet body, yellow base, and how many yellow pixels the sprite itself has.

    Keep the yellow template at its real footprint.  The previous version
    dilated 22 yellow sprite pixels to 82 pixels but still divided the match by
    the original 22-pixel count.  A few unrelated yellow road/terrain pixels
    could therefore satisfy the base check, which is consistent with the
    stable false positives around 雾梦幽境 seen in today's run.
    """
    raw = cv2.imread(f'{env.PROJECT_ROOT}/{SPECIAL_ICON}', cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 3 or raw.shape[2] < 4:
        raise FileNotFoundError(SPECIAL_ICON)
    rgb = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2RGB)
    alpha = raw[:, :, 3]
    size = (max(4, int(round(rgb.shape[1] * SHINY_SCALE))), max(4, int(round(rgb.shape[0] * SHINY_SCALE))))
    templ = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    scaled_alpha = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA)
    violet, gold = _body_masks(templ, scaled_alpha)
    violet_u8 = np.ascontiguousarray(violet.astype(np.uint8))
    gold_u8 = np.ascontiguousarray(gold.astype(np.uint8))
    # Keep only the connected component that is the actual lower base. The
    # threshold also catches a few anti-aliased yellow highlights on the sprite
    # (usually isolated pixels at the upper edge); using all of them made a
    # random yellow terrain patch look like a valid base.
    components, labels, stats, _ = cv2.connectedComponentsWithStats(gold_u8, 8)
    if components > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        gold_u8 = (labels == largest).astype(np.uint8)
    gold_count = int(gold_u8.sum())
    if int(violet_u8.sum()) < 20 or gold_count < 8:
        raise RuntimeError(f'{SPECIAL_ICON} silhouette collapsed at scale {SHINY_SCALE}')
    return violet_u8, gold_u8, gold_count


@dataclass
class ShinyScan:
    """One minimap look. `best` is the strongest violet peak even when it is rejected."""
    # '' when a score exists; otherwise why the look produced none
    reason: str = ''
    shape: tuple = ()
    # (dx, dy, recall, distance_px) from the minimap centre, y downward
    best: tuple = None
    # Same as recall. Kept so a caller that still reads `violet` sees the body coverage.
    violet: float = 0.0
    # Yellow-base coverage and how purely the window's violet belongs to the body, both at `best`
    gold: float = 0.0
    precision: float = 0.0
    # Peaks that pass body, base and sit inside the disc, outside the player arrow
    hits: list = None

    def __post_init__(self):
        if self.hits is None:
            self.hits = []


@lru_cache(maxsize=2)
def _disc(height, width, x1, y1, tw, th):
    """Fixed template-centre geometry, shared by every navigation frame."""
    cx, cy = minimap_centre()
    ys, xs = np.mgrid[0:height, 0:width]
    centre_x = x1 + xs + tw / 2.0
    centre_y = y1 + ys + th / 2.0
    distance = np.hypot(centre_x - cx, centre_y - cy)
    inside = (distance >= SHINY_MIN_RADIUS) & (distance <= SHINY_MAX_RADIUS)
    return centre_x, centre_y, distance, inside


def scan_minimap_special(image):
    """
    Rare-shiny icons on the world-HUD minimap, plus the best peak for the log.

    Args:
        image (np.ndarray | None): 1280x720 world HUD, RGB. Other sizes are ignored: the minimap
            is not at this pixel position on a phone screenshot.

    Returns:
        ShinyScan:
    """
    if image is None or getattr(image, 'ndim', 0) != 3:
        return ShinyScan(reason='no_image')
    shape = (int(image.shape[1]), int(image.shape[0]))
    if image.shape[0] < 720 or image.shape[1] < 1280:
        return ShinyScan(reason='bad_size', shape=shape)
    violet_t, gold_t, gold_count = _silhouettes()
    th, tw = violet_t.shape
    cx, cy = minimap_centre()
    radius = SHINY_MAX_RADIUS
    x1 = int(round(cx - radius - tw))
    y1 = int(round(cy - radius - th))
    x2 = int(round(cx + radius + tw))
    y2 = int(round(cy + radius + th))
    if x1 < 0 or y1 < 0 or x2 > image.shape[1] or y2 > image.shape[0]:
        return ShinyScan(reason='crop', shape=shape)
    crop = np.ascontiguousarray(image[y1:y2, x1:x2])
    if crop.shape[0] < th or crop.shape[1] < tw:
        return ShinyScan(reason='crop', shape=shape)

    violet_i, gold_i = _body_masks(crop)
    # The yellow player arrow on violet terrain is not a sprite base. Exclude only
    # its gold pixels, not nearby icons whose own base is outside the arrow.
    cv2.circle(gold_i.view(np.uint8), (round(cx - x1), round(cy - y1)), ARROW_RADIUS, 0, -1)
    violet_f = np.ascontiguousarray(violet_i.astype(np.float32))
    gold_f = np.ascontiguousarray(gold_i.astype(np.float32))
    overlap = cv2.matchTemplate(violet_f, violet_t.astype(np.float32), cv2.TM_CCORR)
    base = cv2.matchTemplate(gold_f, gold_t.astype(np.float32), cv2.TM_CCORR)
    area = cv2.matchTemplate(violet_f, np.ones((th, tw), np.float32), cv2.TM_CCORR)
    gold_area = cv2.matchTemplate(gold_f, np.ones((th, tw), np.float32), cv2.TM_CCORR)
    recall = overlap / float(violet_t.sum())
    precision = overlap / np.maximum(area, 1.0)
    gold = np.minimum(base / float(gold_count), 1.0)
    gold_precision = base / np.maximum(gold_area, 1.0)

    centre_x, centre_y, distance, inside = _disc(*recall.shape, x1, y1, tw, th)
    if not inside.any():
        return ShinyScan(reason='crop', shape=shape)

    passed = (
        inside
        & (recall >= SHINY_RECALL)
        & (precision >= SHINY_PRECISION)
        & (gold >= SHINY_GOLD)
        & (gold_precision >= SHINY_GOLD_PRECISION)
    )
    work = np.where(passed, recall * gold, 0.0)
    hits = []
    while True:  # Each pass removes its own peak; never drop a fifth icon.
        index = np.unravel_index(int(work.argmax()), work.shape)
        if work[index] <= 0:
            break
        py, px = int(index[0]), int(index[1])
        hits.append((
            float(centre_x[py, px] - cx),
            float(centre_y[py, px] - cy),
            float(recall[py, px]),
        ))
        work[max(0, py - 8):py + 9, max(0, px - 8):px + 9] = 0

    score = np.where(inside, recall, 0.0)
    by, bx = (int(v) for v in np.unravel_index(int(score.argmax()), score.shape))
    best = (
        float(centre_x[by, bx] - cx),
        float(centre_y[by, bx] - cy),
        float(recall[by, bx]),
        float(distance[by, bx]),
    )
    return ShinyScan(
        reason='',
        shape=shape,
        best=best,
        hits=hits,
        violet=float(recall[by, bx]),
        gold=float(gold[by, bx]),
        precision=float(precision[by, bx]),
    )


def minimap_special_kibo(image):
    """
    Returns:
        list[tuple[float, float, float]]: (dx, dy, recall) of icons that pass the bar.
    """
    return scan_minimap_special(image).hits
