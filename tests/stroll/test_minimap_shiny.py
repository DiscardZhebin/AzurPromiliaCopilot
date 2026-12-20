"""The minimap 稀有奇波 check is the violet body plus the yellow base, not an RGB similarity score."""
import cv2
import numpy as np

from alasio.ext import env

from tasks.map.minimap.shiny import (
    SPECIAL_ICON,
    SHINY_SCALE,
    minimap_centre,
    scan_minimap_special,
)


def _hud(fill=(40, 110, 55)):
    image = np.zeros((720, 1280, 3), np.uint8)
    image[:] = fill
    return image


def _sprite(scale=SHINY_SCALE):
    raw = cv2.imread(f'{env.PROJECT_ROOT}/{SPECIAL_ICON}', cv2.IMREAD_UNCHANGED)
    rgb = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2RGB)
    alpha = raw[:, :, 3]
    size = (max(4, int(round(rgb.shape[1] * scale))), max(4, int(round(rgb.shape[0] * scale))))
    return (
        cv2.resize(rgb, size, interpolation=cv2.INTER_AREA),
        cv2.resize(alpha, size, interpolation=cv2.INTER_AREA),
    )


def _paste(image, px, py, sprite, alpha):
    out = image.copy()
    height, width = sprite.shape[:2]
    y0, x0 = int(round(py - height / 2)), int(round(px - width / 2))
    sub = out[y0:y0 + height, x0:x0 + width].astype(np.float32)
    cover = (alpha.astype(np.float32) / 255.0)[..., None]
    out[y0:y0 + height, x0:x0 + width] = np.clip(sub * (1 - cover) + sprite.astype(np.float32) * cover, 0, 255).astype(np.uint8)
    return out


def test_empty_minimap_is_not_a_shiny():
    scan = scan_minimap_special(_hud())
    assert scan.hits == []
    assert scan.best[2] < 0.2


def test_violet_blob_without_the_yellow_base_is_not_a_shiny():
    # The shape that purple fog can fake. No yellow platform under it.
    image = _hud()
    cx, cy = minimap_centre()
    x, y = int(cx + 30), int(cy - 18)
    image[y - 6:y + 7, x - 5:x + 6] = (160, 165, 240)
    scan = scan_minimap_special(image)
    assert scan.hits == []
    assert scan.gold < 0.4


def test_sprite_on_a_clear_minimap():
    cx, cy = minimap_centre()
    image = _paste(_hud(), cx + 30, cy - 16, *_sprite())
    scan = scan_minimap_special(image)
    assert len(scan.hits) == 1
    dx, dy, recall = scan.hits[0]
    assert abs(dx - 30) <= 2
    assert abs(dy + 16) <= 2
    assert recall >= 0.9


def test_sprite_on_purple_terrain_still_counts():
    # Unexplored fog is violet, so silhouette purity drops. The yellow base is still there.
    image = _hud((150, 155, 210))
    cx, cy = minimap_centre()
    image = _paste(image, cx - 34, cy + 12, *_sprite())
    scan = scan_minimap_special(image)
    assert len(scan.hits) == 1


def test_a_smaller_sprite_still_counts():
    cx, cy = minimap_centre()
    image = _paste(_hud(), cx + 22, cy + 28, *_sprite(0.26))
    scan = scan_minimap_special(image)
    assert len(scan.hits) == 1


def test_bad_size_is_ignored():
    scan = scan_minimap_special(np.zeros((400, 800, 3), np.uint8))
    assert scan.reason == 'bad_size'
    assert scan.hits == []


def test_near_arrow_and_more_than_four_icons():
    cx, cy = minimap_centre()
    image = _hud()
    for dx, dy in [(14, 0), (54, 0), (-54, 0), (0, 54), (0, -54)]:
        image = _paste(image, cx + dx, cy + dy, *_sprite())
    assert len(scan_minimap_special(image).hits) == 5


def test_player_arrow_cannot_supply_the_gold_base_on_violet_terrain():
    image = _hud((150, 155, 210))
    cx, cy = map(round, minimap_centre())
    cv2.circle(image, (cx, cy), 9, (245, 205, 80), -1)
    assert not scan_minimap_special(image).hits
    # Do not exclude the entire neighbourhood: an icon alongside the arrow still has its own base.
    image = _paste(image, cx + 14, cy, *_sprite())
    assert len(scan_minimap_special(image).hits) == 1
