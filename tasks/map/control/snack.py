"""
Mount satiety monitoring and Mount Snack Bag (`坐骑零食袋`) automatic replenishment.

In-game mechanics (`common_pet_satiety.json` & `behavior_guide_30046.json`):
- Satiety 30%..100% (`3000#10000`): 100% movement & flight speed, dash & jump enabled.
- Satiety 10%..29.99% (`1000#2999`): 80% movement & flight speed (-20% penalty).
- Satiety 0%..9.99% (`0#999`): 50% movement & flight speed (-50% penalty), mount sprint/dash
  (`ui_notice_mount_sprint`) and double-jump disabled.
- Built-in `坐骑饱腹值自动回复设置` (default 31%) automatically consumes dishes stocked in the 4 plates
  of `坐骑零食袋` (`PageMountSnackBag`). Satiety only falls below 30% when the 4 plates run empty
  (`零食袋中的料理不足`).
"""
import re
import time

from alasio.base.timer import Timer
from alasio.logger import logger

from assets.map.control.asset import (
    MOUNT_ROULETTE_CHECK,
    MOUNT_ROULETTE_SNACK,
    SNACK_BAG_CHECK,
    SNACK_BAG_CLOSE,
    SNACK_BAG_ONEKEY,
)
from module.base.button import ClickButton
from module.ocr.ocr import Digit, Ocr
from tasks.base.popup import MOUNT_ROULETTE_DISMISS
from tasks.map.control.state import MOUNT_BUTTON

# Long-press target on the world HUD mount button to open 坐骑轮盘 (pageMountRoulette)
MOUNT_ROULETTE_HOLD_BUTTON = ClickButton(
    (MOUNT_BUTTON[0] - 8, MOUNT_BUTTON[1] - 8, MOUNT_BUTTON[0] + 8, MOUNT_BUTTON[1] + 8),
    name='MOUNT_ROULETTE_HOLD',
)
# '+' button next to 坐骑饱腹值自动回复设置 on PageMountSnackBag
SNACK_BAG_THRESHOLD_PLUS = ClickButton((770, 450, 793, 473), name='SNACK_BAG_THRESHOLD_PLUS')

# Dynamic numeric counters on PageMountSnackBag (only evaluated when SNACK_BAG_CHECK template matches)
OCR_SNACK_BAG_TOTAL = Digit((414, 72, 467, 106), name='OCR_SNACK_BAG_TOTAL')
OCR_SNACK_AUTO_THRESHOLD = Digit((688, 447, 762, 475), name='OCR_SNACK_AUTO_THRESHOLD')
# Top header strip ('饱腹值+38', '饱腹值+25', ...) across visible food cards on PageMountSnackBag
OCR_SNACK_ROW_GAINS = Ocr((127, 578, 1000, 603), name='OCR_SNACK_ROW_GAINS')

# Cooked dishes (料理) restore >= 10 satiety in food.json; wild raw berries/herbs/feathers restore 1..6
COOKED_DISH_MIN_SATIETY = 10


class MountSnackMixin:
    # Satiety floor below which the game disables mount sprint/dash (`0#999` in common_pet_satiety.json)
    MOUNT_DASH_MIN_SATIETY = 0.10
    # Short settle cooldown after successfully stocking the snack bag so in-game auto-eat updates the HUD bar
    MOUNT_FEED_SETTLE_COOLDOWN = 45.0
    # Cooldown when snack bag already holds plenty of food (satiety above in-game auto-eat trigger)
    MOUNT_FEED_STOCKED_COOLDOWN = 300.0
    # Cooldown when inventory has no eligible food items (wait until HomeCook / next task slice)
    MOUNT_FEED_EMPTY_COOLDOWN = 600.0

    _nav_mount_hungry = False
    _nav_last_mount_satiety = None
    _nav_mount_feed_cooldown_until = 0.0
    _feeding_mount_snack = False

    def _nav_mount_feed_config(self) -> tuple[bool, float, bool]:
        """
        Read shared `MountFeed` settings (`Enable`, `SatietyThreshold` in [0.10, 0.80], `SkipIfOnlyRaw`),
        working across `WorldExplore`, `Chest`, `Gather`, `Explore`, `KiboCatch`, `WorldFight`, and unit tests.
        """
        cfg = getattr(self, 'config', None)
        enable = True
        threshold_pct = 30
        skip_raw = True

        group = getattr(cfg, 'MountFeed', None) if cfg is not None else None
        if group is not None:
            enable = bool(getattr(group, 'Enable', True))
            threshold_pct = getattr(group, 'SatietyThreshold', 30)
            skip_raw = bool(getattr(group, 'SkipIfOnlyRaw', True))
        elif cfg is not None and hasattr(cfg, 'cross_get'):
            try:
                val_en = cfg.cross_get('WorldExplore', 'MountFeed', 'Enable')
                if val_en is not None:
                    enable = bool(val_en)
                val_th = cfg.cross_get('WorldExplore', 'MountFeed', 'SatietyThreshold')
                if val_th is not None:
                    threshold_pct = val_th
                val_sr = cfg.cross_get('WorldExplore', 'MountFeed', 'SkipIfOnlyRaw')
                if val_sr is not None:
                    skip_raw = bool(val_sr)
            except Exception:
                pass

        try:
            ratio = min(max(float(threshold_pct) / 100.0, 0.05), 0.85)
        except (TypeError, ValueError):
            ratio = 0.30
        return enable, ratio, skip_raw

    def mount_can_dash(self) -> bool:
        """
        True when the mount sprint button is ready AND mount satiety is at least 10%
        (below 10%, the game blocks sprint with `饱腹值不足，无法冲刺`).
        """
        if not self.mount_dash_ready():
            return False
        satiety = self.mount_satiety()
        if satiety is not None and satiety < self.MOUNT_DASH_MIN_SATIETY:
            return False
        return True

    def _nav_observe_mount_satiety(self) -> float | None:
        """
        Zero-cost HUD satiety observer called on already-captured riding/flying frames.
        Marks `_nav_mount_hungry = True` when satiety drops below `SatietyThreshold` so
        replenishment runs at the next safe ground window without interrupting mid-air flight.
        """
        satiety = self.mount_satiety()
        if satiety is None:
            return None
        self._nav_last_mount_satiety = satiety
        enable, threshold, _ = self._nav_mount_feed_config()
        if not enable:
            self._nav_mount_hungry = False
            return satiety
        if satiety >= threshold:
            self._nav_mount_hungry = False
        elif time.time() >= self._nav_mount_feed_cooldown_until:
            self._nav_mount_hungry = True
        return satiety

    def _stroll_no_feed(self) -> bool:
        """Stroll must not open the snack bag. 一键添加 stocks cooked dishes, which are the expensive food."""
        if getattr(self, 'nav_fly_low_cruise', False) or getattr(self, 'nav_keep_mounted', False):
            return True
        cfg = getattr(self, 'config', None)
        return getattr(cfg, 'task', None) == 'Stroll'

    def _nav_should_feed_mount(self, allow_flagged: bool = False) -> bool:
        """
        True when automatic snack bag replenishment is enabled, off cooldown, and current
        (or recently observed) mount satiety is below `SatietyThreshold`.
        """
        if self._stroll_no_feed():
            if not getattr(self, '_stroll_feed_logged', False):
                logger.info('Stroll: mount snack auto-fill is off')
                self._stroll_feed_logged = True
            return False
        dev = getattr(self, 'device', None)
        if dev is None or getattr(dev, 'image', None) is None or not hasattr(dev, 'long_click'):
            return False
        enable, threshold, _ = self._nav_mount_feed_config()
        if not enable or time.time() < self._nav_mount_feed_cooldown_until:
            return False
        satiety = self._nav_observe_mount_satiety()
        if satiety is not None:
            return satiety < threshold
        return bool(allow_flagged and self._nav_mount_hungry)

    @staticmethod
    def _read_snack_row_gains(image) -> list[int]:
        """Extract integer `+satiety` gains across visible cards on `PageMountSnackBag`."""
        if image is None:
            return []
        boxes = OCR_SNACK_ROW_GAINS.detect_and_ocr(image)
        gains = []
        for box in boxes:
            for num in re.findall(r'\d+', str(getattr(box, 'ocr_text', '') or '')):
                val = int(num)
                if 1 <= val <= 200:
                    gains.append(val)
        return gains

    def ensure_mount_fed(self) -> bool:
        """
        Open `坐骑轮盘 -> 零食袋 (PageMountSnackBag) -> 一键添加` via screenshot-driven state machine
        to restock mount food plates and return cleanly to `page_main`.

        Returns:
            bool: True if the snack bag holds stocked food after this run.
        """
        enable, threshold, skip_raw = self._nav_mount_feed_config()
        if not enable or time.time() < self._nav_mount_feed_cooldown_until:
            self._nav_mount_hungry = False
            return False

        logger.hr('Mount snack bag replenish', level=2)
        if hasattr(self, 'joystick'):
            self.joystick.release()
            if hasattr(self.joystick, 'fly_vertical_release'):
                self.joystick.fly_vertical_release()

        phase = 'open'
        hold_timer = Timer(2.4)
        onekey_timer = Timer(1.8)
        plus_timer = Timer(0.6)
        initial_total = None
        last_total = 0
        onekey_clicks = 0
        plus_clicks = 0
        no_food_reads = 0
        raw_only_reads = 0
        saw_snack_bag = False
        stocked = False
        already_stocked = False

        want_auto_floor = max(30, min(int(round(threshold * 100)), 50))

        self._feeding_mount_snack = True
        try:
            for _ in self.loop(timeout=18.0):
                # Phase 2: close PageMountSnackBag / MountRoulette cleanly back to unobstructed page_main
                if phase == 'closing':
                    if self.appear(SNACK_BAG_CHECK):
                        self.appear_then_click(SNACK_BAG_CLOSE, interval=1.2)
                        continue
                    if self.appear(MOUNT_ROULETTE_CHECK) or self.appear(MOUNT_ROULETTE_SNACK):
                        self.click_interval(MOUNT_ROULETTE_DISMISS, interval=1.2)
                        continue
                    if self.is_in_main():
                        break
                    if self.ui_additional():
                        continue
                    continue

                # Step 3: Inside PageMountSnackBag
                if self.appear(SNACK_BAG_CHECK):
                    saw_snack_bag = True
                    cur_total = OCR_SNACK_BAG_TOTAL.ocr_single_line(self.device.image)
                    last_total = cur_total
                    if initial_total is None:
                        initial_total = cur_total

                    # If player lowered in-game auto-recover threshold below 30% (or configured floor), raise it
                    auto_val = OCR_SNACK_AUTO_THRESHOLD.ocr_single_line(self.device.image)
                    if 0 < auto_val < want_auto_floor and plus_clicks < 8 and plus_timer.reached():
                        self.device.click(SNACK_BAG_THRESHOLD_PLUS)
                        plus_clicks += 1
                        plus_timer.reset()
                        continue

                    # Success condition: total satiety stored in snack bag increased, or bag already stocked
                    if cur_total > max(initial_total or 0, 0):
                        logger.info(f'[MountFeed] Snack bag replenished ({initial_total} -> {cur_total} satiety)')
                        stocked = True
                        phase = 'closing'
                        continue
                    if onekey_clicks >= 1 and cur_total >= 100:
                        logger.info(f'[MountFeed] Snack bag already stocked (total={cur_total} satiety)')
                        stocked = True
                        already_stocked = True
                        phase = 'closing'
                        continue

                    # Before clicking 一键添加, double-read available food cards to avoid dumping raw ingredients
                    if onekey_clicks == 0:
                        gains = self._read_snack_row_gains(self.device.image)
                        max_gain = max(gains) if gains else 0
                        if not gains and cur_total == 0:
                            no_food_reads += 1
                            if no_food_reads >= 2:
                                logger.info('[MountFeed] No food items in inventory, skipping replenish (10m cooldown)')
                                phase = 'closing'
                            continue
                        no_food_reads = 0
                        if skip_raw and 0 < max_gain < COOKED_DISH_MIN_SATIETY and cur_total == 0:
                            raw_only_reads += 1
                            if raw_only_reads >= 2:
                                logger.info(
                                    f'[MountFeed] Only raw ingredients available (max +{max_gain} < '
                                    f'{COOKED_DISH_MIN_SATIETY}) and SkipIfOnlyRaw=True; preserving raw materials'
                                )
                                phase = 'closing'
                            continue
                        raw_only_reads = 0

                    if onekey_clicks >= 3:
                        stocked = cur_total > 0
                        already_stocked = bool(initial_total and initial_total >= 100)
                        logger.info(f'[MountFeed] One-click fill finished (total={cur_total} satiety)')
                        phase = 'closing'
                        continue

                    if onekey_timer.reached() and self.appear(SNACK_BAG_ONEKEY):
                        logger.info('[MountFeed] Click 一键添加 on PageMountSnackBag')
                        self.device.click(SNACK_BAG_ONEKEY)
                        onekey_clicks += 1
                        onekey_timer.reset()
                        continue
                    continue

                # Step 2: Inside 坐骑轮盘 (pageMountRoulette) -> tap 零食袋
                if self.appear(MOUNT_ROULETTE_CHECK) or self.appear(MOUNT_ROULETTE_SNACK):
                    if self.appear_then_click(MOUNT_ROULETTE_SNACK, interval=1.5):
                        logger.info('[MountFeed] Open 零食袋 from mount roulette')
                        continue
                    continue

                # Step 1: On page_main -> long-press MOUNT_BUTTON to open 坐骑轮盘
                if self.is_in_main():
                    if not self.is_mount_available():
                        logger.info('[MountFeed] Mount button unavailable in current zone, deferring')
                        break
                    if hold_timer.reached():
                        logger.info('[MountFeed] Long-press MOUNT_BUTTON to open mount roulette')
                        self.device.long_click(MOUNT_ROULETTE_HOLD_BUTTON, duration=(0.95, 1.05))
                        hold_timer.reset()
                        continue
                    continue

                if self.ui_additional():
                    continue
        finally:
            self._feeding_mount_snack = False

        # Ensure no overlay was left open if the loop hit its timeout
        if self.appear(SNACK_BAG_CHECK) or self.appear(MOUNT_ROULETTE_CHECK):
            self.ui_goto_main()

        self._nav_mount_hungry = False
        now = time.time()
        if stocked:
            cd = self.MOUNT_FEED_STOCKED_COOLDOWN if already_stocked else self.MOUNT_FEED_SETTLE_COOLDOWN
            self._nav_mount_feed_cooldown_until = now + cd
            if hasattr(self, '_nav_count'):
                self._nav_count('mount_feed')
        elif saw_snack_bag and last_total == 0:
            self._nav_mount_feed_cooldown_until = now + self.MOUNT_FEED_EMPTY_COOLDOWN
        return stocked
