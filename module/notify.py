"""
Push notification on errors and shiny/special kibo sightings, using the same OnePush config ALAS and SRC use:

    provider: bark
    key: xxxxxx

Set it in "Error.OnePushConfig", `provider: null` disables it.
"""
import math
import time
import yaml

from alasio.logger import logger

# Suppress duplicate OnePush alerts for the same shiny/special kibo within 35 m over 12 hours
SHINY_NOTIFY_TTL = 12 * 3600
SHINY_NOTIFY_MERGE_M = 35.0
_SHINY_NOTIFIED = {}


def reset_shiny_notify_cache():
    """Clear the in-memory shiny notification deduplication cache (for tests)."""
    _SHINY_NOTIFIED.clear()


def notify_shiny(
    config,
    *,
    label,
    plane='',
    position=None,
    action='',
    screenshot='',
    now=None,
    deduplicate=True,
):
    """
    Send a deduplicated OnePush alert immediately when any task spots a 异色 / 星彩 / 珍迹 kibo or boss.
    Reuses `Error.OnePushConfig`; silently no-ops when OnePush is unconfigured or disabled.

    Args:
        config: APC Config object (reads `Error.OnePushConfig` & `config_name`) or raw YAML config str
        label (str): Human-readable species / marker name (e.g. '异色奇波', '异色森彩灵蝶')
        plane (str): Map plane name (e.g. '新芽山谷')
        position (tuple[float, float] | None): World (x, z) coordinates
        action (str): Protective action taken by APC
        screenshot (str): Path to the UID-masked screenshot saved locally
        now (float | None): Optional timestamp override for deterministic tests
        deduplicate (bool): False for Stroll, which matches individual icons before calling.

    Returns:
        bool: True if a notification was sent
    """
    if isinstance(config, str):
        onepush_cfg = config
        cfg_name = ''
    else:
        onepush_cfg = getattr(getattr(config, 'Error', None), 'OnePushConfig', '') or ''
        cfg_name = getattr(config, 'config_name', '') or ''
    if not onepush_cfg:
        return False

    ts = time.time() if now is None else float(now)
    key = (cfg_name, str(plane or ''), str(label or ''))
    prev = _SHINY_NOTIFIED.get(key, []) if deduplicate else []
    fresh = [entry for entry in prev if ts - entry[0] < SHINY_NOTIFY_TTL]
    for _, px, pz in fresh:
        if position is None or px is None or pz is None:
            _SHINY_NOTIFIED[key] = fresh
            return False
        if math.hypot(float(position[0]) - px, float(position[1]) - pz) <= SHINY_NOTIFY_MERGE_M:
            _SHINY_NOTIFIED[key] = fresh
            return False

    loc = str(plane or '未知地图')
    if position is not None:
        loc = f'{loc} ({float(position[0]):.0f}, {float(position[1]):.0f})'
    title = f'APC 异色警报：{label}' + (f'（{plane}）' if plane else '')
    lines = []
    if cfg_name:
        lines.append(f'配置：{cfg_name}')
    lines.append(f'目标：{label}')
    lines.append(f'位置：{loc}')
    lines.append(f'保护动作：{action or "已零攻击保护并留存打码截图，请尽快上线收服"}')
    if screenshot:
        lines.append(f'打码截图：{screenshot}')
    content = '\n'.join(lines)

    try:
        sent = bool(handle_notify(onepush_cfg, title=title, content=content))
    except Exception as e:
        logger.warning(f'Shiny notify error: {e}')
        return False

    if sent and deduplicate:
        px = float(position[0]) if position is not None else None
        pz = float(position[1]) if position is not None else None
        fresh.append((ts, px, pz))
        _SHINY_NOTIFIED[key] = fresh
    if sent:
        logger.info(f'Shiny OnePush alert sent: {title}')
    return sent


def handle_notify(_config, **kwargs):
    """
    Args:
        _config (str): Error.OnePushConfig, a yaml text
        **kwargs: title, content

    Returns:
        bool: If sent
    """
    try:
        config = {}
        for item in yaml.safe_load_all(_config):
            if isinstance(item, dict):
                config.update(item)
    except Exception:
        logger.error('Fail to load onepush config, skip sending')
        return False

    provider_name = config.pop('provider', None)
    if provider_name is None:
        logger.info('No provider specified, skip sending')
        return False

    try:
        from onepush import get_notifier
        from onepush.exceptions import OnePushException
        from onepush.providers.custom import Custom
    except ImportError:
        logger.error('onepush is not installed, skip sending')
        return False

    try:
        notifier = get_notifier(provider_name)
        required = notifier.params['required']
        config.update(kwargs)

        # pre check
        for key in required:
            if key not in config:
                logger.warning(f"Notifier {notifier.name} require param '{key}' but not provided")

        if isinstance(notifier, Custom):
            if 'method' not in config or config['method'] == 'post':
                config['datatype'] = 'json'
            if not isinstance(config.get('data'), dict):
                config['data'] = {}
            if 'title' in kwargs:
                config['data']['title'] = kwargs['title']
            if 'content' in kwargs:
                config['data']['content'] = kwargs['content']

        if provider_name.lower() == 'gocqhttp':
            access_token = config.get('access_token')
            if access_token:
                config['token'] = access_token

        resp = notifier.notify(**config)
        status = getattr(resp, 'status_code', 200)
        if status != 200:
            logger.warning(f'Push notify failed, HTTP code: {status}')
            return False
    except OnePushException:
        logger.error('Push notify failed')
        return False
    except Exception as e:
        logger.exception(e)
        return False

    logger.info('Push notify success')
    return True
