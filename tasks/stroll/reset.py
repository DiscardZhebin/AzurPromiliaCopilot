"""
Clear the saved Full-map Stroll so the next run starts a new sweep.

The route progress lives in config/<config>.stroll.json. While that sweep is
unfinished, starting Stroll again continues it. Activated teleports stay: they
were already read on the big map. Special and rare kibo rows in the census are
cleared so the dashboard count and the 24-hour duplicate guard start over.
Chest rows are kept.
"""
import inspect

from alasio.base.timer import getnow
from alasio.logger import logger
from msgspec import ValidationError

from module.config.config import Config
from module.config.config_file import ConfigFile
from tasks.stroll.census import Census
from tasks.stroll.progress import StrollProgress

KIBO_KINDS = ('special_kibo', 'rare_kibo')
DASHBOARD = ('StrollValley', 'StrollCity', 'StrollVillage', 'StrollSpecialKibo')
# A task function is on the stack. Resetting the file then would be overwritten
# when that task saves, so the button asks for a stop first.
_BUSY = ('starting', 'running', 'scheduler-stopping', 'killing', 'force-killing')


def reset_stroll_files(progress: StrollProgress, census: Census) -> dict:
    """
    Clear the unfinished sweep and the special/rare kibo sightings.

    Activated and locked teleports on `progress` are kept.

    Returns:
        dict: planes cleared, kibo rows removed
    """
    planes = len(progress.planes)
    progress.started = 0
    progress.finished = 0
    progress.planes = {}
    progress.save()

    removed = 0
    for plane, rows in list(census.planes.items()):
        keep = [row for row in rows if not row or row[0] not in KIBO_KINDS]
        removed += len(rows) - len(keep)
        if keep:
            census.planes[plane] = keep
        else:
            census.planes.pop(plane, None)
    census.reset_first_wave()
    census.save()
    return {'planes': planes, 'kibo': removed}


def reset_stroll_record(config, dashboard=True) -> dict:
    """
    Reset one config's stroll files and, unless `dashboard` is false, zero the stroll cards.

    Args:
        config (Config):
        dashboard (bool): False while already inside a config-database write.
            Opening Config.batch_set there locks the same database until the RPC times out.
    """
    done = reset_stroll_files(
        StrollProgress(ConfigFile(config, 'stroll')),
        Census(ConfigFile(config, 'census')),
    )
    if dashboard:
        _zero_dashboard(config)
    logger.hr('重置逛街记录', level=1)
    logger.info(
        f'已清空逛街进度（{done["planes"]} 张地图的路线）和 {done["kibo"]} 条异色/珍迹记录。'
        f'已激活的传送点保留。下次启动全图逛街会从新的一轮开始。'
    )
    return done


def _zero_dashboard(config):
    now = getnow()
    with config.batch_set():
        for name in DASHBOARD:
            group = getattr(config, name)
            group.Value = 0
            group.Time = now


def _config_name_from_caller() -> str:
    """The config being saved by Alasio's config_set, which does not pass the name into post_edit."""
    for frame in inspect.stack():
        if frame.function in ('config_set', 'config_batch_set'):
            name = frame.frame.f_locals.get('config_name')
            if isinstance(name, str) and name:
                return name
    return ''


def _stroll_is_busy(config_name: str) -> bool:
    try:
        from alasio.backend.topic._worker import BACKEND_WORKER_MANAGER
    except Exception:
        return False
    state = getattr(BACKEND_WORKER_MANAGER, 'state', {}).get(config_name)
    if state is None:
        return False
    return getattr(state, 'state', '') in _BUSY


def _zero_dashboard_after_save(config_name: str):
    """Run after config_set commits. post_edit itself still holds the database lock."""
    import threading
    import time

    def work():
        time.sleep(0.2)
        try:
            _zero_dashboard(Config(config_name))
        except Exception as e:
            logger.warning(f'重置逛街仪表盘失败: {type(e).__name__}: {e}')

    threading.Thread(target=work, name='stroll-reset-dashboard', daemon=True).start()


def reset_stroll_for_edit():
    """
    Called when the 重置逛街记录 button on the Stroll card is pressed.

    Only the JSON progress files are touched here. The dashboard is cleared after
    this config save commits, because post_edit runs inside that database lock.

    Raises:
        ValidationError: The scheduler is inside a task, so the clear would not stick
    """
    config_name = _config_name_from_caller()
    if not config_name:
        raise ValidationError('找不到当前配置，没有重置')
    if _stroll_is_busy(config_name):
        raise ValidationError('逛街正在运行，请先停止，再重置记录')
    # Pass the name, not Config(): constructing Config reads the database this save still holds.
    done = reset_stroll_files(
        StrollProgress(ConfigFile(config_name, 'stroll')),
        Census(ConfigFile(config_name, 'census')),
    )
    logger.hr('重置逛街记录', level=1)
    logger.info(
        f'已清空逛街进度（{done["planes"]} 张地图的路线）和 {done["kibo"]} 条异色/珍迹记录。'
        f'已激活的传送点保留。下次启动全图逛街会从新的一轮开始。'
    )
    _zero_dashboard_after_save(config_name)
    return done
