"""Login expiry must keep the cloud browser open and recheck once a minute."""
from types import SimpleNamespace

import pytest

from module.device.cloud_web import (
    LOGIN_RECHECK_SECONDS,
    CloudWebDevice,
    cloud_lobby_login_ready,
    cloud_status_needs_login,
)
from module.exception import GameNotRunningError, TaskStop


def test_login_ready_accepts_lobby_or_stream_and_rejects_expired_form():
    assert cloud_lobby_login_ready({'hasVideo': True, 'sessionTerminateCode': 401}) is True
    assert cloud_lobby_login_ready({'bodyText': '开始游戏', 'hasToken': True}) is True
    # Token alone is not enough: the lobby button is often not painted yet.
    assert cloud_lobby_login_ready({'hasToken': True, 'bodyText': '大厅'}) is False
    assert cloud_lobby_login_ready({'bodyText': '大厅'}, cookie_authed=True) is False

    expired = {
        'sessionTerminateCode': 401,
        'hasToken': True,
        'bodyText': '登录已过期，请登录',
    }
    assert cloud_lobby_login_ready(expired) is False
    assert cloud_status_needs_login(expired) is True
    assert cloud_status_needs_login({'bodyText': '正在排队', 'connectionState': 'connecting'}) is False
    assert cloud_status_needs_login(None) is False


class _Browser:
    def __init__(self, alive=True):
        self.alive = alive

    def is_alive(self):
        return self.alive


def _device(reads, monkeypatch):
    dev = CloudWebDevice.__new__(CloudWebDevice)
    dev.config = SimpleNamespace(CloudGame_Headless=False, task_switched=lambda: False)
    dev._browser = _Browser()
    dev._cdp = SimpleNamespace(call=lambda *args, **kwargs: None)
    dev._keep_browser_on_login_wait = False
    dev.target_url = 'https://cloud.example/game'
    dev._reads = list(reads)
    dev.stopped = False
    dev.clears = 0
    sleeps = []

    def read():
        if not dev._reads:
            return {'bodyText': '请登录', 'hasToken': False, 'sessionTerminateCode': 401}
        return dev._reads.pop(0)

    dev._read_bridge_status = read
    dev._check_provider_cookie_auth = lambda: (False, '')
    dev.stuck_record_clear = lambda: setattr(dev, 'clears', dev.clears + 1)
    dev.app_stop = lambda: setattr(dev, 'stopped', True)
    dev._login_wait_cancelled = lambda: False
    monkeypatch.setattr('module.device.cloud_web.time.sleep', lambda seconds: sleeps.append(seconds))
    return dev, sleeps


def test_expired_login_keeps_browser_and_rechecks_every_minute(monkeypatch):
    dev, sleeps = _device(
        [
            {'bodyText': '请登录', 'hasToken': False, 'sessionTerminateCode': 401},
            {'bodyText': '开始游戏', 'hasToken': True, 'sessionTerminateCode': None},
        ],
        monkeypatch,
    )

    st = dev._await_manual_cloud_login('云游戏尚未登录或登录已过期', dev._reads.pop(0))

    assert st['hasToken'] is True
    assert dev.stopped is False
    assert dev._keep_browser_on_login_wait is False
    assert sleeps == [1.0] * int(LOGIN_RECHECK_SECONDS)
    assert LOGIN_RECHECK_SECONDS == 60.0


def test_login_wait_cancel_does_not_close_browser(monkeypatch):
    dev, sleeps = _device(
        [{'bodyText': '请登录', 'hasToken': False, 'sessionTerminateCode': 401}],
        monkeypatch,
    )
    dev._login_wait_cancelled = lambda: True

    with pytest.raises(TaskStop):
        dev._await_manual_cloud_login('云游戏登录凭证已过期', dev._reads.pop(0))

    assert sleeps == []
    assert dev.stopped is False
    assert dev._keep_browser_on_login_wait is True


def test_dead_browser_while_waiting_is_a_normal_restart(monkeypatch):
    dev, sleeps = _device([{'bodyText': '请登录', 'hasToken': False}], monkeypatch)
    dev._browser.alive = False

    with pytest.raises(GameNotRunningError):
        dev._await_manual_cloud_login('云游戏尚未登录', dev._reads.pop(0))

    assert sleeps == []
    assert dev.stopped is False


def test_idle_does_not_close_browser_during_login_wait():
    dev = CloudWebDevice.__new__(CloudWebDevice)
    dev._cdp = None
    dev.config = SimpleNamespace(CloudGame_IdleExit=True)
    dev._keep_browser_on_login_wait = True
    dev.image = None
    dev._image_time = 0.0
    dev._on_new_screenshot = lambda: None
    dev.stopped = False
    dev.app_process_alive = lambda: True
    dev.app_stop = lambda: setattr(dev, 'stopped', True)

    dev.on_idle()

    assert dev.stopped is False


def test_idle_still_closes_browser_after_normal_task():
    dev = CloudWebDevice.__new__(CloudWebDevice)
    dev._cdp = None
    dev.config = SimpleNamespace(CloudGame_IdleExit=True)
    dev._keep_browser_on_login_wait = False
    dev.image = None
    dev._image_time = 0.0
    dev._on_new_screenshot = lambda: None
    dev.stopped = False
    dev.app_process_alive = lambda: True
    dev.app_stop = lambda: setattr(dev, 'stopped', True)

    dev.on_idle()

    assert dev.stopped is True


def test_token_without_start_button_keeps_browser_until_button_appears(monkeypatch):
    dev, sleeps = _device(
        [
            {'bodyText': '大厅', 'hasToken': True, 'sessionTerminateCode': None},
            {'bodyText': '开始游戏', 'hasToken': True, 'sessionTerminateCode': None},
        ],
        monkeypatch,
    )

    st = dev._await_lobby_button(dev._reads.pop(0))

    assert st['bodyText'] == '开始游戏'
    assert sleeps == [2.0]
    assert dev.stopped is False
    assert dev._keep_browser_on_login_wait is False
