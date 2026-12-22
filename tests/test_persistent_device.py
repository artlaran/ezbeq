import contextlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from conftest import CapturingWsServer

from ezbeq.device import DeviceState, PersistentDevice


class _State(DeviceState):

    def __init__(self):
        self.value = 0

    def serialise(self) -> dict:
        return {'value': self.value}


class _Device(PersistentDevice[_State]):
    """Just enough of a device to exercise what PersistentDevice does itself."""

    device_type = 'fake'

    def _load_initial_state(self) -> _State:
        return _State()

    def _merge_state(self, loaded: _State, cached: dict) -> _State:
        loaded.value = cached['value']
        return loaded

    def set(self, value: int):
        def __do_it():
            self._current_state.value = value

        self._hydrate_cache_broadcast(__do_it)

    def __not_needed(self, *args, **kwargs):
        raise NotImplementedError

    activate = load_filter = load_biquads = send_commands = clear_filter = __not_needed
    mute = unmute = set_gain = update = levels = __not_needed


@pytest.fixture
def device(tmp_path):
    return _Device(str(tmp_path), 'test', CapturingWsServer())


def test_persist_from_two_threads(device, tmp_path, monkeypatch, caplog):
    # a camilladsp request is handled by a request thread while the replies to it arrive in the reactor thread, both of
    # them persist the state via the same temp file so neither may move it away from the other
    both_written = threading.Barrier(2)
    replace = os.replace

    def replace_once_both_have_written(src, dst):
        with contextlib.suppress(threading.BrokenBarrierError):
            both_written.wait(0.3)
        replace(src, dst)

    monkeypatch.setattr(os, 'replace', replace_once_both_have_written)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for f in [pool.submit(device.set, i) for i in (1, 2)]:
            f.result(timeout=5)

    assert 'Failed to write state' not in caplog.text
    assert json.loads((tmp_path / 'test.json').read_text()) == device.state().serialise()


def test_failure_to_persist_does_not_fail_the_operation(device, monkeypatch):
    def no_space(src, dst):
        raise OSError(28, 'No space left on device')

    monkeypatch.setattr(os, 'replace', no_space)
    device.set(1)

    assert device.state().value == 1
    broadcast = [json.loads(m) for m in device.ws_server.take_messages()]
    assert broadcast[-1] == {'message': 'DeviceState', 'data': {'value': 1}}
