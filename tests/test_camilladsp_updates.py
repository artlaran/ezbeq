"""
How CamillaDsp deals with a DSP which answers late, wrongly or not at all, the replies are under the control of the test
unlike those of the CamillaDspSpy which arrive before send returns.
"""
import json
import threading
from typing import ClassVar

import pytest
from conftest import CapturingWsServer
from twisted.internet import reactor
from twisted.internet.task import Clock

from ezbeq.camilladsp import (
    UPDATE_TIMEOUT_SECONDS,
    CamillaDsp,
    CamillaDspClientFactory,
    create_cfg_for_entry,
)
from ezbeq.catalogue import CatalogueEntry

FILTERS = [{'type': 'LowShelf', 'freq': 30.0, 'gain': 5.0, 'q': 0.7}]


class FakeCatalogue:

    def __init__(self):
        self.lookup_threads: list[threading.Thread] = []
        self.__entries = {
            f'{i}': CatalogueEntry(f'{i}', {'title': f'Film {i}', 'author': 'me', 'digest': f'd{i}', 'filters': FILTERS})
            for i in range(1, 4)
        }

    def find(self, entry_id: str) -> CatalogueEntry | None:
        self.lookup_threads.append(threading.current_thread())
        return self.__entries.get(entry_id)


class FakeCamillaDsp:
    """The client the device talks to, holds on to what it has been sent until the test asks for it to be answered."""

    def __init__(self):
        self.config = {'filters': {}, 'pipeline': []}
        self.sent: list = []
        self.send_threads: list[threading.Thread] = []
        self.device: CamillaDsp | None = None
        self.connected = True

    def connect(self, ip: str, port: int, device: CamillaDsp):
        self.device = device
        return self

    def disconnect(self):
        self.connected = False
        self.device.on_close('connection was closed uncleanly')

    def reconnect(self):
        """The device asks for a new connection."""
        self.disconnect()

    def restore_connection(self):
        """Including the reply to what the device asks for when the connection opens."""
        self.connected = True
        self.sent.clear()
        self.device.on_open()
        self.answer_get()
        self.sent.clear()

    def send(self, msg: str):
        if not self.connected:
            raise ValueError(f'No devices connected, ignoring {msg}')
        self.send_threads.append(threading.current_thread())
        self.sent.append(json.loads(msg))

    def take(self) -> list:
        sent, self.sent = self.sent, []
        return sent

    def answer_get(self, config: dict | None = None):
        assert self.sent.pop(0) == 'GetConfigJson'
        self.device.on_get_config({'result': 'Ok', 'value': json.dumps(self.config if config is None else config)})

    def answer_set(self, result='Ok'):
        config = json.loads(self.sent.pop(0)['SetConfigJson'])
        if result == 'Ok':
            self.config = config
        self.device.on_set_config(result)

    @property
    def loaded(self) -> str | None:
        """What the DSP is running according to the description ezbeq gives the filters."""
        return self.config['filters'].get('BEQ_0', {}).get('description')


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(reactor, 'callLater', clock.callLater)
    return clock


@pytest.fixture
def catalogue():
    return FakeCatalogue()


@pytest.fixture
def dsp():
    return FakeCamillaDsp()


@pytest.fixture
def device(tmp_path, dsp, catalogue):
    cfg = {'ip': '127.0.0.1', 'port': 1234, 'channels': [0, 1], 'make_wsclient': dsp.connect}
    return CamillaDsp('test', str(tmp_path), cfg, CapturingWsServer(), catalogue)


def load(entry_id: str) -> dict:
    return {'slots': [{'id': 'CamillaDSP', 'entry': entry_id}]}


def assert_can_load(device: CamillaDsp, dsp: FakeCamillaDsp, entry_id: str):
    device.update(load(entry_id))
    dsp.answer_get()
    dsp.answer_set()
    assert device.state().slot.last == f'Film {entry_id}'
    assert dsp.loaded == f'ezbeq filter d{entry_id} - Film {entry_id}'


@pytest.fixture
def reactor_thread(monkeypatch):
    """Stands in for the reactor, runs whatever is handed to it via callFromThread in a thread of its own."""
    from queue import SimpleQueue
    calls = SimpleQueue()

    def run():
        while (call := calls.get()) is not None:
            f, args, kwargs = call
            f(*args, **kwargs)

    thread = threading.Thread(target=run, daemon=True)
    monkeypatch.setattr(reactor, 'running', True)
    monkeypatch.setattr(reactor, 'callFromThread', lambda f, *args, **kwargs: calls.put((f, args, kwargs)))
    monkeypatch.setattr('twisted.python.threadable.isInIOThread', lambda: threading.current_thread() is thread)
    thread.start()
    yield thread
    calls.put(None)
    thread.join(timeout=5)


@pytest.mark.parametrize('operation', [
    lambda d: d.update(load('1')),
    lambda d: d.update({'mute': True, 'masterVolume': -10.0}),
    lambda d: d.clear_filter('CamillaDSP'),
    lambda d: d.mute(None, None),
    lambda d: d.unmute(None, None),
    lambda d: d.set_gain(None, None, -10.0),
], ids=['load', 'update', 'clear', 'mute', 'unmute', 'set_gain'])
def test_requests_are_sent_by_the_reactor_thread(device, dsp, catalogue, reactor_thread, operation):
    operation(device)

    assert dsp.sent
    assert set(dsp.send_threads) == {reactor_thread}
    # the database must not hold up the reactor
    assert set(catalogue.lookup_threads) <= {threading.current_thread()}


def test_failure_in_the_reactor_thread_is_raised_to_the_caller(device, reactor_thread):
    with pytest.raises(ValueError, match='Invalid channel id'):
        device.update({'slots': [{'id': 'CamillaDSP', 'gains': [{'id': '7', 'value': -1.0}]}]})


def test_filter_without_channels_applies_to_all_of_them(device, dsp, catalogue):
    # CamillaDSP reports the channels as null if the pipeline step has none
    dsp.config = create_cfg_for_entry(None, {'filters': {}, 'pipeline': []}, [0, 1], 0.0, False)
    beq = dsp.config['pipeline'][-1]
    assert 'BEQ_0' in beq['names']
    beq['channels'] = None
    names = [s['names'] for s in dsp.config['pipeline']]

    device.update(load('1'))
    dsp.answer_get()
    dsp.answer_set()

    assert device.state().slot.last == 'Film 1'
    assert dsp.loaded == 'ezbeq filter d1 - Film 1'
    # i.e. it recognises that the filters are there already
    assert [s['names'] for s in dsp.config['pipeline']] == names


def test_gain_filter_without_channels_applies_to_all_of_them(device, dsp):
    gain = {'type': 'Gain', 'parameters': {'gain': -3.0, 'inverted': False, 'mute': True}}
    device.on_get_config({'result': 'Ok', 'value': json.dumps(
        {'filters': {'BEQ_Gain_0': gain}, 'pipeline': [{'type': 'Filter', 'channels': None, 'names': ['BEQ_Gain_0']}]}
    )})

    assert device.state().slot.gains == [{'id': 0, 'value': -3.0}, {'id': 1, 'value': -3.0}]
    assert device.state().slot.mutes == [{'id': 0, 'value': True}, {'id': 1, 'value': True}]


def test_load_into_dsp_without_filters_and_pipeline(device, dsp):
    # what CamillaDSP reports for a config which has just the devices section
    dsp.config = {'devices': {}, 'filters': None, 'mixers': None, 'pipeline': None}

    device.update(load('1'))
    dsp.answer_get()
    dsp.answer_set()

    names = [n for s in dsp.config['pipeline'] for n in s['names']]
    assert names
    assert set(names) == set(dsp.config['filters'])


def test_client_forgets_closed_connection():
    class Listener:
        closed: ClassVar[list[str]] = []

        def on_close(self, reason):
            self.closed.append(reason)

    factory = CamillaDspClientFactory(Listener(), 'ws://127.0.0.1:1234')
    protocol = factory.buildProtocol(None)
    factory.register(protocol)

    protocol.onClose(False, 1006, 'gone')

    assert Listener.closed == ['gone']
    with pytest.raises(ValueError, match='No devices connected'):
        factory.broadcast('"GetConfigJson"')


def test_load_while_not_connected_is_refused_and_not_applied_later(device, dsp):
    dsp.disconnect()
    for _ in range(2):
        with pytest.raises(ValueError, match='No devices connected'):
            device.update(load('1'))
    assert device.state().slot.last == 'ERROR'

    dsp.restore_connection()
    assert dsp.loaded is None

    assert_can_load(device, dsp, '2')


@pytest.mark.parametrize('answered', [False, True], ids=['get', 'set'])
def test_load_fails_if_the_connection_is_lost(device, dsp, answered):
    device.update(load('1'))
    if answered:
        dsp.answer_get()
    dsp.disconnect()
    assert device.state().slot.last == 'ERROR'

    dsp.restore_connection()
    assert_can_load(device, dsp, '2')


@pytest.mark.parametrize('answered', [False, True], ids=['get', 'set'])
def test_load_fails_if_the_reply_is_lost(device, dsp, clock, answered):
    device.update(load('1'))
    if answered:
        dsp.answer_get()

    clock.advance(UPDATE_TIMEOUT_SECONDS - 0.1)
    assert device.state().slot.last == 'Loading'
    assert dsp.connected
    clock.advance(0.2)
    assert device.state().slot.last == 'ERROR'
    # otherwise the reply could still turn up and be taken for the reply to another request
    assert not dsp.connected

    dsp.restore_connection()
    assert_can_load(device, dsp, '2')
    clock.advance(UPDATE_TIMEOUT_SECONDS * 2)
    assert device.state().slot.last == 'Film 2'
    assert dsp.connected


@pytest.mark.parametrize('reply', [
    {'result': {'ShutdownInProgressError': None}},
    {'result': 'Ok', 'value': 'null'},
    {'result': 'Ok', 'value': 'not json'},
    {'result': 'Ok', 'value': json.dumps({'filters': {}, 'pipeline': [{'type': 'Filter'}]})},
], ids=['error', 'no active config', 'invalid', 'unexpected content'])
def test_load_fails_if_there_is_no_usable_config(device, dsp, clock, reply):
    device.update(load('1'))
    dsp.take()
    device.on_get_config(reply)

    assert device.state().slot.last == 'ERROR'
    assert not dsp.sent
    assert not clock.getDelayedCalls()
    assert_can_load(device, dsp, '2')


def test_load_fails_if_the_config_is_rejected(device, dsp, clock):
    device.update(load('1'))
    dsp.answer_get()
    dsp.answer_set({'ConfigValidationError': 'no good'})

    assert device.state().slot.last == 'ERROR'
    assert not clock.getDelayedCalls()
    assert_can_load(device, dsp, '2')


def test_config_is_sent_once_if_load_arrives_while_connecting(device, dsp):
    device.on_open()
    device.update(load('1'))
    assert [m for m in dsp.take() if m == 'GetConfigJson'] == ['GetConfigJson'] * 2

    reply = {'result': 'Ok', 'value': json.dumps(dsp.config)}
    device.on_get_config(reply)
    device.on_get_config(reply)

    # the reply to a 2nd one would be taken for the reply to whichever request is in progress by then
    assert len(dsp.sent) == 1
    dsp.answer_set()
    assert device.state().slot.last == 'Film 1'


def test_client_drops_connection_without_waiting_for_the_dsp(monkeypatch):
    factory = CamillaDspClientFactory(None, 'ws://127.0.0.1:1234')
    protocol = factory.buildProtocol(None)
    dropped = []
    monkeypatch.setattr(protocol, 'dropConnection', lambda abort: dropped.append(abort))
    factory.register(protocol)

    factory.drop_connections()

    assert dropped == [True]
    with pytest.raises(ValueError, match='No devices connected'):
        factory.broadcast('"GetConfigJson"')
