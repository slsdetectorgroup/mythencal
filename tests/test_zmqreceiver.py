import time

import numpy as np
import pytest
import zmq

from mythencal.zmqreceiver import ZmqReceiver, to_dtype


def test_to_dtype():
    assert [to_dtype(n) for n in (8, 16, 32)] == [np.uint8, np.uint16, np.uint32]
    for n_bits in (24, 0, None):
        with pytest.raises(ValueError, match="only for 8, 16 and 32"):
            to_dtype(n_bits)


@pytest.fixture
def stream():
    """A publisher on a free local port and a receiver connected to it."""
    context = zmq.Context()
    pub = context.socket(zmq.PUB)
    port = pub.bind_to_random_port("tcp://127.0.0.1")
    rx = ZmqReceiver(f"tcp://127.0.0.1:{port}", timeout_ms=50)
    yield pub, rx
    rx.close()
    context.destroy(linger=0)


def send_until_received(pub, rx, header, data=None):
    """The subscription takes a moment: send until a message gets through."""
    for _ in range(100):
        if data is None:
            pub.send_json(header)
        else:
            pub.send_json(header, zmq.SNDMORE)
            pub.send(data)
        got = rx.receive_one_frame()
        if got[1] is not None:
            return got
    raise AssertionError("no message got through")


def test_timeout_without_a_message(stream):
    pub, rx = stream
    start = time.perf_counter()
    assert rx.receive_one_frame() == (None, None)
    assert 0.04 < time.perf_counter() - start < 1


def test_frame_end_message_and_incomplete_image(stream):
    pub, rx = stream
    counts = np.arange(1280, dtype=np.uint32)
    header = {"data": 1, "bitmode": 32, "completeImage": 1, "frameIndex": 3}
    data, got = send_until_received(pub, rx, header, counts.tobytes())
    assert got == header and data.dtype == np.uint32
    np.testing.assert_array_equal(data, counts)
    while rx.receive_one_frame()[1] is not None:      # what was sent before the subscription was there
        pass

    pub.send_json({"data": 0, "frameIndex": -1})
    assert rx.receive_one_frame() == (None, {"data": 0, "frameIndex": -1})

    pub.send_json(dict(header, completeImage=0), zmq.SNDMORE)
    pub.send(counts.tobytes())
    data, got = rx.receive_one_frame()
    assert data is None and got["completeImage"] == 0
    assert rx.receive_one_frame() == (None, None)     # the data part was taken off the stream too
