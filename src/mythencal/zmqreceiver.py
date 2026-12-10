import zmq
import numpy as np

def to_dtype(n_bits):
    """The unsigned numpy data type of ``n_bits`` (8, 16 or 32) bits per
    channel; a ValueError for another number."""
    if n_bits == 8:
        return np.uint8
    elif n_bits == 16:
        return np.uint16
    elif n_bits == 32:
        return np.uint32
    raise ValueError(f"no data type for {n_bits} bits per channel, only for 8, 16 and 32")


class ZmqReceiver:
    """Reads the frames of one module from the ZMQ stream of the slsReceiver."""

    def __init__(self, endpoint, timeout_ms=2000):
        """Connect to ``endpoint``, for example "tcp://127.0.0.1:30001".

        ``timeout_ms`` is how long ``receive_one_frame`` waits for a message
        (None: without end). The default suits a frame the receiver has
        already caught; a call made before the end of the exposure needs the
        exposure time on top."""
        self.endpoint = endpoint
        self.timeout_ms = timeout_ms
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.SUB)
        self.socket.setsockopt(zmq.RCVTIMEO, -1 if timeout_ms is None else int(timeout_ms))
        self.connect()

    def receive_one_frame(self, verbose=0):
        """Wait for the next message and return ``(data, header)``.

        ``data`` is None for a message without data (the end of an
        acquisition) and for an incomplete image. Without a message within
        the timeout both are None."""
        try:
            header = self.socket.recv_json()
        except zmq.Again:
            return None, None
        if verbose:
            print(header)
        if header["data"]>0:
            buff = self.socket.recv()
            if verbose:
                print(len(buff),to_dtype(header["bitmode"]))
            if  header["completeImage"]>0:
                data = np.frombuffer(buff, dtype=to_dtype(header["bitmode"]))
                return data, header
            
        return None, header


    def disconnect(self):
        """Disconnect from the endpoint."""
        self.socket.disconnect(self.endpoint)

    def connect(self):
        """Connect to the endpoint and subscribe to all messages."""
        self.socket.connect(self.endpoint)
        self.socket.setsockopt(zmq.SUBSCRIBE, b"")

    def close(self):
        """Disconnect and destroy the ZMQ context."""
        # This can normally be left to the garbage collector
        self.disconnect()
        self.context.destroy()
