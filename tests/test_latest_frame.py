"""The camera reader must give the NEWEST frame, so slow pose models do not cause seconds of delay."""
import time
import numpy as np
from kneeguard.camera_utils import LatestFrameReader


class FakeCap:
    """Gives frames 0, 1, 2, ... like a camera with a buffer of old frames."""
    def __init__(self):
        self.n = 0
    def isOpened(self):
        return True
    def read(self):
        time.sleep(0.002)
        self.n += 1
        return True, np.full((2, 2, 3), self.n % 256, np.uint8)
    def release(self):
        pass


def _read_returns_newest_frame_not_oldest():
    cap = FakeCap()
    r = LatestFrameReader(cap)
    time.sleep(0.15)                 # slow processing: camera keeps producing
    ok, frame = r.read()
    r.release()
    assert ok
    assert int(frame[0, 0, 0]) >= 20  # an old buffered frame would be 1


def _read_before_first_frame_reports_not_ok():
    class EmptyCap(FakeCap):
        def read(self):
            time.sleep(0.01)
            return False, None
    r = LatestFrameReader(EmptyCap())
    ok, frame = r.read()
    r.release()
    assert not ok and frame is None



def test_reader_gives_newest_frame_and_waits_for_first():
    _read_returns_newest_frame_not_oldest()
    _read_before_first_frame_reports_not_ok()
