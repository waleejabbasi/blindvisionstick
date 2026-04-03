"""
camera.py — Threaded camera reader for low-latency frame capture.
"""

import cv2
import time
import threading

from config import CFG


class ThreadedCamera:
    def __init__(self, index, w, h):
        self.cap = None
        for backend in [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]:
            cap = cv2.VideoCapture(index, backend)
            if cap.isOpened():
                self.cap = cap
                break
        if self.cap is None:
            self.cap = cv2.VideoCapture(index)

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        self.cap.set(cv2.CAP_PROP_FPS,          30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)

        self.frame   = None
        self.ok      = False
        self.lock    = threading.Lock()
        self.running = True
        self._t      = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

        # Wait for first frame
        deadline = time.time() + 5.0
        while time.time() < deadline:
            if self.frame is not None:
                break
            time.sleep(0.05)

    def _loop(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                with self.lock:
                    self.frame = frame
                    self.ok    = True
            else:
                time.sleep(0.005)

    def read(self):
        with self.lock:
            if self.frame is None:
                return False, None
            return self.ok, self.frame.copy()

    def release(self):
        self.running = False
        time.sleep(0.15)
        self.cap.release()