import time
import threading
import logging

import cv2
import config


class CameraStream:

    def __init__(self, drone_controller):
        self.controller = drone_controller
        self.drone = drone_controller.drone

        self.running = False
        self.streaming = False

        self.frame_reader = None
        self.latest_frame = None

        self.frame_id = 0
        self.frame_timestamp = None

        self.width = 0
        self.height = 0
        self.fps = 0.0

        self.error = None
        self.thread = None

        self.frame_lock = threading.Lock()
        self.stop_event = threading.Event()

        self.logger = logging.getLogger("CameraStream")

    def start(self):

        if self.running:
            return True

        if not self.controller.connected:
            print("Camera rejected: drone not connected.")
            return False

        try:
            print("Starting camera stream...")

            with self.controller.command_lock:
                self.drone.streamon()
                self.streaming = True
                self.frame_reader = self.drone.get_frame_read()

            with self.frame_lock:
                self.latest_frame = None
                self.frame_timestamp = None
                self.frame_id = 0
                self.fps = 0.0

            self.error = None
            self.stop_event.clear()
            self.running = True

            self.thread = threading.Thread(
                target=self._update_loop,
                name="CameraStreamThread",
                daemon=True
            )

            self.thread.start()

            deadline = time.monotonic() + 10

            while time.monotonic() < deadline:

                if self.is_healthy():
                    print("Camera stream started.")
                    return True

                if not self.running:
                    break

                time.sleep(0.05)

            raise TimeoutError("Camera frame timeout")

        except Exception as e:
            self.error = str(e)
            print(f"Camera error: {e}")

            self.stop()
            return False

    def _update_loop(self):

        previous_frame = None
        previous_time = None

        try:
            while not self.stop_event.is_set():

                frame = self.frame_reader.frame

                if frame is None or frame.size == 0:
                    self.stop_event.wait(0.01)
                    continue

                if frame is previous_frame:
                    self.stop_event.wait(0.005)
                    continue

                current_time = time.monotonic()

                image = cv2.cvtColor(
                    frame,
                    cv2.COLOR_RGB2BGR
                )

                height, width = image.shape[:2]

                with self.frame_lock:

                    if previous_time is not None:
                        elapsed = current_time - previous_time

                        if elapsed > 0:
                            current_fps = 1.0 / elapsed

                            if self.fps == 0:
                                self.fps = current_fps
                            else:
                                self.fps = (
                                    0.9 * self.fps
                                    + 0.1 * current_fps
                                )

                    self.latest_frame = image
                    self.frame_timestamp = current_time

                    self.frame_id += 1
                    self.width = width
                    self.height = height

                previous_frame = frame
                previous_time = current_time

        except Exception as e:
            self.error = str(e)
            self.logger.exception("Camera update failed")

        finally:
            self.running = False

    def get_frame(self):

        with self.frame_lock:

            if self.latest_frame is None:
                return None

            return self.latest_frame.copy()

    def get_frame_packet(self):

        with self.frame_lock:

            if self.latest_frame is None:
                return None

            return {
                "frame": self.latest_frame.copy(),
                "frame_id": self.frame_id,
                "timestamp": self.frame_timestamp,
                "width": self.width,
                "height": self.height,
                "fps": self.fps
            }

    def get_frame_age(self):

        with self.frame_lock:
            timestamp = self.frame_timestamp

        if timestamp is None:
            return float("inf")

        return max(
            0.0,
            time.monotonic() - timestamp
        )

    def get_resolution(self):

        with self.frame_lock:
            return self.width, self.height

    def get_fps(self):

        with self.frame_lock:
            return self.fps

    def is_healthy(self):

        return (
            self.running
            and self.error is None
            and self.get_frame_age()
            <= config.CAMERA_TIMEOUT_SEC
        )

    def stop(self):

        self.stop_event.set()

        if self.thread is not None:
            self.thread.join(timeout=2)

        if self.thread is not None and self.thread.is_alive():
            print("Camera worker shutdown timeout.")
            return False

        self.running = False

        if self.streaming:

            try:
                with self.controller.command_lock:
                    self.drone.streamoff()

                self.streaming = False

            except Exception as e:
                print(f"Camera shutdown error: {e}")
                return False

        self.frame_reader = None

        with self.frame_lock:
            self.latest_frame = None
            self.frame_timestamp = None

        print("Camera stream stopped.")
        return True
