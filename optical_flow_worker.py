import time
import math
import copy
import logging
import threading
import statistics

from collections import deque

from optical_flow import OpticalFlow


class OpticalFlowWorker:

    def __init__(self, camera, update_hz=15.0):

        self.camera = camera

        self.update_hz = float(update_hz)

        if (
            not math.isfinite(self.update_hz)
            or self.update_hz <= 0
        ):

            raise ValueError(
                "update_hz must be positive"
            )

        self.interval = 1.0 / self.update_hz

        self.logger = logging.getLogger(
            "OpticalFlowWorker"
        )

        self.flow = OpticalFlow()

        self.lock = threading.RLock()

        self.stop_event = threading.Event()

        self.thread = None
        self.running = False

        self.last_frame_id = None
        self.last_timestamp = None

        self.visualization = None
        self.visualization_timestamp = None

        self.processed_count = 0
        self.valid_count = 0
        self.invalid_count = 0
        self.duplicate_count = 0
        self.error_count = 0
        self.overrun_count = 0
        self.camera_loss_count = 0

        self.camera_lost = False

        self.processing_times = deque(
            maxlen=150
        )

        self.update_times = deque(
            maxlen=150
        )

        self.recent_validity = deque(
            maxlen=150
        )

        self.data = self.flow.get_data()

        self.data.update({

            "worker_running": False,

            "worker_healthy": False,

            "camera_healthy": False,

            "worker_status": "INITIALIZING",

            "target_hz": self.update_hz,

            "actual_hz": 0.0,

            "processed_count": 0,

            "worker_valid_count": 0,

            "worker_invalid_count": 0,

            "worker_duplicate_count": 0,

            "worker_error_count": 0,

            "overrun_count": 0,

            "camera_loss_count": 0,

            "valid_ratio": 0.0,

            "mean_processing_ms": None,

            "p95_processing_ms": None,

            "max_processing_ms": None,

            "worker_processing_ms": None,

            "frame_id": None
        })

    @staticmethod
    def valid_number(value):

        return (

            isinstance(value, (int, float))

            and not isinstance(value, bool)

            and math.isfinite(value)
        )

    def start(self):

        with self.lock:

            if (
                self.thread is not None
                and self.thread.is_alive()
            ):

                return False

            self.stop_event.clear()

            self.flow.reset()

            self.last_frame_id = None
            self.last_timestamp = None

            self.visualization = None
            self.visualization_timestamp = None

            self.processing_times.clear()
            self.update_times.clear()
            self.recent_validity.clear()

            self.camera_lost = False

            self.running = True

            self.data.update({

                "worker_running": True,

                "worker_healthy": False,

                "worker_status": "STARTING"
            })

            self.thread = threading.Thread(

                target=self._run,

                name="OpticalFlowWorker",

                daemon=True
            )

            self.thread.start()

        self.logger.info(

            "Optical Flow Worker started: %.1f Hz",

            self.update_hz
        )

        return True

    def invalidate(self, status):

        with self.lock:

            self.visualization = None

            self.visualization_timestamp = None

            self.data.update({

                "dx_px": None,
                "dy_px": None,

                "vx_px_s": None,
                "vy_px_s": None,

                "motion_px": None,
                "motion_speed_px_s": None,

                "detected_points": 0,
                "tracked_points": 0,
                "valid_points": 0,

                "tracking_ratio": 0.0,

                "fb_error": None,
                "flow_mad": None,

                "quality": 0.0,

                "valid": False,

                "metric_valid": False,

                "ready_for_control": False,

                "worker_healthy": False,

                "worker_status": status,

                "status": status
            })

    def handle_camera_loss(self, status):

        with self.lock:

            if not self.camera_lost:

                self.camera_loss_count += 1

            self.camera_lost = True

            self.flow.reset()

            self.last_frame_id = None
            self.last_timestamp = None

            self.update_times.clear()

            self.recent_validity.clear()

            self.invalidate(status)

            self.data.update({

                "camera_healthy": False,

                "actual_hz": 0.0,

                "valid_ratio": 0.0,

                "camera_loss_count":
                    self.camera_loss_count
            })

    def get_actual_hz(self):

        now = time.monotonic()

        while (
            self.update_times
            and now - self.update_times[0] > 3.0
        ):

            self.update_times.popleft()

        if len(self.update_times) < 2:

            return 0.0

        duration = (

            self.update_times[-1]

            - self.update_times[0]
        )

        if duration <= 0:

            return 0.0

        return (

            len(self.update_times) - 1

        ) / duration

    def get_statistics(self):

        if self.processing_times:

            values = sorted(
                self.processing_times
            )

            mean_ms = statistics.mean(values)

            max_ms = max(values)

            index = max(

                0,

                math.ceil(
                    len(values) * 0.95
                ) - 1
            )

            p95_ms = values[index]

        else:

            mean_ms = None
            max_ms = None
            p95_ms = None

        if self.recent_validity:

            valid_ratio = (

                sum(self.recent_validity)

                / len(self.recent_validity)
            )

        else:

            valid_ratio = 0.0

        return {

            "actual_hz":
                self.get_actual_hz(),

            "valid_ratio":
                valid_ratio,

            "mean_processing_ms":
                mean_ms,

            "p95_processing_ms":
                p95_ms,

            "max_processing_ms":
                max_ms
        }

    def update(self):

        start_time = time.perf_counter()

        if not self.camera.is_healthy():

            self.handle_camera_loss(
                "CAMERA_SIGNAL_LOST"
            )

            return

        packet = self.camera.get_frame_packet()

        if not isinstance(packet, dict):

            self.handle_camera_loss(
                "INVALID_CAMERA_PACKET"
            )

            return

        frame = packet.get("frame")

        frame_id = packet.get("frame_id")

        timestamp = packet.get("timestamp")

        if frame is None:

            self.handle_camera_loss(
                "NO_CAMERA_FRAME"
            )

            return

        if not self.valid_number(timestamp):

            self.handle_camera_loss(
                "INVALID_FRAME_TIMESTAMP"
            )

            return

        age = time.monotonic() - timestamp

        if (
            age < 0
            or age > self.flow.frame_timeout
        ):

            self.handle_camera_loss(
                "STALE_CAMERA_FRAME"
            )

            return

        if self.last_timestamp is not None:

            if timestamp < self.last_timestamp:

                self.handle_camera_loss(
                    "TIMESTAMP_ERROR"
                )

                return

            if (

                timestamp == self.last_timestamp

                or (

                    frame_id is not None

                    and frame_id == self.last_frame_id
                )
            ):

                with self.lock:

                    self.duplicate_count += 1

                    self.data[
                        "worker_duplicate_count"
                    ] = self.duplicate_count

                return

        if self.camera_lost:

            self.flow.reset()

            self.camera_lost = False

        result = self.flow.update(

            frame,

            timestamp
        )

        visualization = (

            self.flow.get_visualization(
                frame
            )
        )

        worker_ms = (

            time.perf_counter()

            - start_time

        ) * 1000.0

        with self.lock:

            self.last_frame_id = frame_id

            self.last_timestamp = timestamp

            self.processed_count += 1

            valid = bool(
                result["valid"]
            )

            if valid:

                self.valid_count += 1

            else:

                self.invalid_count += 1

            if worker_ms > self.interval * 1000:

                self.overrun_count += 1

            self.processing_times.append(
                worker_ms
            )

            self.update_times.append(
                time.monotonic()
            )

            self.recent_validity.append(
                int(valid)
            )

            self.visualization = visualization

            self.visualization_timestamp = (
                timestamp
            )

            self.data.update(result)

            self.data.update({

                "worker_running":
                    self.running,

                "worker_healthy":
                    True,

                "camera_healthy":
                    True,

                "worker_status":
                    "RUNNING",

                "target_hz":
                    self.update_hz,

                "processed_count":
                    self.processed_count,

                "worker_valid_count":
                    self.valid_count,

                "worker_invalid_count":
                    self.invalid_count,

                "worker_duplicate_count":
                    self.duplicate_count,

                "worker_error_count":
                    self.error_count,

                "overrun_count":
                    self.overrun_count,

                "camera_loss_count":
                    self.camera_loss_count,

                "worker_processing_ms":
                    worker_ms,

                "frame_id":
                    frame_id,

                "metric_valid":
                    False,

                "ready_for_control":
                    False
            })

            self.data.update(
                self.get_statistics()
            )

    def _run(self):

        next_update = time.monotonic()

        try:

            while not self.stop_event.is_set():

                try:

                    self.update()

                except Exception as error:

                    self.logger.exception(

                        "Optical flow error: %s",

                        error
                    )

                    self.flow.reset()

                    self.last_frame_id = None

                    self.last_timestamp = None

                    with self.lock:

                        self.error_count += 1

                        self.invalidate(
                            "WORKER_ERROR"
                        )

                        self.data[
                            "worker_error_count"
                        ] = self.error_count

                next_update += self.interval

                now = time.monotonic()

                if next_update < now:

                    next_update = now

                self.stop_event.wait(

                    max(

                        0.0,

                        next_update - now
                    )
                )

        finally:

            with self.lock:

                self.running = False

                self.invalidate(
                    "STOPPED"
                )

                self.data.update({

                    "worker_running": False,

                    "worker_healthy": False,

                    "actual_hz": 0.0
                })

    def get_data(self):

        with self.lock:

            result = copy.deepcopy(
                self.data
            )

            running = self.running

            timestamp = result.get(
                "timestamp"
            )

        if self.valid_number(timestamp):

            age = time.monotonic() - timestamp

        else:

            age = None

        result["frame_age"] = age

        if not running:

            status = result.get(
                "worker_status",
                "STOPPED"
            )

        elif not self.camera.is_healthy():

            status = "CAMERA_SIGNAL_LOST"

        elif (

            age is None

            or age < 0

            or age > self.flow.frame_timeout
        ):

            status = "STALE_FRAME"

        else:

            status = None

        if status is not None:

            result.update({

                "dx_px": None,
                "dy_px": None,

                "vx_px_s": None,
                "vy_px_s": None,

                "motion_px": None,
                "motion_speed_px_s": None,

                "quality": 0.0,

                "valid": False,

                "worker_healthy": False,

                "actual_hz": 0.0,

                "worker_status": status,

                "status": status
            })

        result["worker_running"] = running

        result["metric_valid"] = False

        result["ready_for_control"] = False

        return result

    def get_visualization(self):

        with self.lock:

            data = self.get_data()

            if not data["worker_healthy"]:

                return None

            if self.visualization is None:

                return None

            timestamp = (
                self.visualization_timestamp
            )

            if timestamp is None:

                return None

            age = time.monotonic() - timestamp

            if (

                age < 0

                or age > self.flow.frame_timeout
            ):

                return None

            return self.visualization.copy()

    def get_flow(self):

        data = self.get_data()

        if not data["valid"]:

            return None

        return (

            data["dx_px"],

            data["dy_px"]
        )

    def is_healthy(self):

        return self.get_data()[
            "worker_healthy"
        ]

    def stop(self):

        self.stop_event.set()

        if self.thread is not None:

            self.thread.join(
                timeout=2.0
            )

            if self.thread.is_alive():

                self.logger.warning(
                    "Optical Flow Worker did not stop"
                )

                return False

        with self.lock:

            self.running = False

            self.invalidate(
                "STOPPED"
            )

            self.data.update({

                "worker_running": False,

                "worker_healthy": False,

                "actual_hz": 0.0
            })

        self.logger.info(
            "Optical Flow Worker stopped"
        )

        return True