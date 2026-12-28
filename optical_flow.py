import cv2
import numpy as np
import math
import time
import copy
import threading


class OpticalFlow:

    def __init__(self):

        self.lock = threading.RLock()

        self.width = 480
        self.height = 360

        self.max_corners = 200
        self.min_points = 20

        self.max_frame_gap = 0.3
        self.frame_timeout = 0.5

        self.fb_threshold = 1.5

        self.feature_params = {
            "maxCorners": self.max_corners,
            "qualityLevel": 0.01,
            "minDistance": 7,
            "blockSize": 7
        }

        self.lk_params = {
            "winSize": (21, 21),
            "maxLevel": 3,
            "criteria": (
                cv2.TERM_CRITERIA_EPS
                | cv2.TERM_CRITERIA_COUNT,
                30,
                0.01
            )
        }

        self.prev_gray = None
        self.prev_points = None
        self.prev_timestamp = None
        self.prev_shape = None

        self.old_points = None
        self.new_points = None

        self.frame_count = 0
        self.valid_count = 0
        self.invalid_count = 0
        self.duplicate_count = 0
        self.gap_count = 0

        self.data = {

            "version": "1.0",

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

            "processing_ms": None,

            "timestamp": None,
            "frame_age": None,
            "dt": None,

            "frame_count": 0,
            "valid_count": 0,
            "invalid_count": 0,
            "duplicate_count": 0,
            "gap_count": 0,

            "valid": False,

            "metric_valid": False,
            "ready_for_control": False,

            "status": "INITIALIZING"
        }

    @staticmethod
    def valid_number(value):

        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        )

    def invalidate(self, status):

        self.invalid_count += 1

        self.old_points = None
        self.new_points = None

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
            "dt": None,

            "valid": False,

            "metric_valid": False,
            "ready_for_control": False,

            "invalid_count":
                self.invalid_count,

            "status": status
        })

    def clear_tracking(self):

        self.prev_gray = None
        self.prev_points = None
        self.prev_timestamp = None
        self.prev_shape = None

        self.old_points = None
        self.new_points = None

    def prepare_frame(self, frame):

        if not isinstance(frame, np.ndarray):

            return None

        if frame.size == 0:

            return None

        if frame.dtype != np.uint8:

            return None

        if frame.ndim == 2:

            gray = frame

        elif (
            frame.ndim == 3
            and frame.shape[2] == 3
        ):

            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

        elif (
            frame.ndim == 3
            and frame.shape[2] == 4
        ):

            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGRA2GRAY
            )

        else:

            return None

        if min(gray.shape[:2]) < 2:

            return None

        gray = cv2.resize(

            gray,

            (self.width, self.height),

            interpolation=cv2.INTER_AREA
        )

        return gray

    def detect_features(self, gray):

        return cv2.goodFeaturesToTrack(

            gray,

            mask=None,

            **self.feature_params
        )

    def save_reference(
        self,
        gray,
        timestamp,
        shape
    ):

        self.prev_gray = gray.copy()

        self.prev_points = (
            self.detect_features(gray)
        )

        self.prev_timestamp = timestamp

        self.prev_shape = shape

    def finish(self, start_time):

        elapsed = (
            time.perf_counter()
            - start_time
        ) * 1000.0

        self.data.update({

            "processing_ms": elapsed,

            "frame_count":
                self.frame_count,

            "valid_count":
                self.valid_count,

            "invalid_count":
                self.invalid_count,

            "duplicate_count":
                self.duplicate_count,

            "gap_count":
                self.gap_count
        })

        return self.get_data()

    def update(self, frame, timestamp):

        with self.lock:

            start_time = time.perf_counter()

            try:

                return self._update(
                    frame,
                    timestamp,
                    start_time
                )

            except cv2.error:

                self.clear_tracking()

                self.invalidate(
                    "OPENCV_ERROR"
                )

                return self.finish(
                    start_time
                )

    def _update(
        self,
        frame,
        timestamp,
        start_time
    ):

        if not self.valid_number(timestamp):

            self.clear_tracking()

            self.invalidate(
                "INVALID_TIMESTAMP"
            )

            return self.finish(start_time)

        age = time.monotonic() - timestamp

        if age < 0 or age > self.frame_timeout:

            self.clear_tracking()

            self.invalidate(
                "STALE_FRAME"
            )

            return self.finish(start_time)

        if self.prev_timestamp is not None:

            if timestamp == self.prev_timestamp:

                self.duplicate_count += 1

                return self.finish(start_time)

            if timestamp < self.prev_timestamp:

                self.clear_tracking()

                self.invalidate(
                    "TIMESTAMP_ERROR"
                )

                return self.finish(start_time)

        gray = self.prepare_frame(frame)

        if gray is None:

            self.clear_tracking()

            self.invalidate(
                "INVALID_FRAME"
            )

            return self.finish(start_time)

        shape = frame.shape

        self.frame_count += 1

        self.data["timestamp"] = timestamp

        if self.prev_gray is None:

            self.save_reference(
                gray,
                timestamp,
                shape
            )

            self.invalidate(
                "FIRST_FRAME"
            )

            self.data["detected_points"] = (

                len(self.prev_points)

                if self.prev_points is not None

                else 0
            )

            return self.finish(start_time)

        dt = timestamp - self.prev_timestamp

        if (
            dt > self.max_frame_gap
            or dt <= 0
        ):

            self.gap_count += 1

            self.save_reference(
                gray,
                timestamp,
                shape
            )

            self.invalidate(
                "FRAME_GAP"
            )

            return self.finish(start_time)

        if shape != self.prev_shape:

            self.save_reference(
                gray,
                timestamp,
                shape
            )

            self.invalidate(
                "FRAME_SIZE_CHANGED"
            )

            return self.finish(start_time)

        if (
            self.prev_points is None
            or len(self.prev_points)
            < self.min_points
        ):

            self.save_reference(
                gray,
                timestamp,
                shape
            )

            self.invalidate(
                "INSUFFICIENT_FEATURES"
            )

            return self.finish(start_time)

        detected_count = len(
            self.prev_points
        )

        next_points, status, error = (
            cv2.calcOpticalFlowPyrLK(

                self.prev_gray,

                gray,

                self.prev_points,

                None,

                **self.lk_params
            )
        )

        if (
            next_points is None
            or status is None
        ):

            self.save_reference(
                gray,
                timestamp,
                shape
            )

            self.invalidate(
                "TRACKING_FAILED"
            )

            return self.finish(start_time)

        old = self.prev_points.reshape(-1, 2)

        new = next_points.reshape(-1, 2)

        forward_mask = (

            (status.reshape(-1) == 1)

            & np.isfinite(new).all(axis=1)

            & (new[:, 0] >= 0)

            & (new[:, 0] < self.width)

            & (new[:, 1] >= 0)

            & (new[:, 1] < self.height)
        )

        old = old[forward_mask]

        new = new[forward_mask]

        tracked_count = len(new)

        if tracked_count < self.min_points:

            self.save_reference(
                gray,
                timestamp,
                shape
            )

            self.invalidate(
                "LOW_TRACKING_COUNT"
            )

            self.data["detected_points"] = (
                detected_count
            )

            self.data["tracked_points"] = (
                tracked_count
            )

            return self.finish(start_time)

        backward_points, backward_status, _ = (
            cv2.calcOpticalFlowPyrLK(

                gray,

                self.prev_gray,

                new.reshape(-1, 1, 2),

                None,

                **self.lk_params
            )
        )

        if (
            backward_points is None
            or backward_status is None
        ):

            self.save_reference(
                gray,
                timestamp,
                shape
            )

            self.invalidate(
                "BACKWARD_TRACKING_FAILED"
            )

            return self.finish(start_time)

        backward_points = (
            backward_points.reshape(-1, 2)
        )

        fb_error = np.linalg.norm(

            old - backward_points,

            axis=1
        )

        fb_mask = (

            (backward_status.reshape(-1) == 1)

            & np.isfinite(fb_error)

            & (fb_error <= self.fb_threshold)
        )

        old = old[fb_mask]

        new = new[fb_mask]

        fb_error = fb_error[fb_mask]

        if len(new) < self.min_points:

            self.save_reference(
                gray,
                timestamp,
                shape
            )

            self.invalidate(
                "LOW_FB_COUNT"
            )

            return self.finish(start_time)

        flow = new - old

        median_flow = np.median(

            flow,

            axis=0
        )

        deviation = np.linalg.norm(

            flow - median_flow,

            axis=1
        )

        median_deviation = float(
            np.median(deviation)
        )

        mad = float(

            np.median(

                np.abs(
                    deviation
                    - median_deviation
                )
            )
        )

        threshold = max(

            2.0,

            median_deviation
            + 3.0 * 1.4826 * mad
        )

        inlier_mask = (

            np.isfinite(deviation)

            & (deviation <= threshold)
        )

        old = old[inlier_mask]

        new = new[inlier_mask]

        flow = flow[inlier_mask]

        fb_error = fb_error[inlier_mask]

        valid_points = len(flow)

        if valid_points < self.min_points:

            self.save_reference(
                gray,
                timestamp,
                shape
            )

            self.invalidate(
                "LOW_INLIER_COUNT"
            )

            return self.finish(start_time)

        median_flow = np.median(

            flow,

            axis=0
        )

        dx = float(median_flow[0])
        dy = float(median_flow[1])

        vx = dx / dt
        vy = dy / dt

        motion = math.hypot(dx, dy)

        motion_speed = math.hypot(
            vx,
            vy
        )

        tracking_ratio = (

            valid_points

            / max(1, detected_count)
        )

        mean_fb_error = float(

            np.mean(fb_error)
        )

        final_deviation = np.linalg.norm(

            flow - median_flow,

            axis=1
        )

        flow_mad = float(

            np.median(final_deviation)
        )

        point_score = min(

            1.0,

            valid_points / 80.0
        )

        fb_score = max(

            0.0,

            1.0 - mean_fb_error
            / self.fb_threshold
        )

        consistency_score = (

            1.0

            / (1.0 + flow_mad / 5.0)
        )

        quality = (

            point_score * 0.30

            + tracking_ratio * 0.25

            + fb_score * 0.25

            + consistency_score * 0.20
        )

        quality = float(

            np.clip(
                quality,
                0.0,
                1.0
            )
        )

        valid = (

            valid_points >= self.min_points

            and tracking_ratio >= 0.25

            and quality >= 0.5
        )

        self.old_points = old.copy()

        self.new_points = new.copy()

        self.save_reference(
            gray,
            timestamp,
            shape
        )

        if valid:

            self.valid_count += 1

        else:

            self.invalid_count += 1

        self.data.update({

            "dx_px": dx,
            "dy_px": dy,

            "vx_px_s": vx,
            "vy_px_s": vy,

            "motion_px": motion,

            "motion_speed_px_s":
                motion_speed,

            "detected_points":
                detected_count,

            "tracked_points":
                tracked_count,

            "valid_points":
                valid_points,

            "tracking_ratio":
                tracking_ratio,

            "fb_error":
                mean_fb_error,

            "flow_mad":
                flow_mad,

            "quality":
                quality,

            "dt": dt,

            "valid": valid,

            "metric_valid": False,

            "ready_for_control": False,

            "status": (

                "FLOW_READY"

                if valid

                else "LOW_QUALITY"
            )
        })

        return self.finish(start_time)

    def get_data(self):

        with self.lock:

            result = copy.deepcopy(
                self.data
            )

        timestamp = result.get(
            "timestamp"
        )

        if self.valid_number(timestamp):

            age = (
                time.monotonic()
                - timestamp
            )

            result["frame_age"] = age

            if (
                age < 0
                or age > self.frame_timeout
            ):

                result.update({

                    "dx_px": None,
                    "dy_px": None,

                    "vx_px_s": None,
                    "vy_px_s": None,

                    "motion_px": None,

                    "motion_speed_px_s": None,

                    "quality": 0.0,

                    "valid": False,

                    "status": "STALE_FRAME"
                })

        result["metric_valid"] = False

        result["ready_for_control"] = False

        return result

    def get_flow(self):

        data = self.get_data()

        if not data["valid"]:

            return None

        return (

            data["dx_px"],

            data["dy_px"]
        )

    def get_velocity(self):

        data = self.get_data()

        if not data["valid"]:

            return None

        return (

            data["vx_px_s"],

            data["vy_px_s"]
        )

    def get_visualization(self, frame):

        with self.lock:

            gray = self.prepare_frame(frame)

            if gray is None:

                return None

            image = cv2.cvtColor(

                gray,

                cv2.COLOR_GRAY2BGR
            )

            data = self.get_data()

            if (
                data["valid"]
                and self.old_points is not None
                and self.new_points is not None
            ):

                for old, new in zip(

                    self.old_points,

                    self.new_points
                ):

                    x1, y1 = map(
                        int,
                        old
                    )

                    x2, y2 = map(
                        int,
                        new
                    )

                    cv2.circle(

                        image,

                        (x2, y2),

                        3,

                        (0, 255, 0),

                        -1
                    )

                    cv2.arrowedLine(

                        image,

                        (x1, y1),

                        (x2, y2),

                        (0, 255, 255),

                        1,

                        tipLength=0.3
                    )

            lines = [

                f"Status: {data['status']}",

                f"Points: {data['valid_points']}",

                f"Quality: {data['quality']:.2f}",

                f"DX: {data['dx_px']}",

                f"DY: {data['dy_px']}"
            ]

            for i, line in enumerate(lines):

                cv2.putText(

                    image,

                    line,

                    (10, 20 + i * 20),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.45,

                    (255, 255, 255),

                    1,

                    cv2.LINE_AA
                )

            return image

    def reset(self):

        with self.lock:

            fresh = OpticalFlow()

            self.__dict__.update({

                key: value

                for key, value
                in fresh.__dict__.items()

                if key != "lock"
            })