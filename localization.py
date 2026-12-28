import time
import math
import copy
import logging
import threading

import config

from height_estimator import HeightEstimator


class Localization:

    def __init__(self, controller):

        self.controller = controller
        self.logger = logging.getLogger("Localization")

        self.running = False
        self.thread = None
        self.lock = threading.RLock()
        self.stop_event = threading.Event()

        self.update_hz = config.LOCALIZATION_HZ

        self.height_estimator = HeightEstimator()

        self.last_timestamp = None
        self.initial_yaw = None
        self.initial_baro = None

        self.sample_count = 0
        self.duplicate_count = 0
        self.invalid_count = 0
        self.gap_count = 0

        self.data = {

            "x": None,
            "y": None,
            "z": None,
            "yaw": None,

            "raw_yaw": None,
            "pitch": None,
            "roll": None,

            "vgx": None,
            "vgy": None,
            "vgz": None,

            "agx": None,
            "agy": None,
            "agz": None,

            "height_cm": None,
            "tof_cm": None,

            "barometer_raw": None,
            "barometer_relative_cm": None,

            "candidate_z": None,
            "vertical_speed": None,

            "height_status": "INITIALIZING",
            "height_fusion_mode": "NONE",
            "height_confidence": 0.0,
            "height_uncertainty_cm": None,

            "height_estimate_available": False,
            "height_ready_for_control": False,

            "obstacle_below": False,

            "weight_sdk": 0.0,
            "weight_tof": 0.0,
            "weight_barometer": 0.0,

            "state_timestamp": None,
            "state_age": None,
            "dt": None,

            "sample_count": 0,
            "duplicate_count": 0,
            "invalid_count": 0,
            "gap_count": 0,

            "sensor_healthy": False,
            "horizontal_valid": False,
            "vertical_valid": False,
            "position_valid": False,

            "status": "INITIALIZING",
            "confidence": 0.0
        }

    @staticmethod
    def valid_number(value):

        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        )

    @staticmethod
    def normalize_angle(angle):

        return (
            angle + 180.0
        ) % 360.0 - 180.0

    def invalidate_height(self, status):

        self.data.update({

            "z": None,
            "candidate_z": None,
            "vertical_speed": None,

            "height_status": status,
            "height_fusion_mode": "NONE",

            "height_confidence": 0.0,
            "height_uncertainty_cm": None,

            "height_estimate_available": False,
            "height_ready_for_control": False,

            "vertical_valid": False,
            "position_valid": False,

            "weight_sdk": 0.0,
            "weight_tof": 0.0,
            "weight_barometer": 0.0
        })

    def invalidate_state(self, status):

        self.invalid_count += 1

        self.data.update({

            "invalid_count": self.invalid_count,

            "sensor_healthy": False,
            "horizontal_valid": False,
            "position_valid": False,

            "confidence": 0.0,

            "status": status
        })

        self.invalidate_height(status)

    def start(self):

        if self.running:
            return

        self.stop_event.clear()

        self.running = True

        self.thread = threading.Thread(

            target=self._run,

            name="LocalizationThread",

            daemon=True
        )

        self.thread.start()

        self.logger.info(
            "Localization started"
        )

        self.logger.info(
            "Height Estimator V3 enabled"
        )

    def _run(self):

        interval = 1.0 / self.update_hz

        while not self.stop_event.is_set():

            start_time = time.monotonic()

            try:

                self.update()

            except Exception as error:

                self.logger.exception(

                    "Localization error: %s",

                    error
                )

                with self.lock:

                    self.invalidate_state(
                        "ERROR"
                    )

            elapsed = (
                time.monotonic() - start_time
            )

            self.stop_event.wait(

                max(
                    0.0,
                    interval - elapsed
                )
            )

    def update(self):

        state = self.controller.get_state()

        flight_status = (
            self.controller.get_flight_status()
        )

        timestamp = state.get(
            "_received_monotonic"
        )

        now = time.monotonic()

        with self.lock:

            if not self.valid_number(timestamp):

                self.invalidate_state(
                    "NO_STATE"
                )

                return

            age = now - timestamp

            self.data["state_age"] = age

            if (
                age < 0
                or age > config.STATE_TIMEOUT_SEC
            ):

                self.invalidate_state(
                    "STALE_STATE"
                )

                return

            if timestamp == self.last_timestamp:

                self.duplicate_count += 1

                self.data["duplicate_count"] = (
                    self.duplicate_count
                )

                return

            if (
                self.last_timestamp is not None
                and timestamp < self.last_timestamp
            ):

                self.invalidate_state(
                    "TIMESTAMP_ERROR"
                )

                return

            dt = None

            if self.last_timestamp is not None:

                dt = (
                    timestamp
                    - self.last_timestamp
                )

                if dt > config.STATE_TIMEOUT_SEC:

                    self.gap_count += 1

                    dt = None

            self.last_timestamp = timestamp

            raw_yaw = state.get("yaw")

            raw_baro = state.get("baro")

            relative_yaw = None

            relative_baro = None

            if self.valid_number(raw_yaw):

                if self.initial_yaw is None:

                    if flight_status == "GROUND":

                        self.initial_yaw = raw_yaw

                if self.initial_yaw is not None:

                    relative_yaw = (
                        self.normalize_angle(

                            raw_yaw
                            - self.initial_yaw
                        )
                    )

            if self.valid_number(raw_baro):

                if self.initial_baro is None:

                    if flight_status == "GROUND":

                        self.initial_baro = raw_baro

                if self.initial_baro is not None:

                    relative_baro = (

                        raw_baro
                        - self.initial_baro

                    ) * 100.0

            height_data = (
                self.height_estimator.update(

                    state,

                    flight_status
                )
            )

            height_valid = bool(
                height_data["valid"]
            )

            estimate_available = bool(
                height_data["estimate_available"]
            )

            z = None

            vertical_speed = None

            if height_valid:

                z = height_data["z"]

                vertical_speed = (
                    height_data["vertical_speed"]
                )

            candidate_z = None

            if estimate_available:

                candidate_z = (
                    height_data["candidate_z"]
                )

            self.sample_count += 1

            self.data.update({

                "x": None,
                "y": None,

                "z": z,

                "yaw": relative_yaw,

                "raw_yaw": raw_yaw,

                "pitch": state.get("pitch"),
                "roll": state.get("roll"),

                "vgx": state.get("vgx"),
                "vgy": state.get("vgy"),
                "vgz": state.get("vgz"),

                "agx": state.get("agx"),
                "agy": state.get("agy"),
                "agz": state.get("agz"),

                "height_cm": state.get("h"),

                "tof_cm": state.get("tof"),

                "barometer_raw": raw_baro,

                "barometer_relative_cm":
                    relative_baro,

                "candidate_z":
                    candidate_z,

                "vertical_speed":
                    vertical_speed,

                "height_status":
                    height_data["status"],

                "height_fusion_mode":
                    height_data["fusion_mode"],

                "height_confidence":
                    height_data["confidence"],

                "height_uncertainty_cm":
                    height_data["uncertainty_cm"],

                "height_estimate_available":
                    estimate_available,

                "height_ready_for_control":
                    False,

                "obstacle_below":
                    height_data["obstacle_below"],

                "weight_sdk":
                    height_data["weight_sdk"],

                "weight_tof":
                    height_data["weight_tof"],

                "weight_barometer":
                    height_data["weight_barometer"],

                "state_timestamp": timestamp,

                "state_age": age,

                "dt": dt,

                "sample_count":
                    self.sample_count,

                "duplicate_count":
                    self.duplicate_count,

                "invalid_count":
                    self.invalid_count,

                "gap_count":
                    self.gap_count,

                "sensor_healthy": True,

                "horizontal_valid": False,

                "vertical_valid":
                    height_valid,

                "position_valid": False,

                "status": "SENSOR_ONLY",

                "confidence": 0.0
            })

    def get_data(self):

        with self.lock:

            result = copy.deepcopy(
                self.data
            )

        timestamp = result.get(
            "state_timestamp"
        )

        if self.valid_number(timestamp):

            age = (
                time.monotonic()
                - timestamp
            )

            result["state_age"] = age

            if (
                age < 0
                or age > config.STATE_TIMEOUT_SEC
            ):

                result["sensor_healthy"] = False

                result["horizontal_valid"] = False
                result["vertical_valid"] = False
                result["position_valid"] = False

                result["height_estimate_available"] = False

                result["height_ready_for_control"] = False

                result["height_status"] = (
                    "STALE_STATE"
                )

                result["height_fusion_mode"] = "NONE"

                result["height_confidence"] = 0.0

                result["height_uncertainty_cm"] = None

                result["confidence"] = 0.0

                result["z"] = None

                result["candidate_z"] = None

                result["vertical_speed"] = None

                result["status"] = "STALE_STATE"

        return result

    def get_position(self):

        data = self.get_data()

        return (

            data["x"],

            data["y"],

            data["z"]
        )

    def get_yaw(self):

        return self.get_data()["yaw"]

    def get_height(self):

        data = self.get_data()

        if not data["vertical_valid"]:

            return None

        return data["z"]

    def get_candidate_height(self):

        data = self.get_data()

        if not data["height_estimate_available"]:

            return None

        return data["candidate_z"]

    def get_vertical_speed(self):

        data = self.get_data()

        if not data["vertical_valid"]:

            return None

        return data["vertical_speed"]

    def get_height_data(self):

        return self.get_data()

    def is_healthy(self):

        return self.get_data()[
            "sensor_healthy"
        ]

    def stop(self):

        self.stop_event.set()

        if self.thread is not None:

            self.thread.join(
                timeout=2.0
            )

            if self.thread.is_alive():

                self.logger.warning(
                    "Localization thread did not stop"
                )

                return False

        self.running = False

        with self.lock:

            self.data["sensor_healthy"] = False

            self.data["horizontal_valid"] = False

            self.data["position_valid"] = False

            self.invalidate_height(
                "STOPPED"
            )

            self.data["status"] = "STOPPED"

        self.logger.info(
            "Localization stopped"
        )

        return True