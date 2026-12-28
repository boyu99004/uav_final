import math
import time
import copy
import statistics
import threading

from collections import deque

import config


class HeightEstimator:

    def __init__(self):

        self.lock = threading.RLock()

        self.reference_samples = deque(maxlen=30)

        self.baro_reference = None
        self.last_timestamp = None

        self.height = None
        self.vertical_speed = None

        self.obstacle_count = 0
        self.clear_count = 0

        self.obstacle_below = False

        self.sample_count = 0
        self.invalid_count = 0

        self.data = {
            "z": None,
            "vertical_speed": None,

            "sdk_height_cm": None,
            "tof_cm": None,
            "tof_corrected_cm": None,

            "barometer_raw": None,
            "barometer_relative_cm": None,
            "barometer_reference": None,
            "baseline_samples": 0,

            "sdk_valid": False,
            "tof_valid": False,
            "barometer_valid": False,

            "obstacle_below": False,

            "weight_sdk": 0.0,
            "weight_tof": 0.0,
            "weight_barometer": 0.0,

            "difference_sdk_tof": None,
            "difference_sdk_baro": None,
            "difference_tof_baro": None,

            "fusion_mode": "NONE",
            "sensor_disagreement": False,

            "state_timestamp": None,
            "state_age": None,

            "sample_count": 0,
            "invalid_count": 0,

            "estimate_available": False,

            "valid": False,
            "confidence": 0.0,
            "status": "INITIALIZING"
        }

    @staticmethod
    def valid_number(value):

        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        )

    @staticmethod
    def difference(a, b):

        if a is None or b is None:
            return None

        return abs(a - b)

    def invalidate(self, status):

        self.invalid_count += 1

        self.height = None
        self.vertical_speed = None

        self.obstacle_count = 0
        self.clear_count = 0

        self.data.update({
            "z": None,
            "vertical_speed": None,

            "valid": False,
            "estimate_available": False,
            "confidence": 0.0,

            "weight_sdk": 0.0,
            "weight_tof": 0.0,
            "weight_barometer": 0.0,

            "fusion_mode": "NONE",

            "invalid_count": self.invalid_count,

            "status": status
        })

    def update(self, state, flight_status):

        with self.lock:

            return self._update(
                state,
                flight_status
            )

    def _update(self, state, flight_status):

        timestamp = state.get(
            "_received_monotonic"
        )

        if not self.valid_number(timestamp):

            self.invalidate("NO_STATE")

            return self.get_data()

        age = time.monotonic() - timestamp

        self.data["state_age"] = age

        if age < 0 or age > config.STATE_TIMEOUT_SEC:

            self.invalidate("STALE_STATE")

            return self.get_data()

        if self.last_timestamp is not None:

            if timestamp == self.last_timestamp:

                return self.get_data()

            if timestamp < self.last_timestamp:

                self.invalidate("TIMESTAMP_ERROR")

                return self.get_data()

        dt = None

        if self.last_timestamp is not None:

            dt = timestamp - self.last_timestamp

            if dt > config.STATE_TIMEOUT_SEC:

                dt = None

                self.height = None
                self.vertical_speed = None

                self.obstacle_count = 0
                self.clear_count = 0

        self.last_timestamp = timestamp

        sdk_height = state.get("h")
        tof = state.get("tof")
        barometer = state.get("baro")

        pitch = state.get("pitch")
        roll = state.get("roll")

        sdk_valid = (
            self.valid_number(sdk_height)
            and 0 <= sdk_height <= 500
        )

        attitude_valid = (
            self.valid_number(pitch)
            and self.valid_number(roll)
            and abs(pitch) <= 20
            and abs(roll) <= 20
        )

        tof_valid = (
            self.valid_number(tof)
            and 10 <= tof <= 300
            and attitude_valid
        )

        barometer_available = (
            self.valid_number(barometer)
        )

        self.sample_count += 1

        self.data.update({
            "sdk_height_cm": sdk_height,
            "tof_cm": tof,
            "barometer_raw": barometer,

            "sdk_valid": sdk_valid,
            "tof_valid": tof_valid,
            "barometer_valid": False,

            "tof_corrected_cm": None,
            "barometer_relative_cm": None,

            "difference_sdk_tof": None,
            "difference_sdk_baro": None,
            "difference_tof_baro": None,

            "sensor_disagreement": False,

            "state_timestamp": timestamp,

            "sample_count": self.sample_count
        })

        if flight_status == "GROUND":

            ground_confirmed = (
                sdk_valid
                and sdk_height == 0
                and tof_valid
                and tof <= 20
            )

            if not ground_confirmed:

                self.invalidate(
                    "GROUND_NOT_CONFIRMED"
                )

                return self.get_data()

            if barometer_available:

                self.reference_samples.append(
                    barometer
                )

                if len(self.reference_samples) >= 20:

                    self.baro_reference = (
                        statistics.median(
                            self.reference_samples
                        )
                    )

            self.height = 0.0
            self.vertical_speed = 0.0

            self.obstacle_count = 0
            self.clear_count = 0
            self.obstacle_below = False

            self.data.update({
                "z": 0.0,
                "vertical_speed": 0.0,

                "barometer_reference":
                    self.baro_reference,

                "baseline_samples":
                    len(self.reference_samples),

                "obstacle_below": False,

                "weight_sdk": 0.0,
                "weight_tof": 0.0,
                "weight_barometer": 0.0,

                "fusion_mode": "GROUND",

                "estimate_available": True,
                "valid": True,
                "confidence": 0.8,

                "status": (
                    "GROUND_READY"
                    if self.baro_reference is not None
                    else "GROUND_CALIBRATING"
                )
            })

            return self.get_data()

        if flight_status != "FLYING":

            self.invalidate(
                "FLIGHT_STATUS_UNCERTAIN"
            )

            return self.get_data()

        relative_baro = None

        if (
            barometer_available
            and self.baro_reference is not None
        ):

            relative_baro = (
                barometer - self.baro_reference
            ) * 100.0

        barometer_valid = (
            self.valid_number(relative_baro)
            and -30 <= relative_baro <= 500
        )

        sdk_value = (
            float(sdk_height)
            if sdk_valid
            else None
        )

        baro_value = (
            float(relative_baro)
            if barometer_valid
            else None
        )

        tof_corrected = None

        if tof_valid:

            tof_corrected = (
                tof
                * math.cos(math.radians(pitch))
                * math.cos(math.radians(roll))
            )

        diff_sdk_tof = self.difference(
            sdk_value,
            tof_corrected
        )

        diff_sdk_baro = self.difference(
            sdk_value,
            baro_value
        )

        diff_tof_baro = self.difference(
            tof_corrected,
            baro_value
        )

        sdk_tof_agree = (
            diff_sdk_tof is not None
            and diff_sdk_tof <= 30
        )

        sdk_baro_agree = (
            diff_sdk_baro is not None
            and diff_sdk_baro <= 40
        )

        tof_baro_agree = (
            diff_tof_baro is not None
            and diff_tof_baro <= 30
        )

        sensor_disagreement = any([
            diff_sdk_tof is not None
            and not sdk_tof_agree,

            diff_sdk_baro is not None
            and not sdk_baro_agree,

            diff_tof_baro is not None
            and not tof_baro_agree
        ])

        self.data.update({
            "tof_corrected_cm":
                tof_corrected,

            "barometer_relative_cm":
                relative_baro,

            "barometer_valid":
                barometer_valid,

            "difference_sdk_tof":
                diff_sdk_tof,

            "difference_sdk_baro":
                diff_sdk_baro,

            "difference_tof_baro":
                diff_tof_baro,

            "sensor_disagreement":
                sensor_disagreement
        })

        reference_height = None

        if sdk_baro_agree:

            reference_height = (
                sdk_value * 0.65
                + baro_value * 0.35
            )

        if (
            tof_valid
            and reference_height is not None
        ):

            difference = (
                reference_height - tof_corrected
            )

            if difference > 30:

                self.obstacle_count += 1
                self.clear_count = 0

            elif abs(difference) <= 15:

                self.clear_count += 1
                self.obstacle_count = 0

            else:

                self.obstacle_count = 0
                self.clear_count = 0

            if self.obstacle_count >= 3:

                self.obstacle_below = True

            if self.clear_count >= 5:

                self.obstacle_below = False

        else:

            self.obstacle_count = 0
            self.clear_count = 0

        tof_usable = (
            tof_valid
            and not self.obstacle_below
        )

        weight_sdk = 0.0
        weight_tof = 0.0
        weight_barometer = 0.0

        valid = False
        confidence = 0.0

        fusion_mode = "NONE"
        status = "NO_VALID_HEIGHT"

        if (
            sdk_tof_agree
            and sdk_baro_agree
            and tof_baro_agree
            and tof_usable
        ):

            weight_sdk = 0.35
            weight_tof = 0.45
            weight_barometer = 0.20

            valid = True
            confidence = 0.85

            fusion_mode = "ALL"
            status = "FUSED"

        elif (
            sdk_baro_agree
            and (
                not tof_usable
                or (
                    not sdk_tof_agree
                    and not tof_baro_agree
                )
            )
        ):

            weight_sdk = 0.65
            weight_barometer = 0.35

            valid = True
            confidence = 0.55

            fusion_mode = "SDK_BARO"

            status = (
                "OBSTACLE_BELOW"
                if self.obstacle_below
                else "PARTIAL_FUSION"
            )

        elif (
            sdk_tof_agree
            and tof_usable
            and (
                not barometer_valid
                or (
                    not sdk_baro_agree
                    and not tof_baro_agree
                )
            )
        ):

            weight_sdk = 0.45
            weight_tof = 0.55

            valid = True
            confidence = 0.60

            fusion_mode = "SDK_TOF"
            status = "PARTIAL_FUSION"

        elif (
            tof_baro_agree
            and tof_usable
            and not sdk_tof_agree
            and not sdk_baro_agree
        ):

            weight_tof = 0.65
            weight_barometer = 0.35

            valid = False
            confidence = 0.35

            fusion_mode = "TOF_BARO"
            status = "UNVERIFIED_PAIR"

        elif sdk_valid:

            weight_sdk = 1.0

            valid = False
            confidence = 0.20

            fusion_mode = (
                "CONFLICT"
                if sensor_disagreement
                else "SINGLE_SDK"
            )

            status = "DEGRADED"

        elif barometer_valid:

            weight_barometer = 1.0

            valid = False
            confidence = 0.15

            fusion_mode = "SINGLE_BARO"
            status = "DEGRADED"

        elif tof_usable:

            weight_tof = 1.0

            valid = False
            confidence = 0.10

            fusion_mode = "SINGLE_TOF"
            status = "DEGRADED"

        else:

            self.invalidate("NO_VALID_HEIGHT")

            return self.get_data()

        total_weight = (
            weight_sdk
            + weight_tof
            + weight_barometer
        )

        if total_weight <= 0:

            self.invalidate("NO_VALID_HEIGHT")

            return self.get_data()

        weight_sdk /= total_weight
        weight_tof /= total_weight
        weight_barometer /= total_weight

        fused_height = (
            weight_sdk * (
                sdk_value
                if sdk_value is not None
                else 0.0
            )
            + weight_tof * (
                tof_corrected
                if tof_corrected is not None
                else 0.0
            )
            + weight_barometer * (
                baro_value
                if baro_value is not None
                else 0.0
            )
        )

        fused_height = max(
            0.0,
            fused_height
        )

        previous_valid = self.data["valid"]

        previous_mode = self.data["fusion_mode"]

        if (
            self.height is None
            or dt is None
            or previous_valid != valid
            or previous_mode != fusion_mode
        ):

            filtered_height = fused_height

            vertical_speed = None

        else:

            alpha = 1.0 - math.exp(
                -dt / 0.25
            )

            filtered_height = (
                self.height
                + alpha * (
                    fused_height - self.height
                )
            )

            measured_speed = (
                filtered_height - self.height
            ) / dt

            if self.vertical_speed is None:

                vertical_speed = measured_speed

            else:

                vertical_speed = (
                    self.vertical_speed * 0.7
                    + measured_speed * 0.3
                )

        self.height = filtered_height
        self.vertical_speed = vertical_speed

        self.data.update({
            "z": filtered_height,

            "vertical_speed":
                vertical_speed,

            "obstacle_below":
                self.obstacle_below,

            "weight_sdk":
                weight_sdk,

            "weight_tof":
                weight_tof,

            "weight_barometer":
                weight_barometer,

            "fusion_mode":
                fusion_mode,

            "estimate_available": True,

            "valid": valid,
            "confidence": confidence,

            "status": status
        })

        return self.get_data()

    def get_data(self):

        with self.lock:

            result = copy.deepcopy(
                self.data
            )

        timestamp = result.get(
            "state_timestamp"
        )

        if self.valid_number(timestamp):

            age = time.monotonic() - timestamp

            result["state_age"] = age

            if (
                age < 0
                or age > config.STATE_TIMEOUT_SEC
            ):

                result["valid"] = False

                result["estimate_available"] = False

                result["confidence"] = 0.0

                result["status"] = "STALE_STATE"

                result["z"] = None

                result["vertical_speed"] = None

        return result

    def get_height(self):

        data = self.get_data()

        if not data["valid"]:

            return None

        return data["z"]

    def get_candidate_height(self):

        data = self.get_data()

        if not data["estimate_available"]:

            return None

        return data["z"]

    def get_vertical_speed(self):

        data = self.get_data()

        if not data["valid"]:

            return None

        return data["vertical_speed"]

    def is_valid(self):

        return self.get_data()["valid"]

    def reset(self):

        with self.lock:

            fresh = HeightEstimator()

            self.__dict__.update({
                key: value
                for key, value
                in fresh.__dict__.items()
                if key != "lock"
            })