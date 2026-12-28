import math
import time
import statistics

from collections import deque

import config

from height_estimator_v2 import (
    HeightEstimator as HeightEstimatorV2
)


class HeightEstimator(HeightEstimatorV2):

    def __init__(self):

        super().__init__()

        self.window_size = 10

        self.history = {
            "sdk": deque(maxlen=self.window_size),
            "tof": deque(maxlen=self.window_size),
            "barometer": deque(maxlen=self.window_size)
        }

        self.previous_timestamp = None
        self.previous_flight_status = None

        self.candidate_z = None
        self.filtered_z = None
        self.filtered_speed = None

        self.previous_weights = None
        self.previous_mode = None

        self.mode_switch_count = 0

        self.data.update({
            "version": "3.0",

            "candidate_z": None,

            "sdk_median": None,
            "tof_median": None,
            "barometer_median": None,

            "sdk_mad": None,
            "tof_mad": None,
            "barometer_mad": None,

            "reliability_sdk": 0.0,
            "reliability_tof": 0.0,
            "reliability_barometer": 0.0,

            "source_spread_cm": None,

            "uncertainty_cm": None,

            "mode_switch_count": 0,

            "history_samples": 0,

            "height_ready_for_control": False
        })

    def clear_history(self):

        for history in self.history.values():

            history.clear()

        self.candidate_z = None

        self.filtered_z = None
        self.filtered_speed = None

        self.previous_weights = None
        self.previous_mode = None

    def clear_output(self):

        self.data.update({
            "candidate_z": None,

            "sdk_median": None,
            "tof_median": None,
            "barometer_median": None,

            "sdk_mad": None,
            "tof_mad": None,
            "barometer_mad": None,

            "reliability_sdk": 0.0,
            "reliability_tof": 0.0,
            "reliability_barometer": 0.0,

            "source_spread_cm": None,
            "uncertainty_cm": None,

            "history_samples": 0,

            "height_ready_for_control": False
        })

    def calculate_statistics(self, name):

        values = self.history[name]

        if not values:

            return None, None, 0.0

        median = statistics.median(values)

        deviations = [
            abs(value - median)
            for value in values
        ]

        mad = statistics.median(deviations)

        if len(values) < 3:

            reliability = 0.5

        else:

            reliability = 1.0 / (
                1.0 + mad / 10.0
            )

        reliability = max(
            0.1,
            min(1.0, reliability)
        )

        return median, mad, reliability

    def add_history(self, name, value):

        if self.valid_number(value):

            self.history[name].append(
                float(value)
            )

        else:

            self.history[name].clear()

    @staticmethod
    def low_pass(previous, measurement, dt, tau):

        if previous is None or dt is None:

            return measurement

        if dt <= 0:

            return previous

        alpha = 1.0 - math.exp(
            -dt / tau
        )

        return previous + alpha * (
            measurement - previous
        )

    def update(self, state, flight_status):

        with self.lock:

            timestamp = state.get(
                "_received_monotonic"
            )

            previous_timestamp = (
                self.previous_timestamp
            )

            previous_status = (
                self.previous_flight_status
            )

            previous_base_timestamp = (
                self.last_timestamp
            )

            result = super().update(
                state,
                flight_status
            )

            timestamp_valid = (
                self.valid_number(timestamp)
                and self.last_timestamp == timestamp
            )

            if not timestamp_valid:

                self.clear_history()
                self.clear_output()

                self.previous_timestamp = None
                self.previous_flight_status = None

                return self.get_data()

            if (
                previous_base_timestamp == timestamp
            ):

                return self.get_data()

            dt = None

            if previous_timestamp is not None:

                dt = timestamp - previous_timestamp

                if (
                    dt <= 0
                    or dt > config.STATE_TIMEOUT_SEC
                ):

                    self.clear_history()

                    dt = None

            if flight_status != previous_status:

                self.clear_history()

                dt = None

            self.previous_timestamp = timestamp

            self.previous_flight_status = (
                flight_status
            )

            if not result["estimate_available"]:

                self.clear_history()
                self.clear_output()

                return self.get_data()

            if flight_status == "GROUND":

                self.clear_history()
                self.clear_output()

                self.candidate_z = 0.0
                self.filtered_z = 0.0
                self.filtered_speed = 0.0

                self.data.update({
                    "candidate_z": 0.0,
                    "z": 0.0,
                    "vertical_speed": 0.0,

                    "uncertainty_cm": None,

                    "height_ready_for_control": False
                })

                return self.get_data()

            if flight_status != "FLYING":

                self.clear_history()
                self.clear_output()

                return self.get_data()

            sdk = (
                result["sdk_height_cm"]
                if result["sdk_valid"]
                else None
            )

            tof = (
                result["tof_corrected_cm"]
                if result["tof_valid"]
                else None
            )

            barometer = (
                result["barometer_relative_cm"]
                if result["barometer_valid"]
                else None
            )

            self.add_history("sdk", sdk)

            self.add_history("tof", tof)

            self.add_history(
                "barometer",
                barometer
            )

            sdk_median, sdk_mad, rel_sdk = (
                self.calculate_statistics("sdk")
            )

            tof_median, tof_mad, rel_tof = (
                self.calculate_statistics("tof")
            )

            baro_median, baro_mad, rel_baro = (
                self.calculate_statistics(
                    "barometer"
                )
            )

            source_values = [
                value
                for value in (
                    sdk,
                    tof,
                    barometer
                )
                if self.valid_number(value)
            ]

            source_spread = None

            if len(source_values) >= 2:

                source_spread = (
                    max(source_values)
                    - min(source_values)
                )

            mode = result["fusion_mode"]

            if (
                self.previous_mode is not None
                and mode != self.previous_mode
            ):

                self.mode_switch_count += 1

            self.previous_mode = mode

            values = [
                sdk,
                tof,
                barometer
            ]

            base_weights = [
                result["weight_sdk"],
                result["weight_tof"],
                result["weight_barometer"]
            ]

            reliability = [
                rel_sdk,
                rel_tof,
                rel_baro
            ]

            weights = []

            for value, weight, quality in zip(
                values,
                base_weights,
                reliability
            ):

                if (
                    value is None
                    or weight <= 0
                ):

                    weights.append(0.0)

                else:

                    weights.append(
                        weight * quality
                    )

            total_weight = sum(weights)

            if total_weight <= 0:

                self.clear_history()
                self.clear_output()

                self.invalidate(
                    "NO_VALID_HEIGHT"
                )

                return self.get_data()

            weights = [
                weight / total_weight
                for weight in weights
            ]

            if self.previous_weights is not None:

                smooth_weights = []

                for old, new in zip(
                    self.previous_weights,
                    weights
                ):

                    if new <= 0:

                        smooth_weights.append(0.0)

                    else:

                        smooth_weights.append(
                            old * 0.6 + new * 0.4
                        )

                total = sum(smooth_weights)

                if total > 0:

                    weights = [
                        weight / total
                        for weight in smooth_weights
                    ]

            self.previous_weights = weights.copy()

            fused_height = sum(

                value * weight

                for value, weight in zip(
                    values,
                    weights
                )

                if value is not None

            )

            fused_height = max(
                0.0,
                fused_height
            )

            self.candidate_z = self.low_pass(

                self.candidate_z,

                fused_height,

                dt,

                0.6
            )

            valid = result["valid"]

            if valid:

                old_height = self.filtered_z

                self.filtered_z = self.low_pass(

                    old_height,

                    fused_height,

                    dt,

                    0.25
                )

                if (
                    old_height is not None
                    and dt is not None
                    and dt > 0
                ):

                    measured_speed = (
                        self.filtered_z
                        - old_height
                    ) / dt

                    self.filtered_speed = (
                        self.low_pass(
                            self.filtered_speed,
                            measured_speed,
                            dt,
                            0.35
                        )
                    )

                else:

                    self.filtered_speed = None

                output_z = self.filtered_z

                output_speed = self.filtered_speed

            else:

                self.filtered_z = None

                self.filtered_speed = None

                output_z = self.candidate_z

                output_speed = None

            uncertainty = None

            if source_spread is not None:

                uncertainty = max(
                    5.0,
                    source_spread / 2.0
                )

            quality_score = sum(

                weight * quality

                for weight, quality in zip(
                    weights,
                    reliability
                )
            )

            confidence = (
                result["confidence"]
                * quality_score
            )

            if not valid:

                confidence = min(
                    confidence,
                    0.35
                )

            confidence = max(
                0.0,
                min(1.0, confidence)
            )

            self.data.update({

                "z": output_z,

                "candidate_z":
                    self.candidate_z,

                "vertical_speed":
                    output_speed,

                "sdk_median":
                    sdk_median,

                "tof_median":
                    tof_median,

                "barometer_median":
                    baro_median,

                "sdk_mad":
                    sdk_mad,

                "tof_mad":
                    tof_mad,

                "barometer_mad":
                    baro_mad,

                "reliability_sdk":
                    rel_sdk,

                "reliability_tof":
                    rel_tof,

                "reliability_barometer":
                    rel_baro,

                "weight_sdk":
                    weights[0],

                "weight_tof":
                    weights[1],

                "weight_barometer":
                    weights[2],

                "source_spread_cm":
                    source_spread,

                "uncertainty_cm":
                    uncertainty,

                "mode_switch_count":
                    self.mode_switch_count,

                "history_samples":
                    max(
                        len(history)
                        for history
                        in self.history.values()
                    ),

                "confidence":
                    confidence,

                "height_ready_for_control":
                    False
            })

            return self.get_data()

    def get_data(self):

        with self.lock:

            result = super().get_data()

            if not result["estimate_available"]:

                result["candidate_z"] = None

                result["uncertainty_cm"] = None

            result[
                "height_ready_for_control"
            ] = False

            return result

    def get_candidate_height(self):

        data = self.get_data()

        if not data["estimate_available"]:

            return None

        return data["candidate_z"]

    def reset(self):

        with self.lock:

            fresh = HeightEstimator()

            self.__dict__.update({

                key: value

                for key, value

                in fresh.__dict__.items()

                if key != "lock"
            })