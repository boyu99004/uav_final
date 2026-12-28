import math
import time

import numpy as np


class RotationCompensation:

    def __init__(
        self,
        fx=400.0,
        fy=400.0,
        cx=239.5,
        cy=179.5,
        width=480,
        height=360
    ):

        self.width = int(width)
        self.height = int(height)

        self.min_points = 20
        self.max_rotation_deg = 20.0

        self.calibration_verified = False
        self.extrinsic_verified = False
        self.time_sync_verified = False

        self.K = np.array([
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0]
        ], dtype=np.float64)

        if (
            not np.isfinite(self.K).all()
            or fx <= 0
            or fy <= 0
            or self.width <= 0
            or self.height <= 0
        ):

            raise ValueError(
                "Invalid camera parameters"
            )

        self.K_inv = np.linalg.inv(self.K)

        self.last_data = self.empty_data(
            "INITIALIZING"
        )

    @staticmethod
    def empty_data(status):

        return {
            "status": status,

            "valid": False,
            "metric_valid": False,
            "ready_for_control": False,

            "raw_dx": None,
            "raw_dy": None,

            "rotation_dx": None,
            "rotation_dy": None,

            "residual_dx": None,
            "residual_dy": None,

            "residual_vx": None,
            "residual_vy": None,

            "raw_motion_rms": None,
            "residual_motion_rms": None,

            "residual_mad": None,

            "rotation_angle_deg": None,

            "input_points": 0,
            "valid_points": 0,
            "valid_ratio": 0.0,

            "dt": None,
            "processing_ms": None
        }

    @staticmethod
    def rotation_x(angle_deg):

        angle = math.radians(angle_deg)

        c = math.cos(angle)
        s = math.sin(angle)

        return np.array([
            [1, 0, 0],
            [0, c, -s],
            [0, s, c]
        ], dtype=np.float64)

    @staticmethod
    def rotation_y(angle_deg):

        angle = math.radians(angle_deg)

        c = math.cos(angle)
        s = math.sin(angle)

        return np.array([
            [c, 0, s],
            [0, 1, 0],
            [-s, 0, c]
        ], dtype=np.float64)

    @staticmethod
    def rotation_z(angle_deg):

        angle = math.radians(angle_deg)

        c = math.cos(angle)
        s = math.sin(angle)

        return np.array([
            [c, -s, 0],
            [s, c, 0],
            [0, 0, 1]
        ], dtype=np.float64)

    @classmethod
    def camera_orientation(
        cls,
        angle_x,
        angle_y,
        angle_z
    ):

        rx = cls.rotation_x(angle_x)
        ry = cls.rotation_y(angle_y)
        rz = cls.rotation_z(angle_z)

        return rz @ ry @ rx

    @staticmethod
    def is_rotation_matrix(matrix):

        try:

            matrix = np.asarray(
                matrix,
                dtype=np.float64
            )

        except (TypeError, ValueError):

            return False

        if matrix.shape != (3, 3):

            return False

        if not np.isfinite(matrix).all():

            return False

        orthogonal = np.allclose(
            matrix.T @ matrix,
            np.eye(3),
            atol=1e-6
        )

        determinant_valid = np.isclose(
            np.linalg.det(matrix),
            1.0,
            atol=1e-6
        )

        return bool(
            orthogonal
            and determinant_valid
        )

    @classmethod
    def relative_rotation(
        cls,
        previous_orientation,
        current_orientation
    ):

        if not cls.is_rotation_matrix(
            previous_orientation
        ):

            raise ValueError(
                "Invalid previous orientation"
            )

        if not cls.is_rotation_matrix(
            current_orientation
        ):

            raise ValueError(
                "Invalid current orientation"
            )

        previous_orientation = np.asarray(
            previous_orientation,
            dtype=np.float64
        )

        current_orientation = np.asarray(
            current_orientation,
            dtype=np.float64
        )

        return (
            current_orientation.T
            @ previous_orientation
        )

    @staticmethod
    def rotation_angle(matrix):

        cosine = (
            np.trace(matrix) - 1.0
        ) / 2.0

        cosine = np.clip(
            cosine,
            -1.0,
            1.0
        )

        return float(
            np.degrees(
                np.arccos(cosine)
            )
        )

    @staticmethod
    def prepare_points(points):

        if points is None:

            return None

        try:

            points = np.asarray(
                points,
                dtype=np.float64
            )

        except (ValueError, TypeError):

            return None

        if (
            points.ndim == 3
            and points.shape[1:] == (1, 2)
        ):

            points = points.reshape(-1, 2)

        if (
            points.ndim != 2
            or points.shape[1] != 2
        ):

            return None

        return points

    def inside_image(self, points):

        return (
            np.isfinite(points).all(axis=1)

            & (points[:, 0] >= 0)
            & (points[:, 0] < self.width)

            & (points[:, 1] >= 0)
            & (points[:, 1] < self.height)
        )

    def project_rotation(
        self,
        points,
        relative_rotation
    ):

        points = self.prepare_points(
            points
        )

        if points is None:

            raise ValueError(
                "Invalid feature points"
            )

        if not self.is_rotation_matrix(
            relative_rotation
        ):

            raise ValueError(
                "Invalid rotation matrix"
            )

        homogeneous = np.column_stack([
            points,
            np.ones(len(points))
        ])

        rays = (
            self.K_inv
            @ homogeneous.T
        ).T

        rotated_rays = (
            relative_rotation
            @ rays.T
        ).T

        projected = (
            self.K
            @ rotated_rays.T
        ).T

        depth = projected[:, 2]

        valid = (

            np.isfinite(projected).all(axis=1)

            & (depth > 1e-8)
        )

        output = np.full(
            (len(points), 2),
            np.nan,
            dtype=np.float64
        )

        output[valid] = (
            projected[valid, :2]
            / depth[valid, None]
        )

        return output, valid

    def finish(self, data, start_time):

        data["processing_ms"] = (
            time.perf_counter()
            - start_time
        ) * 1000.0

        data["metric_valid"] = False
        data["ready_for_control"] = False

        data["calibration_verified"] = (
            self.calibration_verified
        )

        data["extrinsic_verified"] = (
            self.extrinsic_verified
        )

        data["time_sync_verified"] = (
            self.time_sync_verified
        )

        self.last_data = data.copy()

        return data

    def compensate(
        self,
        old_points,
        new_points,
        relative_rotation,
        dt
    ):

        start_time = time.perf_counter()

        data = self.empty_data(
            "INITIALIZING"
        )

        if (

            not isinstance(
                dt,
                (int, float)
            )

            or isinstance(dt, bool)

            or not math.isfinite(dt)

            or dt <= 0

            or dt > 0.3
        ):

            data["status"] = (
                "INVALID_DT"
            )

            return self.finish(
                data,
                start_time
            )

        data["dt"] = dt

        old_points = self.prepare_points(
            old_points
        )

        new_points = self.prepare_points(
            new_points
        )

        if (
            old_points is None
            or new_points is None
            or old_points.shape
            != new_points.shape
        ):

            data["status"] = (
                "INVALID_POINTS"
            )

            return self.finish(
                data,
                start_time
            )

        data["input_points"] = len(
            old_points
        )

        if len(old_points) < self.min_points:

            data["status"] = (
                "INSUFFICIENT_POINTS"
            )

            return self.finish(
                data,
                start_time
            )

        if not self.is_rotation_matrix(
            relative_rotation
        ):

            data["status"] = (
                "INVALID_ROTATION"
            )

            return self.finish(
                data,
                start_time
            )

        relative_rotation = np.asarray(
            relative_rotation,
            dtype=np.float64
        )

        angle = self.rotation_angle(
            relative_rotation
        )

        data["rotation_angle_deg"] = angle

        if angle > self.max_rotation_deg:

            data["status"] = (
                "ROTATION_TOO_LARGE"
            )

            return self.finish(
                data,
                start_time
            )

        projected, projection_valid = (
            self.project_rotation(
                old_points,
                relative_rotation
            )
        )

        mask = (

            projection_valid

            & self.inside_image(
                old_points
            )

            & self.inside_image(
                new_points
            )

            & self.inside_image(
                projected
            )
        )

        old = old_points[mask]
        new = new_points[mask]
        predicted = projected[mask]

        valid_points = len(old)

        data["valid_points"] = (
            valid_points
        )

        data["valid_ratio"] = (

            valid_points

            / max(
                1,
                len(old_points)
            )
        )

        if (

            valid_points
            < self.min_points

            or data["valid_ratio"] < 0.5
        ):

            data["status"] = (
                "LOW_VALID_POINTS"
            )

            return self.finish(
                data,
                start_time
            )

        raw_flow = new - old

        rotation_flow = (
            predicted - old
        )

        residual_flow = (
            new - predicted
        )

        raw_median = np.median(
            raw_flow,
            axis=0
        )

        rotation_median = np.median(
            rotation_flow,
            axis=0
        )

        residual_median = np.median(
            residual_flow,
            axis=0
        )

        residual_deviation = (
            np.linalg.norm(
                residual_flow
                - residual_median,
                axis=1
            )
        )

        raw_rms = float(
            np.sqrt(
                np.mean(
                    np.sum(
                        raw_flow ** 2,
                        axis=1
                    )
                )
            )
        )

        residual_rms = float(
            np.sqrt(
                np.mean(
                    np.sum(
                        residual_flow ** 2,
                        axis=1
                    )
                )
            )
        )

        dx = float(
            residual_median[0]
        )

        dy = float(
            residual_median[1]
        )

        data.update({

            "raw_dx":
                float(raw_median[0]),

            "raw_dy":
                float(raw_median[1]),

            "rotation_dx":
                float(rotation_median[0]),

            "rotation_dy":
                float(rotation_median[1]),

            "residual_dx": dx,

            "residual_dy": dy,

            "residual_vx": dx / dt,

            "residual_vy": dy / dt,

            "raw_motion_rms":
                raw_rms,

            "residual_motion_rms":
                residual_rms,

            "residual_mad":
                float(
                    np.median(
                        residual_deviation
                    )
                ),

            "valid": True,

            "status":
                "COMPENSATION_READY"
        })

        return self.finish(
            data,
            start_time
        )

    def get_data(self):

        return self.last_data.copy()

    def reset(self):

        self.last_data = (
            self.empty_data(
                "INITIALIZING"
            )
        )