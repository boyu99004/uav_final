import time
import math
import logging
from dataclasses import dataclass, field
from enum import Enum

import config


class SafetyLevel(str, Enum):

    NORMAL = "NORMAL"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


class SafetyAction(str, Enum):

    NONE = "NONE"
    HOVER = "HOVER"
    RETURN_HOME = "RETURN_HOME"
    LAND = "LAND"


@dataclass
class SafetyStatus:

    level: SafetyLevel = SafetyLevel.NORMAL
    action: SafetyAction = SafetyAction.NONE

    allow_takeoff: bool = True
    allow_manual: bool = True
    allow_autonomous: bool = False

    warnings: list = field(default_factory=list)

    timestamp: float = 0.0


class SafetyController:

    def __init__(
        self,
        drone_controller,
        camera_stream=None
    ):

        self.controller = drone_controller
        self.camera = camera_stream

        self.logger = logging.getLogger(
            "SafetyController"
        )

        self.last_status = SafetyStatus()

        self.last_signature = None

    def evaluate(self, mode="MANUAL"):

        status = SafetyStatus(
            allow_autonomous=(
                config.ALLOW_AUTONOMOUS_FLIGHT
            ),
            timestamp=time.monotonic()
        )

        mode = str(mode).upper()

        if mode not in ("MANUAL", "AUTONOMOUS"):

            status.allow_takeoff = False
            status.allow_manual = False
            status.allow_autonomous = False

            self._raise_warning(
                status,
                "Unknown control mode",
                SafetyLevel.CRITICAL,
                SafetyAction.HOVER
            )

            return self._finish(status)

        if not self.controller.connected:

            status.allow_takeoff = False
            status.allow_manual = False
            status.allow_autonomous = False

            self._raise_warning(
                status,
                "Drone disconnected",
                SafetyLevel.CRITICAL,
                SafetyAction.HOVER
            )

            return self._finish(status)

        state = self.controller.get_state()

        state_age = self.controller.get_state_age()

        battery = state.get("bat")

        if (
            not state
            or not math.isfinite(state_age)
            or state_age > config.STATE_TIMEOUT_SEC
        ):

            status.allow_takeoff = False
            status.allow_manual = False
            status.allow_autonomous = False

            self._raise_warning(
                status,
                "Flight state timeout",
                SafetyLevel.CRITICAL,
                SafetyAction.HOVER
            )

        elif (
            not isinstance(battery, (int, float))
            or not math.isfinite(battery)
            or not 0 <= battery <= 100
        ):

            status.allow_takeoff = False
            status.allow_manual = False
            status.allow_autonomous = False

            self._raise_warning(
                status,
                "Invalid battery data",
                SafetyLevel.CRITICAL,
                SafetyAction.HOVER
            )

        elif battery <= config.CRITICAL_BATTERY_PERCENT:

            status.allow_takeoff = False
            status.allow_manual = False
            status.allow_autonomous = False

            self._raise_warning(
                status,
                f"Critical battery: {battery}%",
                SafetyLevel.CRITICAL,
                SafetyAction.LAND
            )

        elif battery <= config.RETURN_BATTERY_PERCENT:

            status.allow_takeoff = False
            status.allow_autonomous = False

            self._raise_warning(
                status,
                f"Low battery: {battery}%",
                SafetyLevel.WARNING,
                SafetyAction.RETURN_HOME
            )

        if config.USE_CAMERA:

            camera_healthy = (
                self.camera is not None
                and self.camera.is_healthy()
            )

            if not camera_healthy:

                status.allow_takeoff = False
                status.allow_autonomous = False

                if mode == "AUTONOMOUS":

                    self._raise_warning(
                        status,
                        "Camera unavailable",
                        SafetyLevel.CRITICAL,
                        SafetyAction.HOVER
                    )

                else:

                    self._raise_warning(
                        status,
                        "Camera unavailable",
                        SafetyLevel.WARNING,
                        SafetyAction.NONE
                    )

        if mode == "AUTONOMOUS":

            if not config.ALLOW_AUTONOMOUS_FLIGHT:

                status.allow_autonomous = False
                status.allow_takeoff = False

                self._raise_warning(
                    status,
                    "Autonomous flight disabled",
                    SafetyLevel.WARNING,
                    SafetyAction.HOVER
                )

            if config.MAX_FLIGHT_HEIGHT_CM is None:

                status.allow_autonomous = False
                status.allow_takeoff = False

                self._raise_warning(
                    status,
                    "Maximum flight height not configured",
                    SafetyLevel.WARNING,
                    SafetyAction.HOVER
                )

        if not self.controller.flying:

            status.action = SafetyAction.NONE

        return self._finish(status)

    def _raise_warning(
        self,
        status,
        message,
        level,
        action
    ):

        status.warnings.append(message)

        level_priority = {
            SafetyLevel.NORMAL: 0,
            SafetyLevel.WARNING: 1,
            SafetyLevel.CRITICAL: 2
        }

        action_priority = {
            SafetyAction.NONE: 0,
            SafetyAction.RETURN_HOME: 1,
            SafetyAction.HOVER: 2,
            SafetyAction.LAND: 3
        }

        if (
            level_priority[level]
            > level_priority[status.level]
        ):
            status.level = level

        if (
            action_priority[action]
            > action_priority[status.action]
        ):
            status.action = action

    def _finish(self, status):

        self.last_status = status

        signature = (
            status.level,
            status.action,
            tuple(status.warnings)
        )

        if signature != self.last_signature:

            if status.level != SafetyLevel.NORMAL:

                self.logger.warning(
                    "%s | %s | %s",
                    status.level.value,
                    status.action.value,
                    " | ".join(status.warnings)
                )

            self.last_signature = signature

        return status

    def get_status(self):

        status = self.last_status

        return {
            "level": status.level.value,
            "action": status.action.value,
            "allow_takeoff": status.allow_takeoff,
            "allow_manual": status.allow_manual,
            "allow_autonomous": status.allow_autonomous,
            "warnings": list(status.warnings),
            "timestamp": status.timestamp
        }

    def can_takeoff(self, mode="MANUAL"):

        status = self.evaluate(mode)

        return status.allow_takeoff

    def can_move(self, mode="MANUAL"):

        status = self.evaluate(mode)

        mode = str(mode).upper()

        if mode == "MANUAL":
            return status.allow_manual

        if mode == "AUTONOMOUS":
            return status.allow_autonomous

        return False