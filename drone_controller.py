import time
import threading
import logging
import math

from djitellopy import Tello
import config


# ==============================
# STATE TIMESTAMP COMPATIBILITY
# ==============================

_original_parse_state = Tello.parse_state


def parse_state_with_timestamp(raw_state):

    state = _original_parse_state(raw_state)

    if state:
        state["_received_monotonic"] = time.monotonic()

    return state


Tello.parse_state = staticmethod(
    parse_state_with_timestamp
)


# ==============================
# DRONE CONTROLLER
# ==============================

class DroneController:

    def __init__(self):

        original_port = Tello.CONTROL_UDP_PORT

        try:
            Tello.CONTROL_UDP_PORT = config.LOCAL_COMMAND_PORT

            self.drone = Tello(host=config.DRONE_IP)

            self.drone.address = (
                config.DRONE_IP,
                config.COMMAND_PORT
            )

        finally:
            Tello.CONTROL_UDP_PORT = original_port

        self.connected = False
        self.flying = False

        self.flight_uncertain = False
        self.last_error = None

        self.command_lock = threading.RLock()

        self.logger = logging.getLogger(
            "DroneController"
        )

    def connect(self):

        with self.command_lock:

            if self.connected:
                return True

            try:

                print("Connecting to RoboMaster TT...")

                self.drone.connect(wait_for_state=False)

                deadline = (
                    time.monotonic()
                    + config.CONNECTION_TIMEOUT
                )

                while True:

                    state = self.drone.get_current_state()

                    timestamp = state.get(
                        "_received_monotonic"
                    )

                    if timestamp is not None:

                        age = time.monotonic() - timestamp

                        if 0 <= age <= config.STATE_TIMEOUT_SEC:
                            break

                    if time.monotonic() >= deadline:

                        raise TimeoutError(
                            "State packet timeout"
                        )

                    time.sleep(0.05)

                self.connected = True
                self.last_error = None

                print("Drone connected successfully.")
                print(f"Battery: {self.get_battery()}%")

                return True

            except Exception as e:

                self.connected = False
                self.last_error = str(e)

                self.logger.error(
                    "Connection error: %s", e
                )

                return False

    def get_state(self):

        if not self.connected:
            return {}

        return self.drone.get_current_state().copy()

    def get_state_age(self):

        state = self.get_state()

        timestamp = state.get(
            "_received_monotonic"
        )

        if timestamp is None:
            return float("inf")

        age = time.monotonic() - timestamp

        if age < 0:
            return float("inf")

        return age

    def is_state_healthy(self):

        age = self.get_state_age()

        return (
            self.connected
            and math.isfinite(age)
            and age <= config.STATE_TIMEOUT_SEC
        )

    def get_battery(self):
        return self.get_state().get("bat")

    def get_height(self):
        return self.get_state().get("h")

    def get_tof(self):
        return self.get_state().get("tof")

    def get_barometer(self):
        return self.get_state().get("baro")

    def get_attitude(self):

        state = self.get_state()

        return {
            "pitch": state.get("pitch"),
            "roll": state.get("roll"),
            "yaw": state.get("yaw")
        }

    def get_velocity(self):

        state = self.get_state()

        return {
            "x": state.get("vgx"),
            "y": state.get("vgy"),
            "z": state.get("vgz")
        }

    def get_acceleration(self):

        state = self.get_state()

        return {
            "x": state.get("agx"),
            "y": state.get("agy"),
            "z": state.get("agz")
        }

    def get_temperature(self):

        state = self.get_state()

        return {
            "low": state.get("templ"),
            "high": state.get("temph")
        }

    def get_mission_pad(self):

        state = self.get_state()

        return {
            "id": state.get("mid"),
            "x": state.get("x"),
            "y": state.get("y"),
            "z": state.get("z"),
            "mpry": state.get("mpry")
        }

    def get_flight_status(self):

        if self.flight_uncertain:
            return "UNCERTAIN"

        if self.flying:
            return "FLYING"

        if self.connected:
            return "GROUND"

        return "DISCONNECTED"

    def takeoff(self):

        with self.command_lock:

            if not config.ALLOW_MANUAL_TAKEOFF:

                self.logger.warning(
                    "Takeoff disabled by configuration."
                )

                return False

            if not self.connected:
                return False

            if self.flying or self.flight_uncertain:
                return False

            if not self.is_state_healthy():

                self.logger.warning(
                    "Takeoff rejected: stale state data."
                )

                return False

            battery = self.get_battery()

            if (
                not isinstance(battery, (int, float))
                or not math.isfinite(battery)
                or not 0 <= battery <= 100
            ):

                self.logger.warning(
                    "Invalid battery data."
                )

                return False

            if battery <= config.RETURN_BATTERY_PERCENT:

                self.logger.warning(
                    "Takeoff rejected: low battery."
                )

                return False

            if config.MAX_FLIGHT_HEIGHT_CM is None:
                return False

            try:

                self.flight_uncertain = True

                self.logger.info(
                    "Sending takeoff command"
                )

                self.drone.takeoff()

                self.flying = True
                self.flight_uncertain = False
                self.last_error = None

                self.logger.info(
                    "Takeoff acknowledged"
                )

                return True

            except Exception as e:

                self.flight_uncertain = True
                self.last_error = str(e)

                self.logger.critical(
                    "Takeoff status uncertain: %s", e
                )

                self.hover()
                self.land()

                return False

    def land(self):

        with self.command_lock:

            if not self.connected:
                return False

            if not (
                self.flying
                or self.flight_uncertain
                or self.drone.is_flying
            ):
                return True

            try:

                self.flight_uncertain = True

                self.drone.send_rc_control(
                    0, 0, 0, 0
                )

                self.logger.info(
                    "Sending land command"
                )

                self.drone.land()

                self.flying = False
                self.flight_uncertain = False
                self.last_error = None

                self.logger.info(
                    "Landing acknowledged"
                )

                return True

            except Exception as e:

                self.flight_uncertain = True
                self.last_error = str(e)

                self.logger.critical(
                    "Landing not confirmed: %s", e
                )

                return False

    def apply_height_limits(self, ud):

        height = self.get_height()

        if (
            not isinstance(height, (int, float))
            or not math.isfinite(height)
        ):
            return 0

        maximum = config.MAX_FLIGHT_HEIGHT_CM
        minimum = config.MIN_FLIGHT_HEIGHT_CM

        if ud > 0:

            if maximum is None:
                return 0

            if height >= maximum - 15:
                return 0

        if ud < 0:

            if height <= minimum + 15:
                return 0

        return ud

    def send_rc(self, lr=0, fb=0, ud=0, yaw=0):

        with self.command_lock:

            if not self.connected:
                return False

            if self.flight_uncertain:

                self.hover()
                return False

            if not self.flying:
                return False

            if not self.is_state_healthy():

                self.hover()
                return False

            try:

                values = [
                    int(max(-100, min(100, value)))
                    for value in [lr, fb, ud, yaw]
                ]

                lr, fb, ud, yaw = values

                ud = self.apply_height_limits(ud)

                self.drone.send_rc_control(
                    lr, fb, ud, yaw
                )

                return True

            except Exception as e:

                self.last_error = str(e)

                self.logger.error(
                    "RC control error: %s", e
                )

                self.hover()

                return False

    def hover(self):

        with self.command_lock:

            if not self.connected:
                return False

            if not (
                self.flying
                or self.flight_uncertain
                or self.drone.is_flying
            ):
                return True

            try:

                self.drone.send_rc_control(
                    0, 0, 0, 0
                )

                return True

            except Exception as e:

                self.last_error = str(e)

                self.logger.error(
                    "Hover command failed: %s", e
                )

                return False

    def disconnect(self):

        with self.command_lock:

            if (
                self.flying
                or self.flight_uncertain
                or self.drone.is_flying
            ):

                if not self.land():

                    self.logger.critical(
                        "Landing not confirmed."
                    )

                    return False

            try:

                self.drone.end()

            except Exception as e:

                self.last_error = str(e)

                self.logger.error(
                    "Disconnect error: %s", e
                )

                return False

            self.connected = False

            print("Drone disconnected.")

            return True