import time
import threading
import logging
import copy
import math
from datetime import datetime

import psutil
import config


class Telemetry:

    def __init__(self, drone_controller, camera_stream=None, baro_receiver=None):

        self.controller = drone_controller
        self.camera = camera_stream
        self.baro = baro_receiver

        self.running = False
        self.thread = None

        self.stop_event = threading.Event()
        self.data_lock = threading.Lock()

        self.latest_data = {}

        self.update_hz = 10
        self.performance_interval = 1.0

        self.start_time = None

        self.cpu_percent = 0.0
        self.ram_percent = 0.0
        self.ram_used_mb = 0.0
        self.process_ram_mb = 0.0

        self.last_performance_update = 0.0

        self.process = psutil.Process()
        self.logger = logging.getLogger("Telemetry")

        self.error = None

    def start(self):

        if self.running:
            return True

        if not self.controller.connected:
            print("Telemetry rejected: drone not connected.")
            return False

        self.start_time = time.monotonic()
        self.last_performance_update = 0.0

        self.error = None

        self.stop_event.clear()
        self.running = True

        psutil.cpu_percent(interval=None)

        self.thread = threading.Thread(
            target=self._update_loop,
            name="TelemetryThread",
            daemon=True
        )

        self.thread.start()

        print("Telemetry started.")
        return True

    def _update_performance(self):

        now = time.monotonic()

        if (
            now - self.last_performance_update
            < self.performance_interval
        ):
            return

        memory = psutil.virtual_memory()

        self.cpu_percent = psutil.cpu_percent(
            interval=None
        )

        self.ram_percent = memory.percent

        self.ram_used_mb = (
            memory.total - memory.available
        ) / (1024 ** 2)

        self.process_ram_mb = (
            self.process.memory_info().rss
            / (1024 ** 2)
        )

        self.last_performance_update = now

    def _update_loop(self):

        interval = 1.0 / self.update_hz

        try:

            while not self.stop_event.is_set():

                loop_start = time.monotonic()

                self._update_performance()

                data = self._collect_data()

                with self.data_lock:
                    self.latest_data = data

                elapsed = (
                    time.monotonic() - loop_start
                )

                wait_time = max(
                    0.0,
                    interval - elapsed
                )

                self.stop_event.wait(wait_time)

        except Exception as e:

            self.error = str(e)

            self.logger.exception(
                "Telemetry update failed"
            )

        finally:

            self.running = False

    def _collect_data(self):

        state = self.controller.get_state()

        now = time.monotonic()

        state_age = self.controller.get_state_age()

        ext_baro_data = None
        if self.baro is not None:
            p, t, alt_m = self.baro.get_latest()
            if p is not None:
                ext_baro_data = {
                    "pressure_hpa": p,
                    "temperature_c": t,
                    "relative_alt_m": alt_m,
                    "relative_alt_cm": round(alt_m * 100.0, 2)
                }

        data = {

            "timestamp": time.time(),

            "datetime": datetime.now().isoformat(),

            "runtime_sec": (
                now - self.start_time
                if self.start_time is not None
                else 0.0
            ),

            "connection": {
                "connected": self.controller.connected,
                "flying": self.controller.flying,
                "state_age": (
                    state_age
                    if math.isfinite(state_age)
                    else None
                ),
                "state_healthy": (
                    self.controller.connected
                    and state_age <= config.STATE_TIMEOUT_SEC
                )
            },

            "battery": {
                "percent": state.get("bat"),
                "flight_time": state.get("time")
            },

            "altitude": {
                "height_cm": state.get("h"),
                "tof_cm": state.get("tof"),
                "internal_barometer_raw": state.get("baro"),
                "external_barometer": ext_baro_data
            },

            "attitude": {
                "pitch": state.get("pitch"),
                "roll": state.get("roll"),
                "yaw": state.get("yaw")
            },

            "velocity": {
                "x": state.get("vgx"),
                "y": state.get("vgy"),
                "z": state.get("vgz")
            },

            "acceleration": {
                "x": state.get("agx"),
                "y": state.get("agy"),
                "z": state.get("agz")
            },

            "temperature": {
                "low": state.get("templ"),
                "high": state.get("temph")
            },

            "mission_pad": {
                "id": state.get("mid"),
                "x": state.get("x"),
                "y": state.get("y"),
                "z": state.get("z"),
                "mpry": state.get("mpry"),
                "detected": (
                    state.get("mid") in range(1, 9)
                )
            },

            "localization": {
                "x": None,
                "y": None,
                "z": None,
                "yaw": None,
                "valid": False
            },

            "performance": {
                "cpu_percent": self.cpu_percent,
                "ram_percent": self.ram_percent,
                "ram_used_mb": self.ram_used_mb,
                "process_ram_mb": self.process_ram_mb
            },

            "system": {
                "mode": "STANDBY",
                "autonomous_enabled":
                    config.ALLOW_AUTONOMOUS_FLIGHT,
                "server_connected": False,
                "mission_active": False
            }
        }

        if self.camera is not None:

            width, height = (
                self.camera.get_resolution()
            )

            camera_age = self.camera.get_frame_age()

            data["camera"] = {
                "running": self.camera.running,
                "healthy": self.camera.is_healthy(),
                "width": width,
                "height": height,
                "fps": self.camera.get_fps(),
                "frame_age": (
                    camera_age
                    if math.isfinite(camera_age)
                    else None
                )
            }

        else:

            data["camera"] = {
                "running": False,
                "healthy": False,
                "width": 0,
                "height": 0,
                "fps": 0.0,
                "frame_age": None
            }

        return data

    def get_data(self):

        with self.data_lock:
            return copy.deepcopy(self.latest_data)

    def get_battery(self):

        data = self.get_data()

        return data.get(
            "battery", {}
        ).get("percent")

    def is_healthy(self):

        data = self.get_data()

        return (
            self.running
            and self.error is None
            and data.get(
                "connection", {}
            ).get("state_healthy", False)
        )

    def stop(self):

        self.stop_event.set()

        if self.thread is not None:
            self.thread.join(timeout=2)

        if (
            self.thread is not None
            and self.thread.is_alive()
        ):
            print("Telemetry shutdown timeout.")
            return False

        self.running = False

        print("Telemetry stopped.")
        return True