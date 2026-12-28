import cv2
import numpy as np
import math

import config


class Dashboard:

    def __init__(self):

        self.camera_width = 960
        self.camera_height = 720
        self.panel_width = 360
        self.localization_width = 400

        self.background = (24, 28, 34)
        self.panel_color = (38, 43, 52)

        self.white = (240, 240, 240)
        self.gray = (165, 175, 185)
        self.green = (100, 220, 100)
        self.yellow = (0, 210, 255)
        self.red = (60, 60, 255)

        self.window_created = False

    def text(
        self, image, value, x, y,
        scale=0.55, color=None,
        thickness=1
    ):

        if color is None:
            color = self.white

        cv2.putText(
            image,
            str(value),
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            thickness,
            cv2.LINE_AA
        )

    def number(self, value, digits=1):

        if isinstance(value, (int, float)):
            if math.isfinite(value):
                return f"{value:.{digits}f}"

        return "N/A"

    def draw(
        self,
        camera,
        telemetry,
        safety,
        controller,
        localization=None,
        optical_flow_worker=None
    ):

        frame = camera.get_frame()

        width = self.camera_width
        height = self.camera_height
        panel = self.panel_width

        state_age = controller.get_state_age()
        camera_age = camera.get_frame_age()

        state_healthy = (
            controller.connected
            and math.isfinite(state_age)
            and state_age <= config.STATE_TIMEOUT_SEC
        )

        camera_healthy = camera.is_healthy()

        canvas = np.full(
            (height + 80, width + panel + self.localization_width, 3),
            self.background,
            dtype=np.uint8
        )

        cv2.rectangle(
            canvas,
            (width, 40),
            (width + panel - 1, height + 40),
            self.panel_color,
            -1
        )

        if (
            camera_healthy
            and frame is not None
            and frame.size > 0
        ):

            h, w = frame.shape[:2]

            scale = min(
                width / w,
                height / h
            )

            new_width = max(1, int(w * scale))
            new_height = max(1, int(h * scale))

            resized = cv2.resize(
                frame,
                (new_width, new_height)
            )

            x = (width - new_width) // 2
            y = 40 + (height - new_height) // 2

            canvas[
                y:y + new_height,
                x:x + new_width
            ] = resized

        else:

            self.text(
                canvas,
                "CAMERA SIGNAL LOST",
                285, 350,
                0.9, self.red, 2
            )

            self.text(
                canvas,
                "Live image unavailable",
                300, 390,
                0.65, self.white
            )

            self.text(
                canvas,
                "Do not rely on camera navigation",
                245, 425,
                0.65, self.yellow
            )

        data = telemetry.get_data()

        battery = data.get("battery", {})
        altitude = data.get("altitude", {})
        attitude = data.get("attitude", {})
        velocity = data.get("velocity", {})
        temperature = data.get("temperature", {})
        performance = data.get("performance", {})

        if not state_healthy:

            battery = {}
            altitude = {}
            attitude = {}
            velocity = {}
            temperature = {}

        battery_value = battery.get("percent")

        flight_status = controller.get_flight_status()

        if not state_healthy:
            flight_status = "UNKNOWN"

        safety_level = safety.level.value

        safety_color = {
            "NORMAL": self.green,
            "WARNING": self.yellow,
            "CRITICAL": self.red
        }.get(safety_level, self.gray)

        self.text(
            canvas,
            f"UAV CONTROL SYSTEM V{config.PROJECT_VERSION}",
            15, 27,
            0.7, self.white, 2
        )

        if state_healthy:

            connection_text = "CONNECTED"
            connection_color = self.green

        elif controller.connected:

            connection_text = "STATE SIGNAL LOST"
            connection_color = self.red

        else:

            connection_text = "DISCONNECTED"
            connection_color = self.red

        self.text(
            canvas,
            connection_text,
            width + 20, 27,
            0.6, connection_color, 2
        )

        px = width + 20

        self.text(
            canvas, "FLIGHT STATUS",
            px, 68, 0.5, self.gray
        )

        flight_color = (
            self.red
            if flight_status in (
                "UNCERTAIN",
                "UNKNOWN",
                "DISCONNECTED"
            )
            else self.green
        )

        self.text(
            canvas,
            flight_status,
            px, 98,
            0.85, flight_color, 2
        )

        self.text(
            canvas, "BATTERY",
            px, 128, 0.5, self.gray
        )

        battery_color = self.gray
        battery_text = "N/A"

        if isinstance(battery_value, (int, float)):

            if (
                math.isfinite(battery_value)
                and 0 <= battery_value <= 100
            ):

                battery_text = f"{battery_value}%"

                if battery_value > 50:
                    battery_color = self.green

                elif battery_value > 30:
                    battery_color = self.yellow

                else:
                    battery_color = self.red

        self.text(
            canvas,
            battery_text,
            px, 162,
            1.1, battery_color, 2
        )

        cv2.rectangle(
            canvas,
            (px, 176),
            (px + 310, 188),
            (75, 80, 90),
            -1
        )

        if battery_text != "N/A":

            bar_width = int(
                310 * battery_value / 100
            )

            if bar_width > 0:

                cv2.rectangle(
                    canvas,
                    (px, 176),
                    (px + bar_width, 188),
                    battery_color,
                    -1
                )

        rows = [

            (
                "Height",
                self.number(
                    altitude.get("height_cm"), 0
                ) + " cm"
            ),

            (
                "ToF",
                self.number(
                    altitude.get("tof_cm"), 0
                ) + " cm"
            ),

            (
                "Barometer",
                self.number(
                    altitude.get(
                        "internal_barometer_raw"
                    ), 2
                )
            ),

            (
                "Pitch",
                self.number(attitude.get("pitch"), 0)
            ),

            (
                "Roll",
                self.number(attitude.get("roll"), 0)
            ),

            (
                "Yaw",
                self.number(attitude.get("yaw"), 0)
            ),

            (
                "Velocity XYZ",
                ", ".join([
                    self.number(velocity.get("x"), 0),
                    self.number(velocity.get("y"), 0),
                    self.number(velocity.get("z"), 0)
                ])
            ),

            (
                "Temperature",
                self.number(
                    temperature.get("high"), 0
                ) + " C"
            ),

            (
                "FPS",
                self.number(camera.get_fps())
                if camera_healthy
                else "N/A"
            ),

            (
                "State Age",
                self.number(state_age, 3) + " s"
            ),

            (
                "Camera Age",
                self.number(camera_age, 3) + " s"
            ),

            (
                "CPU",
                self.number(
                    performance.get("cpu_percent")
                ) + "%"
            ),

            (
                "RAM",
                self.number(
                    performance.get("ram_percent")
                ) + "%"
            ),

            (
                "Height Limit",
                f"{config.MIN_FLIGHT_HEIGHT_CM}"
                f" - {config.MAX_FLIGHT_HEIGHT_CM} cm"
            )
        ]

        y = 220

        for label, value in rows:

            value_color = self.white

            if label == "State Age" and not state_healthy:
                value_color = self.red

            if label == "Camera Age" and not camera_healthy:
                value_color = self.red

            if label == "Temperature":

                temp = temperature.get("high")

                if isinstance(temp, (int, float)):

                    if temp >= 70:
                        value_color = self.red

                    elif temp >= 60:
                        value_color = self.yellow

            self.text(
                canvas,
                label,
                px, y,
                0.48, self.gray
            )

            self.text(
                canvas,
                value,
                px + 145, y,
                0.5, value_color
            )

            y += 25

        cv2.line(
            canvas,
            (px, y),
            (width + panel - 20, y),
            (80, 85, 95),
            1
        )

        y += 26

        self.text(
            canvas,
            f"Safety: {safety_level}",
            px, y,
            0.65, safety_color, 2
        )

        y += 25

        takeoff_enabled = (
            config.ALLOW_MANUAL_TAKEOFF
            and safety.allow_takeoff
            and state_healthy
            and camera_healthy
            and not controller.flight_uncertain
            and not controller.flying
        )

        takeoff_text = (
            "ENABLED"
            if takeoff_enabled
            else "DISABLED"
        )

        self.text(
            canvas,
            f"Takeoff: {takeoff_text}",
            px, y,
            0.55,
            self.green if takeoff_enabled
            else self.yellow
        )

        y += 25

        self.text(
            canvas,
            "Mission Pad: OFF",
            px, y, 0.5, self.gray
        )

        y += 23

        self.text(
            canvas,
            "SERVER: OFFLINE",
            px, y, 0.5, self.gray
        )

        self.draw_localization(canvas, width + panel, state_healthy, localization)

        if optical_flow_worker is not None:
            self.draw_optical_flow(canvas, optical_flow_worker, camera_healthy)

        footer_y = height + 65

        if controller.flight_uncertain:

            message = (
                "FLIGHT UNCERTAIN - REQUEST LANDING"
            )

            footer_color = self.red

        elif not state_healthy:

            message = (
                "STATE SIGNAL LOST - FLIGHT DATA INVALID"
            )

            footer_color = self.red

        elif not camera_healthy:

            message = (
                "CAMERA SIGNAL LOST - VISUAL CONTACT REQUIRED"
            )

            footer_color = self.red

        elif safety.warnings:

            message = " | ".join(safety.warnings)

            footer_color = safety_color

        else:

            message = (
                "T: Takeoff   L: Land   "
                "SPACE: Hover   ESC: Exit"
            )

            footer_color = self.white

        self.text(
            canvas,
            message[:125],
            15, footer_y,
            0.55, footer_color
        )

        if not self.window_created:

            cv2.namedWindow(
                "UAV Live Camera",
                cv2.WINDOW_NORMAL
            )

            self.window_created = True

        cv2.imshow(
            "UAV Live Camera",
            canvas
        )

    def draw_localization(self, canvas, left, state_healthy, localization):
        right = left + self.localization_width
        cv2.rectangle(canvas, (left + 4, 40),
                      (right - 1, self.camera_height + 40),
                      self.panel_color, -1)
        x = left + 20
        data = localization.get_data() if localization is not None else {}
        healthy = state_healthy and bool(data.get("sensor_healthy"))
        if not healthy:
            data = {}
        vertical = bool(data.get("vertical_valid"))
        available = bool(data.get("height_estimate_available"))
        self.text(canvas, "LOCALIZATION", x, 68, 0.65, self.white, 2)
        self.text(canvas, "SENSOR ONLINE" if healthy else "SENSOR OFFLINE",
                  x, 98, 0.65, self.green if healthy else self.red, 2)

        def fmt(key, unit="", allowed=True):
            value = self.number(data.get(key)) if allowed else "N/A"
            return value + unit if value != "N/A" else value

        def row(label, value, y, color=None):
            self.text(canvas, label, x, y, 0.48, self.gray)
            self.text(canvas, value, x + 170, y, 0.48, color)

        rows = [
            ("Position X", fmt("x", " cm", bool(data.get("horizontal_valid")))),
            ("Position Y", fmt("y", " cm", bool(data.get("horizontal_valid")))),
            ("Fused Z", fmt("z", " cm", vertical)),
            ("Relative Yaw", fmt("yaw", " deg")),
            ("Candidate Z", fmt("candidate_z", " cm", available)),
            ("Vertical speed", fmt("vertical_speed", " cm/s", vertical)),
            ("Height status", data.get("height_status", "N/A")),
            ("Fusion mode", data.get("height_fusion_mode", "N/A")),
            ("Confidence score", fmt("height_confidence")),
            ("Uncertainty index", fmt("height_uncertainty_cm", " cm")),
            ("Obstacle below", ("SUSPECTED" if data.get("obstacle_below")
                               else "NOT FLAGGED") if available else "N/A"),
        ]
        for i, (label, value) in enumerate(rows):
            row(label, value, 130 + i * 25,
                self.yellow if label == "Candidate Z" else None)

        self.text(canvas, "FUSION WEIGHTS", x, 420, 0.55, self.gray, 2)
        for i, (label, key) in enumerate([
            ("SDK", "weight_sdk"), ("ToF", "weight_tof"),
            ("Barometer", "weight_barometer")
        ]):
            y = 450 + i * 32
            value = data.get(key) if available else None
            valid_weight = isinstance(value, (int, float)) and math.isfinite(value)
            self.text(canvas, label, x, y, 0.48, self.gray)
            cv2.rectangle(canvas, (x + 110, y - 10),
                          (x + 275, y), (75, 80, 90), -1)
            if valid_weight:
                pixels = int(165 * max(0, min(1, value)))
                if pixels > 0:
                    cv2.rectangle(canvas, (x + 110, y - 10),
                                  (x + 110 + pixels, y), self.green, -1)
            self.text(canvas, f"{value:.0%}" if valid_weight else "N/A",
                      x + 285, y, 0.48)

        flags = [
            ("Sensor healthy", healthy),
            ("Horizontal valid", bool(data.get("horizontal_valid"))),
            ("Vertical valid", vertical),
            ("Position valid", bool(data.get("position_valid"))),
            ("Height control", False),
        ]
        for i, (label, value) in enumerate(flags):
            row(label, "YES" if value else "NO", 555 + i * 26,
                self.green if value else self.yellow)
        self.text(canvas, "MONITOR ONLY - NOT FOR CONTROL",
                  x, 716, 0.48, self.yellow, 1)

    def draw_optical_flow(self, canvas, worker, camera_healthy):
        width = self.camera_width
        height = self.camera_height
        half = height // 2
        original = canvas[40:40 + height, :width].copy()
        # Keep the full camera field of view, without stretching it.
        top = cv2.resize(original, (width // 2, half), interpolation=cv2.INTER_AREA)
        canvas[40:40 + height, :width] = self.background
        offset = (width - top.shape[1]) // 2
        canvas[40:40 + half, offset:offset + top.shape[1]] = top
        self.text(canvas, "LIVE CAMERA", 15, 65, 0.55, self.white, 1)
        y0 = 40 + half
        cv2.line(canvas, (0, y0), (width - 1, y0), self.gray, 1)
        data = worker.get_data()
        online = camera_healthy and bool(data.get("worker_healthy"))
        valid = online and bool(data.get("valid"))
        image = worker.get_visualization() if online else None
        if image is not None and image.size:
            view = cv2.resize(image, (width // 2, half), interpolation=cv2.INTER_AREA)
            canvas[y0:y0 + half, :width // 2] = view
        else:
            self.text(canvas, "FLOW IMAGE UNAVAILABLE", 20, y0 + 80, 0.6, self.yellow)
        x = width // 2 + 20
        self.text(canvas, "OPTICAL FLOW | MONITOR ONLY", x, y0 + 25, 0.55, self.gray)
        status = data.get("status", "N/A") if online else data.get("worker_status", "OFFLINE")
        self.text(canvas, status, x, y0 + 52, 0.65, self.green if valid else self.yellow, 2)

        def fmt(key, digits=2, require_valid=False):
            if not online or (require_valid and not valid):
                return "N/A"
            return self.number(data.get(key), digits)

        ratio = data.get("valid_ratio") if online else None
        rows = [
            ("DX / DY (px)", fmt("dx_px", require_valid=True) + " / " + fmt("dy_px", require_valid=True)),
            ("VX / VY (px/s)", fmt("vx_px_s", require_valid=True) + " / " + fmt("vy_px_s", require_valid=True)),
            ("Valid points", fmt("valid_points", 0)),
            ("Quality score", fmt("quality")),
            ("Actual Hz", fmt("actual_hz")),
            ("Mean / P95 (ms)", fmt("mean_processing_ms") + " / " + fmt("p95_processing_ms")),
            ("Recent valid ratio", self.number(ratio * 100) + "%" if isinstance(ratio, (int, float)) else "N/A"),
            ("Errors / overruns", str(data.get("worker_error_count", 0)) + " / " + str(data.get("overrun_count", 0))),
            ("Metric / control", "OFF / OFF"),
        ]
        for i, (label, value) in enumerate(rows):
            y = y0 + 81 + i * 27
            self.text(canvas, label, x, y, 0.48, self.gray)
            self.text(canvas, value, x + 185, y, 0.5, self.white)