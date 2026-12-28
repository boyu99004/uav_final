import time
import logging
from datetime import datetime

import cv2

import config

from baro_receiver import BaroReceiver
from auto_mission import AutoCaptureMission
from flight_trace import FlightTrace
from localization import Localization
from drone_controller import DroneController
from camera_stream import CameraStream
from telemetry import Telemetry
from safety_controller import SafetyController, SafetyAction
from keyboard_controller import KeyboardController
from dashboard import Dashboard
from optical_flow_worker import OpticalFlowWorker


def setup_logging():

    config.LOGS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    filename = config.LOGS_DIR / (
        "uav_" + datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        ) + ".log"
    )

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | "
            "%(levelname)s | "
            "%(name)s | %(message)s"
        ),
        handlers=[
            logging.FileHandler(
                filename,
                encoding="utf-8"
            ),
            logging.StreamHandler()
        ]
    )

    return logging.getLogger("Main")


def possibly_airborne(controller):

    return (
        controller.flying
        or controller.flight_uncertain
        or controller.drone.is_flying
    )


def request_landing(controller, logger):

    logger.warning("Landing requested")

    controller.hover()

    if controller.land():

        logger.info("Landing acknowledged")
        return True

    logger.critical(
        "LANDING NOT CONFIRMED. "
        "Maintain visual contact with drone."
    )

    return False


def display_camera(
    camera,
    telemetry,
    safety,
    controller
):

    frame = camera.get_frame()

    if frame is None:
        return

    data = telemetry.get_data()

    battery = data.get("battery", {})
    altitude = data.get("altitude", {})
    attitude = data.get("attitude", {})
    velocity = data.get("velocity", {})
    performance = data.get("performance", {})

    cpu = performance.get("cpu_percent", 0.0)
    ram = performance.get("ram_percent", 0.0)

    state_age = controller.get_state_age()
    camera_age = camera.get_frame_age()

    height = altitude.get("height_cm")

    ext_baro = altitude.get("external_barometer")
    if ext_baro is not None:
        ext_baro_text = (
            f"Ext Baro: {ext_baro['pressure_hpa']:.2f} hPa | "
            f"{ext_baro['relative_alt_m']:.2f} m"
        )
    elif config.USE_EXTERNAL_BAROMETER:
        ext_baro_text = "Ext Baro: WAITING..."
    else:
        ext_baro_text = "External Barometer: DISABLED"

    flight_status = controller.get_flight_status()

    if controller.flight_uncertain:

        mode = "FLIGHT UNCERTAIN"

    elif controller.flying:

        mode = "MANUAL FLIGHT"

    else:

        mode = "GROUND TEST"

    height_status = "NORMAL"

    if isinstance(height, (int, float)):

        if height >= config.MAX_FLIGHT_HEIGHT_CM - 15:

            height_status = "UP LIMIT"

        elif height <= config.MIN_FLIGHT_HEIGHT_CM + 15:

            height_status = "DOWN LIMIT"

    lines = [

        f"Mode: {mode}",

        f"Flight Status: {flight_status}",

        f"Safety: {safety.level.value}",

        f"Battery: {battery.get('percent', 'N/A')}%",

        f"Height: {height} cm",

        f"ToF: {altitude.get('tof_cm', 'N/A')} cm",

        (
            "Barometer: "
            f"{altitude.get('internal_barometer_raw')}"
        ),

        (
            f"Height Limit: "
            f"{config.MIN_FLIGHT_HEIGHT_CM} - "
            f"{config.MAX_FLIGHT_HEIGHT_CM} cm"
        ),

        f"Height Control: {height_status}",

        f"Pitch: {attitude.get('pitch')}",

        f"Roll: {attitude.get('roll')}",

        f"Yaw: {attitude.get('yaw')}",

        (
            f"Velocity: {velocity.get('x')}, "
            f"{velocity.get('y')}, "
            f"{velocity.get('z')}"
        ),

        f"FPS: {camera.get_fps():.1f}",

        f"State Age: {state_age:.3f} s",

        f"Camera Age: {camera_age:.3f} s",

        f"CPU: {cpu:.1f}%",

        f"RAM: {ram:.1f}%",

        (
            "Takeoff Enabled: "
            f"{config.ALLOW_MANUAL_TAKEOFF}"
        ),

        ext_baro_text,

        "Mission Pad: DISABLED",

        "SERVER: OFFLINE"
    ]

    for warning in safety.warnings:

        lines.append(f"WARNING: {warning}")

    if controller.flight_uncertain:

        lines.append(
            "WARNING: FLIGHT STATUS UNCERTAIN"
        )

    lines.append(
        "PRESS M: AUTO 3-LAYER SCAN | L: LAND"
    )

    for i, text in enumerate(lines):

        position = (15, 25 + i * 23)

        color = (0, 255, 0)

        if text.startswith("WARNING"):

            color = (0, 165, 255)

        if "UNCERTAIN" in text:

            color = (0, 0, 255)

        cv2.putText(
            frame,
            text,
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 0, 0),
            4
        )

        cv2.putText(
            frame,
            text,
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            1
        )

    cv2.imshow("UAV Live Camera", frame)


def main():

    trace = FlightTrace()
    logger = setup_logging()

    controller = None
    camera = None
    baro = None
    telemetry = None
    keyboard = None
    localization = None
    optical_flow_worker = None
    auto_mission = None

    landing_failed = False
    dashboard = Dashboard()

    try:

        logger.info("=" * 50)
        logger.info(config.PROJECT_NAME)
        logger.info("Version: %s", config.PROJECT_VERSION)
        logger.info("=" * 50)

        if config.USE_EXTERNAL_BAROMETER:
            baro = BaroReceiver(port=config.BARO_UDP_PORT)
            baro.start()
            logger.info(
                "External Barometer (ESP32) listener started on UDP %d",
                config.BARO_UDP_PORT
            )

        controller = DroneController()

        if not controller.connect():

            raise RuntimeError(
                "Drone connection failed"
            )

        camera = CameraStream(controller)

        if not camera.start():

            raise RuntimeError(
                "Camera startup failed"
            )

        optical_flow_worker = OpticalFlowWorker(camera, update_hz=15.0)
        if not optical_flow_worker.start():
            raise RuntimeError("Optical flow worker startup failed")

        telemetry = Telemetry(
            controller,
            camera,
            baro_receiver=baro
        )

        if not telemetry.start():

            raise RuntimeError(
                "Telemetry startup failed"
            )

        localization = Localization(controller)
        localization.start()

        safety_controller = SafetyController(
            controller,
            camera
        )

        keyboard = KeyboardController()

        if not keyboard.start():

            raise RuntimeError(
                "Keyboard startup failed"
            )

        auto_mission = AutoCaptureMission(
            controller,
            camera,
            baro_receiver=baro,
            save_dir="captured_images"
        )

        mode = "MANUAL"

        interval = 1.0 / config.CONTROL_HZ

        logger.info("ALL MODULES STARTED")

        logger.info(
            "Manual takeoff enabled: %s",
            config.ALLOW_MANUAL_TAKEOFF
        )

        logger.info(
            "Height limits: %s - %s cm",
            config.MIN_FLIGHT_HEIGHT_CM,
            config.MAX_FLIGHT_HEIGHT_CM
        )

        logger.info(
            "Localization frequency: %s Hz",
            config.LOCALIZATION_HZ
        )

        logger.info("Press 'M' on the UAV Live Camera window to start 3-layer auto stop-and-go scan.")

        last_localization_print = 0.0

        while True:

            loop_start = time.monotonic()

            command = keyboard.read()

            safety = safety_controller.evaluate(mode)

            exit_requested = command.exit_requested

            if exit_requested:

                logger.info("Exit requested")

                if auto_mission.is_running:
                    auto_mission.request_abort()

                if possibly_airborne(controller):

                    if request_landing(
                        controller,
                        logger
                    ):

                        landing_failed = False
                        break

                    landing_failed = True

                else:

                    break

            elif auto_mission.is_running:

                # 只有真正緊急的 LAND（如 12% 強制降落）才由 main.py 強制中斷；
                # RETURN_HOME（30% 低電量）交由 auto_mission.py 自行沿邊界返航後降落
                if safety.action == SafetyAction.LAND:
                    logger.warning("Critical safety LAND triggered during auto mission: aborting")
                    auto_mission.request_abort()

                if command.land:
                    logger.warning("Manual abort (land) during auto mission")
                    auto_mission.request_abort()

                display_mode = "AUTO SCAN"

            elif auto_mission.finished_need_land:

                auto_mission.finished_need_land = False
                if possibly_airborne(controller):
                    landing_failed = not request_landing(controller, logger)

                display_mode = "GROUND TEST"

            elif command.land:

                if possibly_airborne(controller):

                    landing_failed = not request_landing(
                        controller,
                        logger
                    )

                display_mode = "GROUND TEST"

            elif (
                controller.flight_uncertain
                or landing_failed
            ):

                controller.hover()
                display_mode = "FLIGHT UNCERTAIN"

            elif (
                controller.drone.is_flying
                and not controller.flying
            ):

                controller.flight_uncertain = True
                controller.hover()

                logger.critical(
                    "Flight status mismatch"
                )
                display_mode = "FLIGHT UNCERTAIN"

            elif controller.flying:

                if safety.action in (
                    SafetyAction.LAND,
                    SafetyAction.RETURN_HOME
                ):

                    logger.warning(
                        "Safety landing requested"
                    )

                    landing_failed = not request_landing(
                        controller,
                        logger
                    )

                elif (
                    safety.action == SafetyAction.HOVER
                    or not safety.allow_manual
                    or command.hover
                    or not command.focused
                ):

                    controller.hover()

                else:

                    controller.send_rc(
                        command.lr,
                        command.fb,
                        command.ud,
                        command.yaw
                    )
                display_mode = "MANUAL"

            elif command.takeoff:

                if not config.ALLOW_MANUAL_TAKEOFF:

                    logger.warning(
                        "Takeoff disabled: "
                        "GROUND TEST MODE"
                    )

                elif not safety.allow_takeoff:

                    logger.warning(
                        "Takeoff rejected "
                        "by safety system"
                    )

                elif command.focused:

                    logger.info(
                        "Manual takeoff requested"
                    )

                    success = controller.takeoff()

                    if not success:

                        logger.error(
                            "Takeoff unsuccessful"
                        )

                        landing_failed = (
                            controller.flight_uncertain
                        )
                display_mode = "MANUAL" if controller.flying else "GROUND TEST"

            else:

                display_mode = "GROUND TEST"

            if command.return_home:

                logger.info(
                    "Return home not implemented"
                )

            if command.resume:

                logger.info(
                    "Autonomous resume not implemented"
                )

            keyboard.draw(
                command,
                display_mode
            )

            trace.record(controller, command)

            now = time.monotonic()

            if now - last_localization_print >= 2.0:

                loc_data = localization.get_data()

                logger.info(
                    "LOCALIZATION | Status=%s | "
                    "Samples=%s | Yaw=%s | "
                    "Height=%s | ToF=%s | "
                    "Healthy=%s | PositionValid=%s",
                    loc_data["status"],
                    loc_data["sample_count"],
                    loc_data["yaw"],
                    loc_data["height_cm"],
                    loc_data["tof_cm"],
                    loc_data["sensor_healthy"],
                    loc_data["position_valid"]
                )

                flow_data = optical_flow_worker.get_data()
                logger.info(
                    "OPTICAL FLOW | Worker=%s | Status=%s | Valid=%s | "
                    "Hz=%.2f | Points=%s | Quality=%.2f | "
                    "MeanMs=%s | P95Ms=%s | ValidRatio=%.1f%% | Errors=%s | Overruns=%s",
                    flow_data["worker_status"], flow_data["status"],
                    flow_data["valid"], flow_data["actual_hz"],
                    flow_data["valid_points"], flow_data["quality"],
                    flow_data["mean_processing_ms"], flow_data["p95_processing_ms"],
                    flow_data["valid_ratio"] * 100,
                    flow_data["worker_error_count"], flow_data["overrun_count"]
                )
                last_localization_print = now

            dashboard.draw(
                camera,
                telemetry,
                safety,
                controller,
                localization,
                optical_flow_worker
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord('m') or key == ord('M'):

                if not auto_mission.is_running:
                    logger.info(
                        "Manual trigger: starting AutoCaptureMission in background thread"
                    )
                    auto_mission.start_async()

            elif key == ord('l') or key == ord('L'):

                if auto_mission.is_running:
                    logger.warning("Manual abort (L key) during auto mission")
                    auto_mission.request_abort()
                elif possibly_airborne(controller):
                    landing_failed = not request_landing(controller, logger)

            elif key == 27:

                if auto_mission.is_running:
                    auto_mission.request_abort()

                if possibly_airborne(controller):

                    if request_landing(
                        controller,
                        logger
                    ):

                        landing_failed = False
                        break

                    landing_failed = True

                else:

                    break

            elapsed = (
                time.monotonic() - loop_start
            )

            time.sleep(
                max(0.0, interval - elapsed)
            )

    except KeyboardInterrupt:

        logger.warning("Keyboard interrupt")

    except Exception:

        logger.exception("Main system error")

    finally:

        logger.info("Shutting down UAV system")

        if auto_mission is not None and auto_mission.is_running:
            auto_mission.request_abort()

        if controller is not None:

            while possibly_airborne(controller):

                try:

                    if request_landing(
                        controller,
                        logger
                    ):

                        break

                except Exception:

                    logger.exception(
                        "Landing attempt failed"
                    )

                logger.critical(
                    "LANDING NOT CONFIRMED"
                )

                print(
                    "Keep visual contact with the drone."
                )

                response = input(
                    "Press Enter to retry landing, "
                    "or type GROUND only after "
                    "visually confirming the drone "
                    "has landed and motors have stopped: "
                )

                if response.strip().upper() == "GROUND":

                    controller.flying = False
                    controller.flight_uncertain = False
                    controller.drone.is_flying = False

                    logger.warning(
                        "Ground state manually confirmed"
                    )

                    break

        if keyboard is not None:

            keyboard.stop()

        if optical_flow_worker is not None:
            try:
                if not optical_flow_worker.stop():
                    logger.warning("Optical flow shutdown not confirmed")
            except Exception:
                logger.exception("Optical flow shutdown failed")

        if localization is not None:

            if not localization.stop():

                logger.warning(
                    "Localization shutdown not confirmed"
                )

        if telemetry is not None:

            telemetry.stop()

        if baro is not None:

            baro.stop()

        if camera is not None:

            camera.stop()

        if controller is not None:

            if not controller.disconnect():

                logger.critical(
                    "Safe disconnect not confirmed"
                )

        cv2.destroyAllWindows()

        trace.save()

        logger.info("UAV SYSTEM SHUTDOWN")


if __name__ == "__main__":

    main()