import csv
import time
import math
from datetime import datetime

import config


class FlightTrace:

    def __init__(self):

        self.start_time = time.monotonic()
        self.last_timestamp = None
        self.rows = []
        self.error_reported = False

        self.sensor_fields = [
            "h", "tof", "baro",
            "vgx", "vgy", "vgz",
            "agx", "agy", "agz",
            "pitch", "roll", "yaw",
            "bat", "templ", "temph",
            "time"
        ]

        self.fields = [
            "elapsed_sec",
            "state_timestamp",
            "state_age",
            "flight_status",
            "requested_lr",
            "requested_fb",
            "requested_ud",
            "requested_yaw"
        ] + self.sensor_fields

    def record(self, controller, command):

        try:

            state = controller.get_state()

            timestamp = state.get(
                "_received_monotonic"
            )

            if (
                not isinstance(timestamp, (int, float))
                or not math.isfinite(timestamp)
            ):
                return

            if timestamp == self.last_timestamp:
                return

            age = time.monotonic() - timestamp

            if not 0 <= age <= config.STATE_TIMEOUT_SEC:
                return

            row = {
                "elapsed_sec": round(
                    time.monotonic() - self.start_time, 6
                ),
                "state_timestamp": timestamp,
                "state_age": round(age, 6),
                "flight_status": controller.get_flight_status(),
                "requested_lr": command.lr,
                "requested_fb": command.fb,
                "requested_ud": command.ud,
                "requested_yaw": command.yaw
            }

            for field in self.sensor_fields:

                row[field] = state.get(field)

            self.rows.append(row)

            self.last_timestamp = timestamp

        except Exception as e:

            if not self.error_reported:

                print(f"Flight trace warning: {e}")

                self.error_reported = True

    def save(self):

        if not self.rows:

            print("No flight trace data collected.")
            return

        try:

            config.LOGS_DIR.mkdir(
                parents=True,
                exist_ok=True
            )

            timestamp = datetime.now().strftime(
                "%Y%m%d_%H%M%S_%f"
            )

            file_path = (
                config.LOGS_DIR
                / f"flight_trace_{timestamp}.csv"
            )

            with open(
                file_path,
                "w",
                newline="",
                encoding="utf-8-sig"
            ) as file:

                writer = csv.DictWriter(
                    file,
                    fieldnames=self.fields
                )

                writer.writeheader()
                writer.writerows(self.rows)

            print("=" * 60)
            print("FLIGHT TRACE SAVED")
            print(f"Samples: {len(self.rows)}")
            print(f"File: {file_path}")
            print("=" * 60)

        except Exception as e:

            print(f"Flight trace save error: {e}")
            