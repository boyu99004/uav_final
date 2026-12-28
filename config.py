from pathlib import Path

# ==============================
# PROJECT
# ==============================

PROJECT_NAME = "UAV Autonomous Indoor Exploration"
PROJECT_VERSION = "12.0"

BASE_DIR = Path(__file__).resolve().parent

MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"
MISSIONS_DIR = BASE_DIR / "missions"
DOCS_DIR = BASE_DIR / "docs"

# ==============================
# DRONE CONNECTION (手機熱點 boyu)
# ==============================

DRONE_IP = "172.31.13.176"

LOCAL_COMMAND_PORT = 9000
COMMAND_PORT = 8889
STATE_PORT = 8890
VIDEO_PORT = 11111

CONNECTION_TIMEOUT = 15.0

# ==============================
# FEATURE SWITCHES
# ==============================

USE_CAMERA = True
USE_INTERNAL_BAROMETER = True
USE_INTERNAL_TOF = True

USE_EXTERNAL_BAROMETER = False
USE_MISSION_PAD = False

USE_DEPTH_ESTIMATION = False
USE_OBJECT_DETECTION = False
USE_SEGMENTATION = False
USE_OPTICAL_FLOW = False
USE_EKF = False
USE_SERVER = False

ALLOW_MANUAL_TAKEOFF = True
ALLOW_AUTONOMOUS_FLIGHT = True

# ==============================
# FLIGHT CONTROL
# ==============================

MANUAL_SPEED = 30
MANUAL_VERTICAL_SPEED = 40
MANUAL_YAW_SPEED = 50

CONTROL_HZ = 20

# ==============================
# SAFETY
# ==============================

RETURN_BATTERY_PERCENT = 35
CRITICAL_BATTERY_PERCENT = 12

MIN_FLIGHT_HEIGHT_CM = 60
MAX_FLIGHT_HEIGHT_CM = 250

STATE_TIMEOUT_SEC = 1.0
CAMERA_TIMEOUT_SEC = 1.0

OBSTACLE_WAIT_SEC = 3.0
TTC_STOP_SEC = 1.5

# ==============================
# LOCALIZATION
# ==============================

HOME_POSITION = (0.0, 0.0, 0.0)

MISSION_PAD_ID = 1

LOCALIZATION_HZ = 10

SERVER_CORRECTION_INTERVAL = 5.0

# ==============================
# EXTERNAL BAROMETER (ESP32 + BMP280)
# ==============================

BARO_UDP_PORT = 8895

EXTERNAL_BAROMETER_SDA = 27
EXTERNAL_BAROMETER_SCL = 26

EXTERNAL_BAROMETER_ADDRESS = 0x76

# ==============================
# CAMERA AND AI
# ==============================

CAMERA_DISPLAY = True
CAMERA_TARGET_FPS = 25

DEPTH_MODEL = "Depth-Anything-V2-Metric-Indoor-Small"
YOLO_MODEL = "yolo12n.pt"

AI_DEVICE = "cpu"

DEPTH_TARGET_HZ = 2
YOLO_TARGET_HZ = 5
SEGMENTATION_TARGET_HZ = 1
OPTICAL_FLOW_TARGET_HZ = 15

# ==============================
# EXPLORATION AND SCANNING
# ==============================

FIRST_EXPLORATION_HEIGHT_CM = 150

SCAN_STEP_CM = 40
SCAN_YAW_STEP_DEG = 15

CAPTURE_HOVER_SEC = 0.6
TARGET_IMAGE_OVERLAP = 0.75

SCAN_LAYERS = 3

RESUME_BACKTRACK_POINTS = 2

# ==============================
# LOGGING
# ==============================

ENABLE_LOGGING = True
LOG_LEVEL = "INFO"

LOG_TELEMETRY = True
LOG_COMMANDS = True
LOG_EVENTS = True
LOG_PERFORMANCE = True