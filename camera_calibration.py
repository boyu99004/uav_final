import cv2
import numpy as np
import json

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

IMAGE_DIR = BASE_DIR / "calibration_images"
OUTPUT_DIR = BASE_DIR / "calibration"

PATTERN_SIZE = (9, 6)
SQUARE_SIZE_MM = 20.0

MIN_IMAGES = 20


def detect_corners(gray):

    flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH
        | cv2.CALIB_CB_NORMALIZE_IMAGE
    )

    found, corners = cv2.findChessboardCorners(
        gray,
        PATTERN_SIZE,
        flags
    )

    if not found:
        return False, None

    criteria = (
        cv2.TERM_CRITERIA_EPS
        | cv2.TERM_CRITERIA_MAX_ITER,
        50,
        0.001
    )

    corners = cv2.cornerSubPix(
        gray,
        corners,
        (11, 11),
        (-1, -1),
        criteria
    )

    return True, corners


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    IMAGE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    files = sorted([
        path
        for path in IMAGE_DIR.iterdir()
        if path.suffix.lower() in (
            ".png",
            ".jpg",
            ".jpeg"
        )
    ])

    if not files:

        print("No calibration images found.")
        print(f"Image directory: {IMAGE_DIR}")

        return

    object_template = np.zeros(
        (
            PATTERN_SIZE[0]
            * PATTERN_SIZE[1],
            3
        ),
        dtype=np.float32
    )

    object_template[:, :2] = (
        np.mgrid[
            0:PATTERN_SIZE[0],
            0:PATTERN_SIZE[1]
        ]
        .T
        .reshape(-1, 2)
        * SQUARE_SIZE_MM
    )

    object_points = []
    image_points = []
    accepted_files = []

    image_size = None
    first_image = None

    print("=" * 60)
    print("TELLO CAMERA CALIBRATION")
    print("=" * 60)

    print(f"Input images: {len(files)}")
    print(f"Pattern size: {PATTERN_SIZE}")
    print(f"Square size: {SQUARE_SIZE_MM} mm")

    for file in files:

        image = cv2.imread(str(file))

        if image is None:

            print(f"[SKIP] {file.name}")

            continue

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        height, width = gray.shape[:2]

        current_size = (width, height)

        if (
            image_size is not None
            and current_size != image_size
        ):

            print(
                f"[SKIP] Resolution mismatch: "
                f"{file.name}"
            )

            continue

        found, corners = detect_corners(gray)

        if not found:

            print(
                f"[FAIL] Corners not detected: "
                f"{file.name}"
            )

            continue

        if image_size is None:

            image_size = current_size

            first_image = image.copy()

        object_points.append(
            object_template.copy()
        )

        image_points.append(
            corners.copy()
        )

        accepted_files.append(file.name)

        visual = image.copy()

        cv2.drawChessboardCorners(
            visual,
            PATTERN_SIZE,
            corners,
            found
        )

        cv2.imwrite(
            str(
                OUTPUT_DIR
                / f"corners_{file.stem}.png"
            ),
            visual
        )

        print(
            f"[PASS] {file.name} | "
            f"Corners: {len(corners)}"
        )

    if len(object_points) < MIN_IMAGES:

        print("\nNot enough valid images.")

        print(
            f"Valid images: "
            f"{len(object_points)}"
        )

        print(
            f"Required images: {MIN_IMAGES}"
        )

        return

    rms, camera_matrix, distortion, rvecs, tvecs = (
        cv2.calibrateCamera(
            object_points,
            image_points,
            image_size,
            None,
            None
        )
    )

    if (
        not np.isfinite(camera_matrix).all()
        or not np.isfinite(distortion).all()
        or not np.isfinite(rms)
        or camera_matrix[0, 0] <= 0
        or camera_matrix[1, 1] <= 0
    ):

        print("Calibration returned invalid parameters.")

        return

    errors = []

    for i in range(len(object_points)):

        projected, _ = cv2.projectPoints(
            object_points[i],
            rvecs[i],
            tvecs[i],
            camera_matrix,
            distortion
        )

        difference = (
            image_points[i].reshape(-1, 2)
            - projected.reshape(-1, 2)
        )

        error = np.sqrt(
            np.mean(
                np.sum(
                    difference ** 2,
                    axis=1
                )
            )
        )

        errors.append(float(error))

    width, height = image_size

    scale_x = 480.0 / width
    scale_y = 360.0 / height

    scale_matrix = np.array([
        [scale_x, 0, (scale_x - 1) / 2],
        [0, scale_y, (scale_y - 1) / 2],
        [0, 0, 1]
    ])

    flow_matrix = (
        scale_matrix @ camera_matrix
    )

    mean_error = float(np.mean(errors))
    max_error = float(np.max(errors))

    quality = (
        "GOOD"
        if rms < 0.5
        else "REVIEW"
        if rms < 1.0
        else "RECALIBRATION_RECOMMENDED"
    )

    result = {

        "camera": "Tello",

        "image_width": width,

        "image_height": height,

        "pattern_size": list(PATTERN_SIZE),

        "square_size_mm": SQUARE_SIZE_MM,

        "valid_images": len(object_points),

        "camera_matrix":
            camera_matrix.tolist(),

        "distortion_coefficients":
            distortion.reshape(-1).tolist(),

        "fx": float(camera_matrix[0, 0]),

        "fy": float(camera_matrix[1, 1]),

        "cx": float(camera_matrix[0, 2]),

        "cy": float(camera_matrix[1, 2]),

        "optical_flow_width": 480,

        "optical_flow_height": 360,

        "optical_flow_camera_matrix":
            flow_matrix.tolist(),

        "flow_fx":
            float(flow_matrix[0, 0]),

        "flow_fy":
            float(flow_matrix[1, 1]),

        "flow_cx":
            float(flow_matrix[0, 2]),

        "flow_cy":
            float(flow_matrix[1, 2]),

        "rms_reprojection_error":
            float(rms),

        "mean_reprojection_error":
            mean_error,

        "max_reprojection_error":
            max_error,

        "quality": quality,

        "calibration_verified": False,

        "ready_for_control": False,

        "image_errors": [

            {
                "filename": filename,
                "rms_error": error
            }

            for filename, error in zip(
                accepted_files,
                errors
            )
        ]
    }

    output_json = (
        OUTPUT_DIR
        / "camera_calibration.json"
    )

    with open(
        output_json,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result,
            file,
            indent=4,
            ensure_ascii=False
        )

    np.savez(
        OUTPUT_DIR / "camera_calibration.npz",
        camera_matrix=camera_matrix,
        distortion=distortion,
        flow_camera_matrix=flow_matrix,
        image_size=np.array(image_size)
    )

    corrected = cv2.undistort(
        first_image,
        camera_matrix,
        distortion
    )

    comparison = np.hstack([
        first_image,
        corrected
    ])

    cv2.imwrite(
        str(
            OUTPUT_DIR
            / "undistortion_comparison.png"
        ),
        comparison
    )

    print("\n" + "=" * 60)
    print("CAMERA CALIBRATION RESULT")
    print("=" * 60)

    print(f"Valid images: {len(object_points)}")
    print(f"Resolution: {width} x {height}")

    print("\nOriginal Camera Matrix:")
    print(camera_matrix)

    print("\nOptical Flow Camera Matrix:")
    print(flow_matrix)

    print("\nDistortion Coefficients:")
    print(distortion)

    print(f"\nRMS error: {rms:.6f} px")
    print(f"Mean error: {mean_error:.6f} px")
    print(f"Maximum error: {max_error:.6f} px")

    print(f"Quality: {quality}")

    print("\nCalibration verified: False")
    print("Autonomous control: False")

    print("\nOutput files:")
    print(output_json)

    print(
        OUTPUT_DIR
        / "camera_calibration.npz"
    )

    print(
        OUTPUT_DIR
        / "undistortion_comparison.png"
    )

    print("=" * 60)


if __name__ == "__main__":

    main()