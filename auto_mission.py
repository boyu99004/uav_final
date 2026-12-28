import json
import os
import threading
import time
import cv2
import numpy as np
import config

try:
    from depth_estimator import MetricDepthEstimator
except Exception as e:
    MetricDepthEstimator = None
    print(f"[警告] 無法匯入 depth_estimator，將改用啟發式視覺避障：{e}")

STATE_FILE = "mission_state.json"


class AutoCaptureMission:
    """
    整合進 V12.0 的三層階梯「9x11m 長方形走停拍」自動任務：
    - 接入 Depth-Anything-V2-Metric-Indoor-Small (CUDA FP16) 進行單目距離避障（失敗時自動退回啟發式視覺）
    - 支援背景執行緒、輕量反向微煞車防彈、巡航定高補償 (每 2 步以氣壓計 h 校正)
    - 低電量時「整段連續直飛」快速沿邊界折返起點 (RTH)
    - 換電後自動「整段連續直飛」歸位至斷點續拍
    """

    def __init__(self, controller, camera, baro_receiver=None, save_dir="captured_images"):
        self.controller = controller
        self.camera = camera
        self.baro = baro_receiver
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)

        # 三層高度設定
        self.room_height_cm = config.MAX_FLIGHT_HEIGHT_CM
        self.layers = [
            ("Low", 160),   # 最低層 160 cm
            ("Mid", 180),   # 中層 180 cm
            ("High", 205),  # 最高層 205 cm
        ]

        # 單步前進距離（讀取 config.SCAN_STEP_CM，預設 40 cm）
        self.step_move_cm = max(20, min(500, int(getattr(config, "SCAN_STEP_CM", 40))))
        self.rc_forward_speed = 20    # 拍照任務 RC 前進速度 (約 20 cm/s)
        self.rc_return_speed = 35     # 返航與歸位用的連續直飛速度 (約 35 cm/s)

        # 寬 9m x 長 11m 長方形四條邊步數（先走寬 9m，再走長 11m）
        self.side_lengths_m = [9, 10, 9, 10]
        self.side_steps_limits = [
            max(1, int((length_m * 100) // self.step_move_cm))
            for length_m in self.side_lengths_m
        ]  # 40 cm 步長時：9m -> 22 步 (8.8m), 11m -> 27 步 (10.8m)
        self.turns_per_layer = len(self.side_steps_limits)

        self.step_yaw_deg = int(getattr(config, "SCAN_YAW_STEP_DEG", 15))
        self.hover_sec = max(1.0, float(getattr(config, "CAPTURE_HOVER_SEC", 0.6)))
        self.auto_speed = 15          # 低速省電模式 (cm/s)

        # === Depth-Anything-V2 深度避障設定 ===
        self.min_wall_dist_m = 1.2    # 前方中央估計距離小於 1.2 公尺即視為遇障轉向
        self.depth_estimator = None
        if MetricDepthEstimator is not None:
            try:
                self.depth_estimator = MetricDepthEstimator()
                # 預熱一次，避免起飛後第一步卡頓
                dummy = np.full((720, 960, 3), 128, dtype=np.uint8)
                self.depth_estimator.estimate_center_distance_m(dummy)
            except Exception as e:
                print(f"[警告] Depth 模型初始化失敗，將退回啟發式視覺避障：{e}")
                self.depth_estimator = None

        # 備用啟發式視覺防撞門檻（僅在深度模型不可用時使用）
        self.wall_edge_threshold = 0.007
        self.wall_blur_threshold = 14.0
        self.blinds_horiz_threshold = 0.20

        # 任務與斷點狀態
        self.img_count = 0
        self.start_layer_idx = 0
        self.start_turn_count = 0
        self.start_steps_since_turn = 0
        self.start_step_idx = 0
        self.start_side_steps_recorded = []

        # 執行緒控制
        self._thread = None
        self._abort_event = threading.Event()
        self.is_running = False
        self.finished_need_land = False

        self._load_state()

    def _load_state(self):
        if os.path.exists(STATE_FILE):
            try:
                with open(STATE_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.img_count = int(data.get("img_count", 0))
                self.start_layer_idx = int(data.get("layer_idx", 0))
                self.start_turn_count = int(data.get("turn_count", 0))
                self.start_steps_since_turn = int(data.get("steps_since_turn", 0))
                self.start_step_idx = int(data.get("step_idx", 0))
                self.start_side_steps_recorded = [
                    int(x) for x in data.get("side_steps_recorded", [])
                ]
                print(
                    f"[斷點續拍] 偵測到上次進度：第 {self.start_layer_idx + 1} 層 / "
                    f"第 {self.start_turn_count + 1} 邊 / 第 {self.start_steps_since_turn} 步 "
                    f"（總步數 {self.start_step_idx}，已拍 {self.img_count} 張）"
                )
            except Exception as e:
                print(f"[警告] 讀取 {STATE_FILE} 失敗，改從頭開始：{e}")

    def _save_state(
        self,
        layer_idx,
        step_idx,
        turn_count=0,
        steps_since_turn=0,
        side_steps_recorded=None,
    ):
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "img_count": self.img_count,
                    "layer_idx": layer_idx,
                    "turn_count": turn_count,
                    "steps_since_turn": steps_since_turn,
                    "step_idx": step_idx,
                    "side_steps_recorded": list(side_steps_recorded or []),
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

    def _clear_state(self):
        if os.path.exists(STATE_FILE):
            try:
                os.remove(STATE_FILE)
            except OSError:
                pass
        self.start_layer_idx = 0
        self.start_turn_count = 0
        self.start_steps_since_turn = 0
        self.start_step_idx = 0
        self.start_side_steps_recorded = []
        self.img_count = 0

    def _sleep_interruptible(self, seconds):
        self._abort_event.wait(timeout=max(0.0, seconds))

    def _brake_and_hover(self, brake_speed=None, brake_sec=0.08, hover_pulses=4):
        """
        輕量反向微煞車抵銷前進慣性（避免煞太重往後彈），再連發 hover 確保定住。
        """
        if brake_speed is None:
            brake_speed = -max(5, int(self.rc_forward_speed * 0.25))  # 20 -> -5
        end_brake = time.monotonic() + brake_sec
        while time.monotonic() < end_brake:
            self.controller.send_rc(0, brake_speed, 0, 0)
            self._sleep_interruptible(0.04)

        for _ in range(hover_pulses):
            self.controller.hover()
            self._sleep_interruptible(0.06)

    def _move_forward_rc(self, distance_cm, speed=None, abort_check=None, check_wall=False):
        if distance_cm <= 0:
            return True

        spd = int(speed if speed is not None else self.rc_forward_speed)
        duration = max(0.4, float(distance_cm) / float(spd))
        end_time = time.monotonic() + duration
        last_wall_check = 0.0

        while time.monotonic() < end_time:
            if abort_check and abort_check():
                self._brake_and_hover(
                    brake_speed=-max(5, int(spd * 0.25)),
                    brake_sec=0.08,
                    hover_pulses=3,
                )
                return False

            # 連續直飛時每 0.25s 檢查一次前方深度避障（63ms 推論完全來得及）
            now = time.monotonic()
            if check_wall and (now - last_wall_check >= 0.25):
                last_wall_check = now
                is_wall, info_str = self._is_wall_ahead()
                if is_wall:
                    print(f"[連續飛行避障] {info_str}，提前煞車停止該邊直飛！")
                    self._brake_and_hover(
                        brake_speed=-max(6, int(spd * 0.30)),
                        brake_sec=0.10,
                        hover_pulses=4,
                    )
                    return True

            self.controller.send_rc(0, spd, 0, 0)
            self._sleep_interruptible(0.08)

        self._brake_and_hover(
            brake_speed=-max(5, int(spd * 0.25)),
            brake_sec=0.08,
            hover_pulses=4,
        )
        return True

    def _rotate_with_retry(self, angle_deg, clockwise=True, abort_check=None, retries=2):
        drone = self.controller.drone
        for attempt in range(retries + 1):
            if abort_check and abort_check():
                return False
            try:
                if clockwise:
                    drone.rotate_clockwise(angle_deg)
                else:
                    drone.rotate_counter_clockwise(angle_deg)
                return True
            except Exception as e:
                if "No valid imu" in str(e) and attempt < retries:
                    print(
                        f"[容錯] 旋轉遇到 No valid imu，懸停穩定 1.5s 後重試 ({attempt + 1}/{retries})..."
                    )
                    self.controller.hover()
                    self._sleep_interruptible(1.5)
                    continue
                raise

    def _return_to_home(self, turn_count, steps_since_turn, side_steps_recorded, abort_check=None):
        if turn_count == 0 and steps_since_turn == 0:
            print("[返航] 目前已在起點附近，直接準備降落。")
            return

        print(
            f"\n=== [快速自主返航 RTH] 沿邊界連續直飛折返起點 "
            f"(目前在第 {turn_count + 1} 邊，已走 {steps_since_turn} 步，速度 {self.rc_return_speed} cm/s) ==="
        )
        try:
            if not self._rotate_with_retry(180, clockwise=True, abort_check=abort_check):
                return
            self._sleep_interruptible(0.5)

            if steps_since_turn > 0:
                dist_cm = steps_since_turn * self.step_move_cm
                print(f"[返航] 當前邊 (第 {turn_count + 1} 邊) 連續直飛退回約 {dist_cm} cm")
                if not self._move_forward_rc(
                    dist_cm,
                    speed=self.rc_return_speed,
                    abort_check=abort_check,
                    check_wall=True,
                ):
                    return
                self._sleep_interruptible(0.3)

            for side_idx in range(turn_count - 1, -1, -1):
                if abort_check and abort_check():
                    return
                print(f"[返航] 左轉 90°，準備連續退回第 {side_idx + 1} 邊")
                if not self._rotate_with_retry(90, clockwise=False, abort_check=abort_check):
                    return
                self._sleep_interruptible(0.5)

                steps_back = (
                    side_steps_recorded[side_idx]
                    if side_idx < len(side_steps_recorded)
                    else self.side_steps_limits[side_idx]
                )
                if steps_back > 0:
                    dist_cm = steps_back * self.step_move_cm
                    print(f"[返航] 第 {side_idx + 1} 邊 連續直飛退回約 {dist_cm} cm")
                    if not self._move_forward_rc(
                        dist_cm,
                        speed=self.rc_return_speed,
                        abort_check=abort_check,
                        check_wall=True,
                    ):
                        return
                    self._sleep_interruptible(0.3)

            print("[返航] 已回到起點附近，原地轉 180° 恢復朝向並準備降落。")
            self._rotate_with_retry(180, clockwise=True, abort_check=abort_check)
        except Exception as e:
            print(f"[警告] 返航過程中斷：{e}，將改為原地降落。")

    def _resume_to_breakpoint(self, target_turn, target_steps, side_steps_recorded, abort_check=None):
        if target_turn == 0 and target_steps == 0:
            return True

        print(
            f"\n=== [自動歸位] 正在連續直飛回上次斷點：第 {target_turn + 1} 邊 / 第 {target_steps} 步 ==="
        )
        for side_idx in range(target_turn):
            if (abort_check and abort_check()) or self._check_battery_low():
                return False
            steps_to_go = (
                side_steps_recorded[side_idx]
                if side_idx < len(side_steps_recorded)
                else self.side_steps_limits[side_idx]
            )
            if steps_to_go > 0:
                dist_cm = steps_to_go * self.step_move_cm
                print(f"[歸位] 連續通過第 {side_idx + 1} 邊（約 {dist_cm} cm）")
                if not self._move_forward_rc(
                    dist_cm,
                    speed=self.rc_return_speed,
                    abort_check=abort_check,
                    check_wall=True,
                ):
                    return False
                self._sleep_interruptible(0.3)

            print(f"[歸位] 第 {side_idx + 1} 邊完成，右轉 90°")
            try:
                if not self._rotate_with_retry(90, clockwise=True, abort_check=abort_check):
                    return False
            except Exception as e:
                print(f"[警告] 歸位轉向中斷：{e}")
                return False
            self._sleep_interruptible(0.5)

        if target_steps > 0:
            dist_cm = target_steps * self.step_move_cm
            print(f"[歸位] 正在連續飛往第 {target_turn + 1} 邊斷點（約 {dist_cm} cm）")
            if not self._move_forward_rc(
                dist_cm,
                speed=self.rc_return_speed,
                abort_check=abort_check,
                check_wall=True,
            ):
                return False

        print("[自動歸位] 已抵達上次斷點附近，無縫接續拍照任務！\n")
        return True

    def _is_wall_ahead(self):
        """
        優先使用 Depth-Anything-V2-Metric-Indoor-Small 估計前方中央距離（單位：公尺）。
        若模型不可用，則自動退回原本的 Canny / Laplacian / Sobel Y 啟發式規則。
        回傳：(is_wall, info_str)
        """
        frame = self.camera.get_frame()
        if frame is None:
            return False, "無影像"

        # 1. 優先使用深度模型
        if self.depth_estimator is not None:
            try:
                dist_m, infer_ms = self.depth_estimator.estimate_center_distance_m(frame)
                if dist_m is not None:
                    is_wall = dist_m < self.min_wall_dist_m
                    tag = "前方障礙物過近" if is_wall else "暢通"
                    return is_wall, f"Depth {tag} (dist={dist_m:.2f}m < {self.min_wall_dist_m:.2f}m, {infer_ms:.1f}ms)"
            except Exception as e:
                print(f"[警告] Depth 推論失敗，本次改用備用視覺：{e}")

        # 2. 備用：啟發式白牆 / 百葉窗規則
        h, w = frame.shape[:2]
        roi = frame[int(h * 0.30):int(h * 0.70), int(w * 0.30):int(w * 0.70)]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        edges = cv2.Canny(gray, 50, 150)
        edge_ratio = float(np.count_nonzero(edges)) / float(edges.size)
        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        sobel_y = np.abs(cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3))
        horiz_ratio = float(np.count_nonzero(sobel_y > 60)) / float(sobel_y.size)

        is_plain_wall = (edge_ratio < self.wall_edge_threshold) or (blur_score < self.wall_blur_threshold)
        is_blinds = horiz_ratio > self.blinds_horiz_threshold
        reason_tag = "百葉窗/水平條紋" if is_blinds else ("平滑牆壁" if is_plain_wall else "暢通")
        return (is_plain_wall or is_blinds), f"備用視覺 {reason_tag} (edge={edge_ratio:.3f}, blur={blur_score:.1f}, horiz={horiz_ratio:.3f})"

    def _capture_sharp_frame(self, tier_name, step_idx):
        for _ in range(3):
            self.controller.hover()
            self._sleep_interruptible(0.06)
        self._sleep_interruptible(self.hover_sec)
        if self._abort_event.is_set():
            return

        frame = self.camera.get_frame()
        if frame is None:
            print(f"[警告] {tier_name} s{step_idx:02d} 取得畫面失敗，跳過。")
            return

        self.img_count += 1
        filename = os.path.join(
            self.save_dir,
            f"{self.img_count:03d}_{tier_name}_s{step_idx:02d}.jpg"
        )
        cv2.imwrite(filename, frame)

        state = self.controller.get_state()
        h_cm = state.get("h")
        tof_cm = state.get("tof")
        baro_info = ""
        if self.baro is not None:
            p, _, alt = self.baro.get_latest()
            if p is not None:
                baro_info = f" | 外部氣壓={p:.2f} hPa ({alt:.2f} m)"

        print(f"[拍照] {filename} | h={h_cm} cm, ToF={tof_cm} cm{baro_info}")

    def _move_to_height(self, target_cm, abort_check=None, max_iterations=10):
        clamped = max(config.MIN_FLIGHT_HEIGHT_CM, min(config.MAX_FLIGHT_HEIGHT_CM, int(target_cm)))
        drone = self.controller.drone

        for i in range(max_iterations):
            if abort_check and abort_check():
                print("[高度] 收到中止訊號，停止調整高度。")
                return False
            if self._check_battery_low():
                return False

            state = self.controller.get_state()
            # 優先使用氣壓計 h，避免起飛點附近有桌椅干擾 ToF
            current_h = state.get("h") or state.get("tof") or 0
            diff = clamped - current_h

            if abs(diff) < 20:
                print(f"[高度] 已到達目標高度附近：目前={current_h} cm / 目標={clamped} cm")
                return True

            try:
                if diff > 0:
                    allowed_up = max(0, config.MAX_FLIGHT_HEIGHT_CM - current_h)
                    step = min(diff, allowed_up, 30)
                    if step < 20:
                        print(f"[高度] 距離上限過近（目前={current_h} cm），停止上升。")
                        return True
                    print(f"[高度 {i + 1}/{max_iterations}] 慢速上升 {step} cm -> 目前={current_h} cm, 目標={clamped} cm")
                    drone.move_up(step)
                else:
                    step = min(abs(diff), 30)
                    if step < 20:
                        return True
                    print(f"[高度 {i + 1}/{max_iterations}] 慢速下降 {step} cm -> 目前={current_h} cm, 目標={clamped} cm")
                    drone.move_down(step)
                self._sleep_interruptible(1.0)
            except Exception as e:
                if "No valid imu" in str(e):
                    print("[容錯] 調整高度遇到 No valid imu，懸停穩定 1.5s 後繼續...")
                    self.controller.hover()
                    self._sleep_interruptible(1.5)
                    continue
                print(f"[警告] 調整高度時發生例外：{e}")
                raise

        print(f"[高度] 已達最大分段調整次數 ({max_iterations})，繼續執行任務。")
        return True

    def _maintain_height(self, target_cm, abort_check=None, tolerance_cm=20):
        """
        巡航中微調高度：優先使用 h（相對於起飛點的氣壓/IMU高度），避免飛過桌子時被 ToF 誤導。
        只有偏差超過 tolerance_cm (預設 20cm) 時才做一次小幅修正，不影響拍照節奏。
        """
        if abort_check and abort_check():
            return

        state = self.controller.get_state()
        current_h = state.get("h")
        if not isinstance(current_h, (int, float)) or current_h <= 0:
            return

        clamped = max(config.MIN_FLIGHT_HEIGHT_CM, min(config.MAX_FLIGHT_HEIGHT_CM, int(target_cm)))
        diff = clamped - current_h
        if abs(diff) < tolerance_cm:
            return

        step = min(abs(diff), 30)
        if step < 20:  # Tello move_up / move_down 最小距離限制為 20 cm
            return

        drone = self.controller.drone
        try:
            if diff > 0:
                print(f"[定高補償] 目前 h={current_h} cm 低於目標 {clamped} cm，補高 {step} cm")
                drone.move_up(step)
            else:
                print(f"[定高補償] 目前 h={current_h} cm 高於目標 {clamped} cm，下降 {step} cm")
                drone.move_down(step)
            self._sleep_interruptible(0.5)
        except Exception as e:
            print(f"[警告] 定高補償略過：{e}")

    def _check_battery_low(self):
        bat = self.controller.get_state().get("bat")
        if isinstance(bat, (int, float)) and bat <= config.RETURN_BATTERY_PERCENT:
            print(f"[低電量保護] 電量 {bat}% <= {config.RETURN_BATTERY_PERCENT}%，已儲存進度並準備快速返航！")
            return True
        return False

    def start_async(self):
        if self.is_running:
            print("[提示] 自動任務已經在執行中。")
            return False

        self._abort_event.clear()
        self.finished_need_land = False
        self.is_running = True

        self._thread = threading.Thread(
            target=self._run_worker,
            name="AutoMissionThread",
            daemon=True,
        )
        self._thread.start()
        return True

    def request_abort(self):
        if self.is_running:
            self._abort_event.set()

    def _run_worker(self):
        try:
            self.run(abort_check=self._abort_event.is_set)
        finally:
            self.is_running = False
            self.finished_need_land = True

    def run(self, abort_check=None):
        self._load_state()
        mode_tag = f"Depth-Anything-V2 (<{self.min_wall_dist_m}m)" if self.depth_estimator else "備用啟發式視覺"
        print(f"\n=== 開始執行「9x11m 長方形＋{mode_tag}＋連續直飛快返 RTH」任務 ===")
        print(
            f"高度: {[h for _, h in self.layers]} cm | 四邊順序: {self.side_lengths_m} m ({self.side_steps_limits} 步) | "
            f"單步: {self.step_move_cm} cm (拍照速度={self.rc_forward_speed}, 返航速度={self.rc_return_speed})"
        )
        drone = self.controller.drone

        if not self.controller.flying:
            if not self.controller.takeoff():
                print("[錯誤] 起飛失敗，中止自動任務。")
                return
            self._sleep_interruptible(1.5)

        try:
            drone.set_speed(self.auto_speed)
        except Exception as e:
            print(f"[警告] 設定飛行速度失敗（將使用預設速度）：{e}")

        for layer_idx in range(self.start_layer_idx, len(self.layers)):
            tier_name, target_cm = self.layers[layer_idx]
            if abort_check and abort_check():
                print("[中止] 已儲存進度，停止自動任務。")
                return

            print(f"\n--- 切換至 {tier_name} 層 (目標高度: {target_cm} cm, 上限: {config.MAX_FLIGHT_HEIGHT_CM} cm) ---")
            try:
                ok = self._move_to_height(target_cm, abort_check=abort_check)
                if not ok:
                    self._save_state(
                        layer_idx,
                        self.start_step_idx,
                        self.start_turn_count,
                        self.start_steps_since_turn,
                        self.start_side_steps_recorded,
                    )
                    return
            except Exception as e:
                print(f"[警告] 高度切換中斷：{e}，已儲存進度。")
                self._save_state(
                    layer_idx,
                    self.start_step_idx,
                    self.start_turn_count,
                    self.start_steps_since_turn,
                    self.start_side_steps_recorded,
                )
                return

            if tier_name == "High":
                total_steps = max(1, int(360 / self.step_yaw_deg))
                begin_s = self.start_step_idx if layer_idx == self.start_layer_idx else 0
                for s in range(begin_s, total_steps):
                    if (abort_check and abort_check()) or self._check_battery_low():
                        self._save_state(layer_idx, s, 0, 0, [])
                        return

                    self._capture_sharp_frame(tier_name, s)
                    try:
                        if not self._rotate_with_retry(self.step_yaw_deg, clockwise=True, abort_check=abort_check):
                            self._save_state(layer_idx, s, 0, 0, [])
                            return
                    except Exception as e:
                        print(f"[警告] 旋轉中斷：{e}，已儲存目前進度。")
                        self._save_state(layer_idx, s, 0, 0, [])
                        return

                    self._save_state(layer_idx, s + 1, 0, 0, [])
                    self._sleep_interruptible(0.4)
            else:
                is_resuming_this_layer = layer_idx == self.start_layer_idx
                turn_count = self.start_turn_count if is_resuming_this_layer else 0
                steps_since_turn = self.start_steps_since_turn if is_resuming_this_layer else 0
                step_idx = self.start_step_idx if is_resuming_this_layer else 0
                side_steps_recorded = (
                    list(self.start_side_steps_recorded) if is_resuming_this_layer else []
                )

                if is_resuming_this_layer and (turn_count > 0 or steps_since_turn > 0):
                    ok = self._resume_to_breakpoint(
                        turn_count,
                        steps_since_turn,
                        side_steps_recorded,
                        abort_check=abort_check,
                    )
                    if not ok:
                        self._save_state(
                            layer_idx, step_idx, turn_count, steps_since_turn, side_steps_recorded
                        )
                        return

                while turn_count < self.turns_per_layer:
                    if abort_check and abort_check():
                        self._save_state(
                            layer_idx, step_idx, turn_count, steps_since_turn, side_steps_recorded
                        )
                        return

                    if self._check_battery_low():
                        self._save_state(
                            layer_idx, step_idx, turn_count, steps_since_turn, side_steps_recorded
                        )
                        self._return_to_home(
                            turn_count, steps_since_turn, side_steps_recorded, abort_check=abort_check
                        )
                        return

                    current_side_limit = self.side_steps_limits[turn_count]
                    current_side_m = self.side_lengths_m[turn_count]

                    self._capture_sharp_frame(tier_name, step_idx)
                    if abort_check and abort_check():
                        self._save_state(
                            layer_idx, step_idx, turn_count, steps_since_turn, side_steps_recorded
                        )
                        return

                    is_wall, info_str = self._is_wall_ahead()
                    if is_wall or steps_since_turn >= current_side_limit:
                        reason = (
                            info_str
                            if is_wall
                            else f"已走滿第 {turn_count + 1} 邊目標距離 ({current_side_m}m / {current_side_limit} 步)"
                        )
                        side_steps_recorded.append(steps_since_turn)
                        turn_count += 1
                        steps_since_turn = 0
                        print(f"[轉向 {turn_count}/{self.turns_per_layer}] {reason}，右轉 90°！")

                        try:
                            if not self._rotate_with_retry(90, clockwise=True, abort_check=abort_check):
                                self._save_state(
                                    layer_idx, step_idx, turn_count, steps_since_turn, side_steps_recorded
                                )
                                return
                        except Exception as e:
                            print(f"[警告] 轉向中斷：{e}，已儲存目前進度。")
                            self._save_state(
                                layer_idx, step_idx, turn_count, steps_since_turn, side_steps_recorded
                            )
                            return
                        self._save_state(
                            layer_idx, step_idx, turn_count, steps_since_turn, side_steps_recorded
                        )
                        self._sleep_interruptible(0.6)
                        continue

                    print(
                        f"[RC直飛 邊{turn_count + 1}({current_side_m}m) {steps_since_turn + 1}/{current_side_limit}] "
                        f"前進約 {self.step_move_cm} cm | {info_str}"
                    )
                    if not self._move_forward_rc(
                        self.step_move_cm,
                        speed=self.rc_forward_speed,
                        abort_check=abort_check,
                        check_wall=False,
                    ):
                        self._save_state(
                            layer_idx, step_idx, turn_count, steps_since_turn, side_steps_recorded
                        )
                        return
                    self._sleep_interruptible(0.5)

                    steps_since_turn += 1
                    step_idx += 1

                    # 每走 2 步檢查並補償一次高度（以氣壓計 h 為準，避免桌椅干擾 ToF）
                    if step_idx % 2 == 0:
                        self._maintain_height(target_cm, abort_check=abort_check)

                    self._save_state(
                        layer_idx, step_idx, turn_count, steps_since_turn, side_steps_recorded
                    )

            self.start_turn_count = 0
            self.start_steps_since_turn = 0
            self.start_step_idx = 0
            self.start_side_steps_recorded = []
            self._save_state(layer_idx + 1, 0, 0, 0, [])

        print(f"\n=== 全部三層走停拍完成！共拍攝 {self.img_count} 張照片，存於 {self.save_dir}/ ===")
        self._clear_state()