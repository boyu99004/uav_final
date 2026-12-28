import time
import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


class MetricDepthEstimator:
    """
    使用 Depth-Anything-V2-Metric-Indoor-Small 進行單目室內深度估計（單位：公尺）。
    - 自動偵測 CUDA (RTX 3050)，並使用 FP16 降低延遲
    - 提供中央安全區域（ROI）的近距離估計（取 15% 分位數，避免單一雜訊誤判）
    """

    MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"

    def __init__(self, model_id=None, use_fp16=True):
        self.model_id = model_id or self.MODEL_ID
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.use_fp16 = bool(use_fp16 and self.device == "cuda")

        print(f"[Depth] 載入模型 {self.model_id} (device={self.device}, fp16={self.use_fp16})...")
        t0 = time.monotonic()
        self.processor = AutoImageProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(self.model_id)
        self.model.to(self.device)
        if self.use_fp16:
            self.model.half()
        self.model.eval()
        print(f"[Depth] 模型載入完成，耗時 {time.monotonic() - t0:.2f} 秒")

    @torch.no_grad()
    def estimate_center_distance_m(self, frame_bgr, roi_ratio=(0.30, 0.70, 0.30, 0.70)):
        """
        輸入 OpenCV BGR 影像，回傳：
        (center_dist_m, infer_ms)
        """
        if frame_bgr is None:
            return None, 0.0

        t0 = time.monotonic()
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        inputs = self.processor(images=pil_img, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        if self.use_fp16:
            inputs = {
                k: v.half() if v.is_floating_point() else v
                for k, v in inputs.items()
            }

        outputs = self.model(**inputs)
        pred_depth = outputs.predicted_depth  # (1, H_pred, W_pred)

        h, w = frame_bgr.shape[:2]
        depth_map = torch.nn.functional.interpolate(
            pred_depth.unsqueeze(1).float(),
            size=(h, w),
            mode="bicubic",
            align_corners=False,
        ).squeeze().cpu().numpy()

        y1_r, y2_r, x1_r, x2_r = roi_ratio
        roi = depth_map[int(h * y1_r):int(h * y2_r), int(w * x1_r):int(w * x2_r)]

        # 取第 15 百分位數代表「前方中央偏近的障礙物距離」（比平均值更安全、比最小值更抗雜訊）
        center_dist_m = float(np.percentile(roi, 15))
        infer_ms = (time.monotonic() - t0) * 1000.0
        return center_dist_m, infer_ms


if __name__ == "__main__":
    # 快速本機測試：用一張全灰圖測延遲
    est = MetricDepthEstimator()
    dummy = np.full((720, 960, 3), 128, dtype=np.uint8)
    # 預熱一次（第一次 CUDA 推論會比較慢）
    est.estimate_center_distance_m(dummy)
    dist, ms = est.estimate_center_distance_m(dummy)
    print(f"[測試完成] 估計距離: {dist:.2f} m | 單張推論耗時: {ms:.1f} ms")