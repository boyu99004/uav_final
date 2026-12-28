[uav_01.md](https://github.com/user-attachments/files/36946187/uav_01.md)
# UAV_01 室內自主無人機 3D 建模專案說明

本文件說明專案中各個核心 Python 模組、設定檔與資料夾的用途，協助團隊成員快速了解系統架構與資料流向。

---

## 一、主程式與全域設定

| 檔案名稱 | 用途說明 |
| :--- | :--- |
| `main.py` | 專案主程式進入點，負責初始化無人機連線、影像串流、遙測介面、安全控制與鍵盤操作迴圈。 |
| `config.py` | 全域參數設定檔，包含飛行高度上下限、單步前進距離（`SCAN_STEP_CM`）、懸停等待時間、低電量返航門檻（`RETURN_BATTERY_PERCENT`）等。 |
| `mission_state.json` | 自動任務的斷點續拍狀態檔，記錄目前拍攝層級（Low / Mid / High）、邊界步數與已拍攝張數；若要從頭飛需先刪除此檔。 |

---

## 二、自主任務與視覺避障

| 檔案名稱 | 用途說明 |
| :--- | :--- |
| `auto_mission.py` | 執行三層階梯（Low: 160cm、Mid: 180cm、High: 205cm）「走、停、拍」自動任務的核心邏輯，包含 `9 × 10 m` 矩形路徑規劃、輕量反向微煞車防彈、每 2 步以氣壓計 `h` 補償定高、低電量快速直飛返航（RTH）與斷點續拍。 |
| `depth_estimator.py` | 整合 `Depth-Anything-V2-Metric-Indoor-Small`（CUDA FP16）的單目距離估計模組，提供前方障礙物距離判斷（預設中央 ROI 15% 分位數 `< 1.2 m` 視為遇障轉向）。 |

---

## 三、無人機控制、影像串流與介面

| 檔案名稱 | 用途說明 |
| :--- | :--- |
| `drone_controller.py` | 封裝 `djitellopy` 指令，負責無人機連線、起飛、降落、RC 速度控制、懸停與狀態讀取。 |
| `camera_stream.py` | 管理無人機即時影像串流，提供背景擷取最新畫面的介面給顯示介面、避障與拍照任務使用。 |
| `keyboard_controller.py` | 處理鍵盤手動操控與任務觸發按鍵（如啟動自動任務 `M`、緊急降落等）。 |
| `dashboard.py` | 繪製即時狀態監控介面（HUD / 儀表板），顯示影像畫面、高度、電量與飛行狀態。 |
| `telemetry.py` | 收集並整理無人機的遙測數據（如高度、ToF、電量、姿態角等）。 |
| `safety_controller.py` | 負責飛行安全保護機制，包含超限保護、緊急中止與異常降落邏輯。 |
| `baro_receiver.py` | 接收外部氣壓計數據（若有接載），協助紀錄與比對飛行高度。 |
| `flight_trace.py` | 紀錄飛行軌跡與遙測歷史資料，方便事後分析飛行表現。 |

---

## 四、定位、定高與光流模組

| 檔案名稱 | 用途說明 |
| :--- | :--- |
| `localization.py` | 整合定位與高度資訊，供系統追蹤無人機相對位置。 |
| `height_estimator.py` | 高度估計模組，結合感測器資訊估算穩定飛行高度（被 `localization.py` 引用）。 |
| `height_estimator_v2.py` | 進階版高度估計基礎類別（供 `height_estimator.py` 繼承使用）。 |
| `optical_flow_worker.py` | 背景執行光流計算的工作執行緒。 |
| `optical_flow.py` | 光流估計演算法實作，用來估算無人機在水平方向的移動速度與位移。 |

---

## 五、3D 重建與影像資料夾

| 檔案 / 資料夾名稱 | 用途說明 |
| :--- | :--- |
| `reconstruct_classroom.py` | 使用 `pycolmap` 執行特徵提取、全照片配對（Exhaustive Matching）與增量式稀疏重建（SfM），產出供 Postshot 使用的相機內外參與稀疏點雲。 |
| `captured_images/` | 存放無人機「走、停、拍」任務拍攝的所有原始照片。 |
| `colmap_workspace/` | COLMAP 工作目錄，包含資料庫 `database.db` 與稀疏重建結果 `sparse/`（若拆成多個子模型，匯入 Postshot 時請挑選 `images.bin` 最大的那個資料夾）。 |
| `classroom_colmap.ply` | 稀疏重建匯出的點雲預覽檔，方便用 Open3D 快速檢視重建輪廓。 |

---

## 六、標準工作流程（簡述）

1. **連線與飛行拍攝**：確認電腦已連上無人機熱點後執行 `python main.py`，按 `M` 啟動三層「走、停、拍」任務，照片會存入 `captured_images/`。
2. **稀疏重建**：執行 `reconstruct_classroom.py` 產生 `colmap_workspace/sparse/` 下的模型檔（`cameras.bin`、`images.bin`、`points3D.bin`）。
3. **匯入 Postshot 訓練**：將 `captured_images/` 與 `sparse/` 中 **`images.bin` 最大**的那一個子資料夾一起匯入 Jawset Postshot，進行 3D Gaussian Splatting 訓練。
