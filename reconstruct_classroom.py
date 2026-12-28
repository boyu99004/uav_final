import os
import shutil
import numpy as np
import open3d as o3d
import pycolmap

IMAGE_DIR = "captured_images"
WORKSPACE_DIR = "colmap_workspace"
DB_PATH = os.path.join(WORKSPACE_DIR, "database.db")
SPARSE_DIR = os.path.join(WORKSPACE_DIR, "sparse")
OUTPUT_PLY = "classroom_colmap.ply"


def run_colmap_sfm():
    if os.path.exists(WORKSPACE_DIR):
        shutil.rmtree(WORKSPACE_DIR)
    os.makedirs(SPARSE_DIR, exist_ok=True)

    print("1/3 正在提取影像特徵 (SIFT，已針對筆電優化記憶體與執行緒)...")
    ext_options = pycolmap.FeatureExtractionOptions()
    ext_options.max_image_size = 1200
    ext_options.num_threads = 4
    ext_options.sift.max_num_features = 4096

    pycolmap.extract_features(
        database_path=DB_PATH,
        image_path=IMAGE_DIR,
        camera_mode=pycolmap.CameraMode.SINGLE,
        extraction_options=ext_options,
    )

    print("2/3 正在進行全照片配對 (Exhaustive Matching)...")
    match_options = pycolmap.FeatureMatchingOptions()
    match_options.num_threads = 4

    pycolmap.match_exhaustive(
        database_path=DB_PATH,
        matching_options=match_options,
    )

    print("3/3 正在執行全域增量式重建 (Incremental Mapping / Bundle Adjustment)...")
    maps = pycolmap.incremental_mapping(
        database_path=DB_PATH,
        image_path=IMAGE_DIR,
        output_path=SPARSE_DIR,
    )

    if not maps:
        raise RuntimeError("COLMAP 無法建立任何 3D 地圖，請確認 captured_images/ 中的照片有足夠重疊度。")

    best_idx = max(maps.keys(), key=lambda k: len(maps[k].points3D))
    rec = maps[best_idx]
    print(f"\n重建完成！共對齊 {len(rec.images)} 張照片，產生 {len(rec.points3D):,} 個精準 3D 點。")
    return rec


def export_and_visualize(rec):
    points = []
    colors = []
    for p in rec.points3D.values():
        points.append(p.xyz)
        colors.append(p.color / 255.0)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.array(points, dtype=np.float64))
    pcd.colors = o3d.utility.Vector3dVector(np.array(colors, dtype=np.float64))

    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.5)
    o3d.io.write_point_cloud(OUTPUT_PLY, pcd)
    print(f"已儲存精準點雲檔：{OUTPUT_PLY}（剩餘 {len(pcd.points):,} 點）")

    # 標示每張照片的真實 3D 相機位置（紅色小球）
    geometries = [pcd]
    for img in rec.images.values():
        cam_center = img.projection_center()
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.08)
        sphere.translate(cam_center)
        sphere.paint_uniform_color([1.0, 0.2, 0.2])
        geometries.append(sphere)

    o3d.visualization.draw_geometries(
        geometries,
        window_name="COLMAP 3D Classroom (Red = Camera Positions)",
        width=1280,
        height=720,
    )


def main():
    if not os.path.isdir(IMAGE_DIR):
        raise RuntimeError(f"找不到資料夾：{IMAGE_DIR}")
    rec = run_colmap_sfm()
    export_and_visualize(rec)


if __name__ == "__main__":
    main()