"""
测试：从关键点生成12个zone

快速验证 kpt → zone 的几何划分是否正确
"""

import cv2
import numpy as np
from pathlib import Path
import argparse
from kpt_to_zones import FretboardGeometryFitter, visualize_zones
from check_model_keypoints import check_model_info, visualize_keypoints


def test_kpt_to_zones(model_path: str, image_path: str, output_dir: str = "experiments/output"):
    """
    完整测试流程：
    1. 加载模型并预测关键点
    2. 从关键点生成12个zone
    3. 可视化结果
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("测试：kpt → 12 zones")
    print("=" * 60)
    
    # Step 1: 加载模型并预测
    from ultralytics import YOLO
    model = YOLO(model_path)
    
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"❌ Cannot read image: {image_path}")
        return
    
    h, w = img.shape[:2]
    print(f"\n📸 Image: {image_path}")
    print(f"   Size: {w}x{h}")
    
    # 预测
    results = model.predict(image_path, verbose=False)
    if len(results) == 0 or results[0].keypoints is None:
        print("❌ No keypoints detected")
        return
    
    kpts = results[0].keypoints.data[0].cpu().numpy()
    print(f"\n✅ Keypoints detected: {kpts.shape}")
    
    # Step 2: 生成zones
    fitter = FretboardGeometryFitter(num_frets=12, num_strings=6)
    
    # 方法1: 等分
    print("\n🔧 Method 1: Equal division")
    zones_equal = fitter.generate_zones(kpts, (h, w), method="equal")
    print(f"   Generated {len(zones_equal)} zones")
    
    # 方法2: 品丝线段（如果24个关键点）
    zones_fret = []
    if kpts.shape[0] == 24:
        print("\n🔧 Method 2: Fret lines")
        zones_fret = fitter.generate_zones(kpts, (h, w), method="fret_lines")
        print(f"   Generated {len(zones_fret)} zones")
    
    # Step 3: 可视化
    print("\n🎨 Generating visualizations...")
    
    # 可视化1: 等分方法
    vis_equal = visualize_zones(img.copy(), zones_equal, kpts)
    output_equal = output_dir / f"zones_equal_{Path(image_path).stem}.jpg"
    cv2.imwrite(str(output_equal), vis_equal)
    print(f"   ✅ Saved: {output_equal}")
    
    # 可视化2: 品丝线段方法（如果有）
    if len(zones_fret) > 0:
        vis_fret = visualize_zones(img.copy(), zones_fret, kpts)
        output_fret = output_dir / f"zones_fret_{Path(image_path).stem}.jpg"
        cv2.imwrite(str(output_fret), vis_fret)
        print(f"   ✅ Saved: {output_fret}")
    
    # 可视化3: 关键点编号（用于确认语义）
    vis_kpts = img.copy()
    kpts_xy = kpts[:, :2] if kpts.shape[1] >= 2 else kpts
    for i, kpt in enumerate(kpts_xy):
        x, y = int(kpt[0]), int(kpt[1])
        cv2.circle(vis_kpts, (x, y), 5, (0, 255, 0), -1)
        cv2.putText(vis_kpts, str(i), (x+5, y-5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    output_kpts = output_dir / f"keypoints_{Path(image_path).stem}.jpg"
    cv2.imwrite(str(output_kpts), vis_kpts)
    print(f"   ✅ Saved: {output_kpts}")
    
    # 打印zone信息
    print("\n📊 Zone Information (Equal Division):")
    for zone in zones_equal[:3]:  # 只打印前3个
        print(f"   Zone {zone.id}: bbox={zone.bbox}, center={zone.center}")
    
    print("\n" + "=" * 60)
    print("✅ Test complete!")
    print("=" * 60)
    print(f"\n📁 Output directory: {output_dir}")
    print("\n📝 Next steps:")
    print("   1. Review the visualization images")
    print("   2. Confirm keypoint semantics from keypoints_*.jpg")
    print("   3. Compare zones_equal vs zones_fret methods")
    print("   4. Proceed to experiment framework if results look good")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test kpt → zones generation")
    parser.add_argument("--model", type=str, default="last.pt", help="Model path")
    parser.add_argument("--image", type=str, required=True, help="Test image path")
    parser.add_argument("--output", type=str, default="experiments/output", help="Output directory")
    
    args = parser.parse_args()
    
    test_kpt_to_zones(args.model, args.image, args.output)
