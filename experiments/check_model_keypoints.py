"""
Step 1: 检查 last.pt 的关键点定义

确认：
1. 关键点数量（K）
2. 关键点格式（(K,3) 或 (K,2)）
3. 关键点的语义顺序
"""

from ultralytics import YOLO
import cv2
import numpy as np
from pathlib import Path
import argparse


def check_model_info(model_path: str):
    """检查模型基本信息"""
    print("=" * 60)
    print("Step 1.1: 检查模型基本信息")
    print("=" * 60)
    
    try:
        m = YOLO(model_path)
        print(f"✅ Model loaded: {model_path}")
        print(f"   Task: {m.task}")
        
        # 检查YAML配置
        if hasattr(m, 'model') and hasattr(m.model, 'yaml'):
            yaml_config = m.model.yaml
            print(f"\n📋 Model YAML Config:")
            print(f"   Classes (nc): {yaml_config.get('nc', 'N/A')}")
            print(f"   Class names: {yaml_config.get('names', 'N/A')}")
            
            kpt_shape = yaml_config.get('kpt_shape', None)
            if kpt_shape:
                print(f"   ✅ Keypoint shape: {kpt_shape}")
                print(f"      → {kpt_shape[0]} keypoints, {kpt_shape[1]} dimensions per point")
            else:
                print(f"   ⚠️  No kpt_shape in YAML")
        
        return m
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None


def visualize_keypoints(model, image_path: str, output_path: str = None):
    """
    Step 1.2: 可视化关键点编号
    
    在图像上绘制每个关键点的编号，用于确认语义顺序
    """
    print("\n" + "=" * 60)
    print("Step 1.2: 可视化关键点编号")
    print("=" * 60)
    
    if not Path(image_path).exists():
        print(f"❌ Image not found: {image_path}")
        return None
    
    # 读取图像
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"❌ Cannot read image: {image_path}")
        return None
    
    print(f"📸 Image: {image_path}")
    print(f"   Size: {img.shape[1]}x{img.shape[0]}")
    
    # 预测
    print("\n🔍 Running prediction...")
    results = model.predict(image_path, verbose=False)
    
    if len(results) == 0:
        print("❌ No results returned")
        return None
    
    result = results[0]
    
    # 检查关键点
    if result.keypoints is None or len(result.keypoints.data) == 0:
        print("❌ No keypoints detected")
        return None
    
    kpts = result.keypoints.data[0].cpu().numpy()
    print(f"\n✅ Keypoints detected:")
    print(f"   Shape: {kpts.shape}")
    print(f"   Number of keypoints: {kpts.shape[0]}")
    print(f"   Dimensions per point: {kpts.shape[1]}")
    
    # 检查可见性维度
    has_visibility = kpts.shape[1] >= 3
    if has_visibility:
        visible_count = np.sum(kpts[:, 2] > 0)
        print(f"   Visible keypoints: {visible_count}/{kpts.shape[0]}")
    
    # 绘制关键点
    vis_img = img.copy()
    
    # 定义颜色（循环使用）
    colors = [
        (0, 255, 0),    # 绿色
        (255, 0, 0),    # 蓝色
        (0, 0, 255),    # 红色
        (255, 255, 0),  # 青色
        (255, 0, 255),  # 洋红
        (0, 255, 255),  # 黄色
    ]
    
    for i, kpt in enumerate(kpts):
        x, y = int(kpt[0]), int(kpt[1])
        
        # 检查可见性
        if has_visibility:
            v = kpt[2]
            if v == 0:
                # 不可见：灰色小点
                cv2.circle(vis_img, (x, y), 2, (128, 128, 128), -1)
                cv2.putText(vis_img, str(i), (x+4, y-4), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.3, (128, 128, 128), 1)
            elif v == 1:
                # 部分可见：黄色
                cv2.circle(vis_img, (x, y), 4, (0, 255, 255), -1)
                cv2.putText(vis_img, str(i), (x+4, y-4), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
            else:
                # 完全可见：绿色
                color = colors[i % len(colors)]
                cv2.circle(vis_img, (x, y), 5, color, -1)
                cv2.putText(vis_img, str(i), (x+5, y-5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        else:
            # 没有可见性维度：默认绿色
            color = colors[i % len(colors)]
            cv2.circle(vis_img, (x, y), 5, color, -1)
            cv2.putText(vis_img, str(i), (x+5, y-5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    # 尝试连接关键点成品丝线段
    # 如果40个关键点，可能是20条品丝（每2个点一条）
    # 如果24个关键点，是12条品丝（每2个点一条）
    num_frets = kpts.shape[0] // 2
    if kpts.shape[0] % 2 == 0 and num_frets > 0:
        print(f"\n📏 Attempting to connect keypoints into {num_frets} fret lines...")
        for i in range(num_frets):
            idx_a = i * 2
            idx_b = i * 2 + 1
            
            if has_visibility:
                if kpts[idx_a, 2] > 0 and kpts[idx_b, 2] > 0:
                    pt_a = (int(kpts[idx_a, 0]), int(kpts[idx_a, 1]))
                    pt_b = (int(kpts[idx_b, 0]), int(kpts[idx_b, 1]))
                    cv2.line(vis_img, pt_a, pt_b, (0, 255, 255), 2)
            else:
                pt_a = (int(kpts[idx_a, 0]), int(kpts[idx_a, 1]))
                pt_b = (int(kpts[idx_b, 0]), int(kpts[idx_b, 1]))
                cv2.line(vis_img, pt_a, pt_b, (0, 255, 255), 2)
    
    # 添加信息文本
    info_text = [
        f"Keypoints: {kpts.shape[0]}",
        f"Format: {kpts.shape[1]}D",
        f"Image: {Path(image_path).name}"
    ]
    y_offset = 30
    for text in info_text:
        cv2.putText(vis_img, text, (10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        y_offset += 25
    
    # 保存或显示
    if output_path:
        cv2.imwrite(str(output_path), vis_img)
        print(f"\n✅ Visualization saved: {output_path}")
    else:
        output_path = Path(image_path).parent / f"kpt_debug_{Path(image_path).name}"
        cv2.imwrite(str(output_path), vis_img)
        print(f"\n✅ Visualization saved: {output_path}")
    
    return kpts, vis_img


def print_keypoint_summary(kpts: np.ndarray):
    """打印关键点摘要信息"""
    print("\n" + "=" * 60)
    print("Step 1.3: 关键点摘要")
    print("=" * 60)
    
    print(f"\n📊 Keypoint Statistics:")
    print(f"   Total keypoints: {kpts.shape[0]}")
    print(f"   Dimensions: {kpts.shape[1]}")
    
    if kpts.shape[1] >= 3:
        visible = np.sum(kpts[:, 2] > 0)
        occluded = np.sum(kpts[:, 2] == 1)
        fully_visible = np.sum(kpts[:, 2] == 2)
        invisible = np.sum(kpts[:, 2] == 0)
        
        print(f"\n   Visibility:")
        print(f"      Fully visible (v=2): {fully_visible}")
        print(f"      Occluded (v=1): {occluded}")
        print(f"      Invisible (v=0): {invisible}")
    
    # 坐标范围
    x_min, x_max = kpts[:, 0].min(), kpts[:, 0].max()
    y_min, y_max = kpts[:, 1].min(), kpts[:, 1].max()
    print(f"\n   Coordinate range:")
    print(f"      X: [{x_min:.1f}, {x_max:.1f}]")
    print(f"      Y: [{y_min:.1f}, {y_max:.1f}]")
    
    # 假设每2个点组成一条品丝
    num_frets = kpts.shape[0] // 2
    if kpts.shape[0] % 2 == 0 and num_frets > 0:
        print(f"\n   💡 Hypothesis: {kpts.shape[0]} keypoints = {num_frets} frets × 2 endpoints")
        print(f"      → Keypoints 0-1: Fret 0 (A, B)")
        print(f"      → Keypoints 2-3: Fret 1 (A, B)")
        if num_frets <= 12:
            print(f"      → ...")
            print(f"      → Keypoints {num_frets*2-2}-{num_frets*2-1}: Fret {num_frets-1} (A, B)")
        else:
            print(f"      → ... (total {num_frets} frets)")
            print(f"      → Keypoints {num_frets*2-2}-{num_frets*2-1}: Fret {num_frets-1} (A, B)")


def main():
    parser = argparse.ArgumentParser(description="Check last.pt keypoint definition")
    parser.add_argument("--model", type=str, default="last.pt", help="Model path")
    parser.add_argument("--image", type=str, required=True, help="Test image path")
    parser.add_argument("--output", type=str, help="Output visualization path")
    
    args = parser.parse_args()
    
    # Step 1.1: 检查模型信息
    model = check_model_info(args.model)
    if model is None:
        return
    
    # Step 1.2: 可视化关键点
    result = visualize_keypoints(model, args.image, args.output)
    if result is None:
        return
    
    kpts, vis_img = result
    
    # Step 1.3: 打印摘要
    print_keypoint_summary(kpts)
    
    print("\n" + "=" * 60)
    print("✅ Check complete!")
    print("=" * 60)
    print("\n📝 Next steps:")
    print("   1. Review the visualization image to confirm keypoint semantics")
    print("   2. Note the keypoint count and format")
    print("   3. Proceed to Step 2: kpt → 12 zone generation")


if __name__ == "__main__":
    main()
