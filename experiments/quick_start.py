"""
快速启动脚本：一键运行所有检查步骤

按照实验设计，依次执行：
1. 检查模型关键点定义
2. 测试 kpt → zones 生成
3. 运行完整实验（可选）
"""

import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from experiments.check_model_keypoints import check_model_info, visualize_keypoints, print_keypoint_summary
from experiments.test_kpt_to_zones import test_kpt_to_zones
import argparse


def quick_check(model_path: str, test_image: str):
    """
    快速检查：Step 1 + Step 2
    
    Args:
        model_path: 模型路径
        test_image: 测试图像路径
    """
    print("=" * 60)
    print("🚀 Quick Start: Model Check + Zone Generation Test")
    print("=" * 60)
    
    # Step 1: 检查模型
    print("\n" + "=" * 60)
    print("STEP 1: 检查模型关键点定义")
    print("=" * 60)
    
    model = check_model_info(model_path)
    if model is None:
        print("❌ Failed to load model")
        return
    
    # 可视化关键点
    result = visualize_keypoints(model, test_image, 
                                 output_path="experiments/output/kpt_debug.jpg")
    if result is None:
        print("❌ Failed to visualize keypoints")
        return
    
    kpts, vis_img = result
    print_keypoint_summary(kpts)
    
    # Step 2: 测试zone生成
    print("\n" + "=" * 60)
    print("STEP 2: 测试 kpt → 12 zones 生成")
    print("=" * 60)
    
    test_kpt_to_zones(model_path, test_image, "experiments/output")
    
    print("\n" + "=" * 60)
    print("✅ Quick Check Complete!")
    print("=" * 60)
    print("\n📁 Output files:")
    print("   - experiments/output/kpt_debug.jpg (关键点编号可视化)")
    print("   - experiments/output/zones_equal_*.jpg (等分方法)")
    print("   - experiments/output/zones_fret_*.jpg (品丝线段方法，如果K=24)")
    print("   - experiments/output/keypoints_*.jpg (关键点编号)")
    
    print("\n📝 Next Steps:")
    print("   1. 查看可视化图像，确认关键点语义")
    print("   2. 记录关键点数量 (K) 和格式")
    print("   3. 如果结果可接受，运行完整实验:")
    print("      python experiments/experiment_framework.py --model last.pt --data-dir <test_images>")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quick start: check model + test zones")
    parser.add_argument("--model", type=str, default="last.pt", help="Model path")
    parser.add_argument("--image", type=str, required=True, help="Test image path")
    
    args = parser.parse_args()
    
    quick_check(args.model, args.image)
