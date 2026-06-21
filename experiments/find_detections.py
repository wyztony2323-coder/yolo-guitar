"""
快速查找能检测到关键点的图像

遍历图像目录，找到模型能成功检测的图像
"""

from ultralytics import YOLO
import cv2
from pathlib import Path
import argparse
from tqdm import tqdm


def find_detections(model_path: str, images_dir: str, max_images: int = 50):
    """
    查找能检测到关键点的图像
    
    Args:
        model_path: 模型路径
        images_dir: 图像目录
        max_images: 最多检查的图像数量
    """
    print("=" * 60)
    print("查找能检测到关键点的图像")
    print("=" * 60)
    
    # 加载模型
    print(f"\n📦 Loading model: {model_path}")
    model = YOLO(model_path)
    
    # 获取图像列表
    images_dir = Path(images_dir)
    image_files = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png"))
    image_files = image_files[:max_images]
    
    print(f"\n📸 Checking {len(image_files)} images...")
    
    detected_images = []
    
    for img_file in tqdm(image_files, desc="Checking images"):
        # 预测
        results = model.predict(str(img_file), verbose=False)
        
        if len(results) > 0 and results[0].keypoints is not None:
            if len(results[0].keypoints.data) > 0:
                kpts = results[0].keypoints.data[0].cpu().numpy()
                detected_images.append({
                    'path': str(img_file),
                    'name': img_file.name,
                    'keypoints': kpts.shape[0],
                    'shape': kpts.shape
                })
    
    print(f"\n✅ Found {len(detected_images)} images with detections")
    
    if len(detected_images) > 0:
        print("\n📋 Detected images:")
        for i, img_info in enumerate(detected_images[:10]):  # 只显示前10个
            print(f"   {i+1}. {img_info['name']} - {img_info['keypoints']} keypoints, shape: {img_info['shape']}")
        
        # 返回第一个检测到的图像
        return detected_images[0]['path']
    else:
        print("\n❌ No detections found in any image")
        print("\n💡 Suggestions:")
        print("   1. 检查图像是否包含指板")
        print("   2. 尝试不同的图像目录")
        print("   3. 检查模型是否适合这些图像")
        return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Find images with detections")
    parser.add_argument("--model", type=str, default="last.pt", help="Model path")
    parser.add_argument("--images-dir", type=str, 
                       default="guitar_dataset/out/images",
                       help="Images directory")
    parser.add_argument("--max-images", type=int, default=100, 
                       help="Maximum images to check")
    
    args = parser.parse_args()
    
    result = find_detections(args.model, args.images_dir, args.max_images)
    
    if result:
        print(f"\n✅ Use this image for testing:")
        print(f"   {result}")
        print(f"\n💡 Run:")
        print(f"   python check_model_keypoints.py --model {args.model} --image {result}")
