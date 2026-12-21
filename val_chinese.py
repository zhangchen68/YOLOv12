import warnings

warnings.filterwarnings('ignore')
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

if __name__ == '__main__':
    # ===================== 只需要改下面这3个路径 =====================
    # 1. 你的训练好的权重路径
    model_path = r'runs/train/exp13/weights/best.pt'
    # 2. 要生成中文框的图片路径
    img_path = r'C:\Users\21978\Desktop\新建文件夹 (2)'
    # 3. 微软雅黑字体的绝对路径（必须和train.py同目录）
    font_path = r'C:\BISHE\yolov12-main\msyh.ttc'
    # =================================================================

    # 加载模型（只做检测，不做任何绘图）
    model = YOLO(model_path)

    # 中文类别名（顺序必须和你训练时的英文顺序100%一致！）
    chinese_names = [
        '冠根腐病', '叶锈病', '白粉病', '小麦蚜虫', '健康小麦',
        '小麦赤霉病', '小麦胞囊线虫病', '小麦散黑穗病', '小麦红蜘蛛',
        '小麦尖孢眼斑病', '小麦茎基腐病', '小麦全蚀病'
    ]

    # 读取图片
    img = cv2.imread(img_path)
    if img is None:
        print(f"错误：找不到图片 {img_path}")
        exit()

    # 运行检测（关闭所有自动绘图）
    results = model(img, conf=0.25, iou=0.45, verbose=False)

    # 转换为PIL格式，支持中文
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    font = ImageFont.truetype(font_path, 12)  # 字体大小和原图一致

    # 手动绘制每一个检测框和中文标签
    for box in results[0].boxes:
        # 获取坐标、类别、置信度
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        cls_id = int(box.cls[0].item())
        conf = float(box.conf[0].item())

        # 生成中文标签
        label = f"{chinese_names[cls_id]} {conf:.2f}"

        # 1. 画紫色检测框（和你原图颜色完全一致）
        draw.rectangle([(x1, y1), (x2, y2)], outline=(255, 0, 255), width=2)

        # 2. 画紫色标签背景
        text_width, text_height = draw.textsize(label, font=font)
        draw.rectangle(
            [(x1, y1 - text_height - 2), (x1 + text_width, y1)],
            fill=(255, 0, 255)
        )

        # 3. 画白色中文文字
        draw.text((x1, y1 - text_height - 2), label, font=font, fill=(255, 255, 255))

    # 保存结果
    save_path = '中文结果_最终版.jpg'
    img_result = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    cv2.imwrite(save_path, img_result)
    print(f"✅ 中文检测结果已保存到：{save_path}")