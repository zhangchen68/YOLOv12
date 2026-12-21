from ultralytics import YOLO

# 加载训练好的 YOLOv12 模型
model = YOLO(r'C:\BISHE\yolov12-main\runs\train\exp6\weights\best.pt')

# 导出为 ONNX 格式
#model.export(format='onnx')

model.export(format='onnx', imgsz=640)#我的输入是图像尺寸固定的640*640，所以我写死了
