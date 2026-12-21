from ultralytics import YOLO

# 加载你训练好的模型
model = YOLO(r'C:\BISHE\yolov12-main\runs\train\exp6\weights\best.pt')

# ✅ 导出【树莓派专用 ONNX 模型】（核心参数一个都不能少）
model.export(
    format='onnx',     # 格式
    imgsz=640,         # 固定640×640（和你代码一致）
    simplify=True,     # 🚀 必须加！简化模型（树莓派CPU推理必备）
    opset=17,          # 兼容树莓派的onnxruntime
    device='cpu',      # 导出CPU版本（树莓派无GPU）
    half=False         # 关闭半精度（树莓派CPU不支持）
)