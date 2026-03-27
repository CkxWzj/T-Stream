# 测试
from ultralytics import YOLO 
model = YOLO(r'D:\TwoStream_Yolov8-main\TwoStream\runs\detect\train17\weights\best.pt')
metrics = model.val(data=r'D:\TwoStream_Yolov8-main\TwoStream\data\data_316.yaml',split='test',imgsz=640,batch=16)
