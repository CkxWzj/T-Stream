from ultralytics import YOLO
import pytest

def test_yolo_val():
    model = YOLO(r'D:\new-project\TwoStream_Yolov8-main\TwoStream\runs\new\rgb+r\weights\best.pt')
    metrics = model.predict(
        data=r'D:\new-project\TwoStream_Yolov8-main\TwoStream\data\data_316.yaml',
        split='test',
        imgsz=640,
        batch=16,
        workers=0,
        save=True,  # 确保保存检测图
        save_dir='runs/detect/val_images'
    )
    assert metrics is not None  # 添加断言以验证结果

if __name__ == "__main__":
    main(["-v", __file__])