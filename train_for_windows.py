# #训练
# from multiprocessing import freeze_support
# from ultralytics import YOLO
#
# import ultralytics.nn.tasks
# def main():
#     model = YOLO(r'D:\new-project\TwoStream_Yolov8-main\TwoStream\yaml\PC2f_MPF_yolov8n.yaml')
#     results = model.train(data=r'D:\new-project\TwoStream_Yolov8-main\TwoStream\data\data_316.yaml',batch=4,epochs=200)
#
#
# if __name__ == "__main__":
#     freeze_support()  # 加上这一句,防止windows环境下的多进程报错
#     main()

from multiprocessing import freeze_support
from ultralytics import YOLO  # 如果使用yolov8注释这行代码
#from ultralytics import YOLO as YOLO        #如果使用yolov10注释这行代码
#from ultralytics import RTDETR as YOLO
import ultralytics.nn.tasks
import warnings
import os
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
warnings.filterwarnings('ignore')
# 模型配置文件
model_yaml_path = r"D:\new-project\TwoStream_Yolov8-main\TwoStream\ultralytics\cfg\models\v8\yolov8.yaml"
#数据集配置文件
data_yaml_path = r'D:\new-project\TwoStream_Yolov8-main\TwoStream\data\drone.yaml'
if __name__ == '__main__':
    model = YOLO(model_yaml_path)
    #训练模型
    # model.load("runs/yolov10/v104/weights/best.pt")
    results = model.train(data=data_yaml_path,
                          imgsz=640,
                          epochs=300,
                          batch=8,
                          workers=0,
                          # optimizer='SGD',  # using SGD
                          amp=False,  # 如果出现训练损失为Nan可以关闭amp
                          # project='runs/V10train',
                          project='runs/two',
                          name='v10',
                          )