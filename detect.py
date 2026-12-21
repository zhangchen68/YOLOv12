# -*- coding: utf-8 -*-
"""
@Auth ： 张琛
@File ：detect.py
@IDE ：PyCharm
@Motto:南阳理工学院张琛
@Email ：179958974@qq.com
"""

from ultralytics import YOLO

if __name__ == '__main__':

    # Load a model
    model = YOLO(model=r'C:\BISHE\yolov12-main\runs\train\exp13\weights\best.pt')
    model.predict(source=r'C:\Users\21978\Desktop\新建文件夹 (2)',
                  save=True,
                  show=False,

                  iou=0.45
                  )