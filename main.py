#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Script Name:aim_bots
Description:
1.使用dxcam捕捉屏幕中心640*480的区域
2.使用训练好的模型捕捉bot位置，并返回距离准星最近的bot的坐标
3.检测键盘行为，按特定键时启用自瞄，按特定键退出程序
4.使用mouse库，将准星移动到检测到的目标的正中央
Author:shiroha_pantsu
Date:2025-12-14
"""

import math
import keyboard
import mouse
from ultralytics import YOLO
import cv2 as cv
import numpy as np
import dxcam

SCREEN_SIZE = (2560, 1600)
FOV_SIZE = (640, 480)
CONF_THRESHOLD = 0.5
model = YOLO('aimbot.pt')

region_left = (SCREEN_SIZE[0] - FOV_SIZE[0]) // 2
region_top = (SCREEN_SIZE[1] - FOV_SIZE[1]) // 2
region_right = region_left + FOV_SIZE[0]
region_bottom = region_top + FOV_SIZE[1]

AIM_KEY = 'ctrl'


# 判断目标并返回最近的目标的中心位置
def target_position(result):
    boxes = result.boxes.xywh.cpu().numpy()

    nearest_dist = math.hypot(FOV_SIZE[0], FOV_SIZE[1])
    target = None
    for box in boxes:
        x, y, w, h = box
        dist = math.hypot(x - FOV_SIZE[0] // 2, y - FOV_SIZE[1]//2)

        if dist < nearest_dist:
            nearest_dist = dist
            target = (x, y)
    return target

# 鼠标的移动
def aim(target):
    offset_x = target[0] - FOV_SIZE[0] // 2
    offset_y = target[1] - FOV_SIZE[1] // 2

    mouse.move(offset_x, offset_y,absolute=False)


def main():
    # 初始化dxcam
    area = dxcam.create(output_idx=0, output_color="BGR")
    area.start(region=(region_left, region_top, region_right, region_bottom), target_fps=60, video_mode=True)
    print("初始化dxcam成功")

    while True:
        if keyboard.is_pressed("backspace"):
            print("已退出")
            break

        # 获取帧
        frame = area.get_latest_frame()
        if frame is None:
            continue

        # 获取结果
        results = model(frame, stream=True, verbose=False, conf=CONF_THRESHOLD)

        for result in results:
            if keyboard.is_pressed(AIM_KEY):
                target = target_position(result)
                if target is not None:
                    aim(target)

    area.stop()

if __name__ == '__main__':
    main()
