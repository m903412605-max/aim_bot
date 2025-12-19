#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Script Name:extract_frame
Description:Input a video,create a framecut and save it at a folder each 60 frames
Author:shiroha_pantsu
Date:2025-12-8
"""

import cv2 as cv
import os

INTERVAL = 60

# 判断根目录下是否存在目标文件夹，否则创建
def create_Output_Folder(output_folder: str) -> str:
    save_path = os.path.join(os.getcwd(), output_folder)

    if os.path.exists(save_path):
        print(f"将保存至{save_path}")
    else:
        os.mkdir(save_path)
        print(f"已创建文件夹{save_path}")

    return save_path

# 完成主要操作
def extract_frames(video_path: str, save_path: str, INTERVAL: int) -> None:
    cap = cv.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"无法打开视频文件: {video_path}")
        return

    frame_count = 0
    saved_count = 0

    while True:
        success, frame = cap.read()
        if not success:
            break

        if frame_count % INTERVAL == 0:
            filename=os.path.join(save_path, f"{saved_count:04d}.jpg")
            cv.imwrite(filename, frame)
            print(f"保存图片{filename}，原视频第{frame_count}帧")

            saved_count += 1

        frame_count += 1

    cap.release()

if __name__ == "__main__":
    video=input("请输入视频路径")
    output="pictures"

    if os.path.exists(video):
        create_Output_Folder(output)
        extract_frames(video, output, INTERVAL)
    else:
        print(f"错误，找不到{video}")

