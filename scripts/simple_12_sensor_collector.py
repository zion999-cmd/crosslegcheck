#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import serial
import time
import csv
import os
import threading
from datetime import datetime

PORT = "/dev/cu.usbmodem142301"
BAUD = 9600

sensor_data = None
running = True

# ---- 防重复 & 稳定判断参数 ----
MIN_CHANGE_THRESHOLD = 10    # 小于这个变化认为重复（建议5~20之间调整）
IGNORE_ZERO_COUNT = 10       # 连续多少次全 0 视为无效（防止 Arduino连接丢失）
ZERO_FILTER = True

def serial_reader():
    """后台高速串口线程"""
    global sensor_data, running
    ser = serial.Serial(PORT, BAUD, timeout=1)
    ser.reset_input_buffer()

    while running:
        if ser.in_waiting:
            line = ser.readline().decode("utf-8").strip()

            if line.endswith(";"):
                line = line[:-1]

            parts = line.split(",")

            if len(parts) == 12:
                try:
                    values = [int(float(x)) for x in parts]
                    sensor_data = values
                except:
                    pass
        time.sleep(0.002)

    ser.close()


def display_data(label, sample_i, total):
    """轻量UI，不阻塞刷屏"""
    if sensor_data is None:
        return

    LEFT_INDEX  = [0,1,4,5,8,9]
    RIGHT_INDEX = [2,3,6,7,10,11]

    left  = sum(sensor_data[i] for i in LEFT_INDEX)
    right = sum(sensor_data[i] for i in RIGHT_INDEX)
    total_p = left + right

    print(f"\r[{label}] {sample_i}/{total}  |  L:{left}  R:{right}  T:{total_p}  | {sensor_data}", end="")


def save_csv(data, label):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"data/12_sensor_{label}_{timestamp}.csv"
    os.makedirs("data", exist_ok=True)

    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["label"] + [f"s{i+1}" for i in range(12)])
        writer.writerows(data)

    print(f"\n\n💾 已保存到: {filename}   共 {len(data)} 条样本")


def collect():
    global running

    print("\n请选择采集类型：")
    print("1 = Normal\n2 = Left Cross\n3 = Right Cross")
    m = input("> ").strip()

    label_map = {"1": "normal", "2": "left", "3": "right"}
    label = label_map.get(m, "normal")

    samples = int(input("\n采集数量 (默认1000)：") or "1000")

    print("\n📌 准备采集，请保持姿势不变，按 Enter 开始...")
    input()

    data = []
    count = 0

    last_display = time.time()
    last_valid_sample = None
    zero_frame_count = 0

    print("\n🔄 正在采集...（Ctrl+C 停止）\n")

    # 启动后台串口线程
    thread = threading.Thread(target=serial_reader)
    thread.daemon = True
    thread.start()

    while count < samples:

        if sensor_data:

            # ---- 过滤全0（无数据情况） ----
            if ZERO_FILTER and sum(sensor_data) == 0:
                zero_frame_count += 1
                if zero_frame_count > IGNORE_ZERO_COUNT:
                    print("\n⚠️ 警告：检测到连续空数据，请检查硬件连接!")
                continue
            else:
                zero_frame_count = 0


            # ---- 防重复策略 ----
            if last_valid_sample:
                diff = sum(abs(s - ls) for s, ls in zip(sensor_data, last_valid_sample))
                if diff < MIN_CHANGE_THRESHOLD:
                    # 不保存，但更新显示
                    if time.time() - last_display > 0.1:
                        display_data(label, count, samples)
                        last_display = time.time()
                    continue

            # ---- 通过过滤，保存数据 ----
            data.append([label] + sensor_data)
            last_valid_sample = sensor_data[:]
            count += 1


        # ---- UI 刷新 10Hz ----
        if time.time() - last_display > 0.1:
            display_data(label, count, samples)
            last_display = time.time()

        time.sleep(0.01)

    running = False
    save_csv(data, label)
    print("\n✨ 采集完成!")
    thread.join()


if __name__ == "__main__":
    collect()
