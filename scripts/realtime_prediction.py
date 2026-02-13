#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
12传感器实时坐姿预测 - 高速版本
连接到 /dev/cu.usbmodem142301 进行实时预测
"""

import serial
import time
import joblib
import numpy as np
import os
import sys
import csv
import threading
from datetime import datetime
import argparse

class FastRealtimePosturePredictor:
    """高速实时坐姿预测器"""
    
    def __init__(self, port='/dev/cu.usbmodem144301', save_data=False):
        """初始化预测器"""
        self.port = port
        self.serial_conn = None
        self.models_loaded = False
        self.last_display_time = 0
        self.display_interval = 0.05  # 50ms更新一次显示，提高实时性
        
        # 数据保存相关
        self.save_data = save_data
        self.saved_data = []
        self.filename = None
        
        # 加载模型
        self.load_models()
        
    def load_models(self):
        """加载训练好的模型"""
        print("📖 加载模型...")
        
        try:
            # 使用常规数据训练模型
            self.clf = joblib.load('models_12_sensors/svm_model.pkl')
            self.label_encoder = joblib.load('models_12_sensors/label_encoder.pkl')
            self.scaler = joblib.load('models_12_sensors/scaler.pkl')
            self.pca = joblib.load('models_12_sensors/pca.pkl')
            # 使用增强数据训练的模型，具有更好的泛化能力
            # self.clf = joblib.load('models_12_sensors/svm_model_augmented.pkl')
            # self.label_encoder = joblib.load('models_12_sensors/label_encoder_augmented.pkl')
            # self.scaler = joblib.load('models_12_sensors/scaler_augmented.pkl')
            # self.pca = joblib.load('models_12_sensors/pca_augmented.pkl')
            
            self.models_loaded = True
            print("✅ 模型加载成功")
            print(f"   支持的坐姿: {list(self.label_encoder.classes_)}")
            
        except Exception as e:
            print(f"❌ 模型加载失败: {e}")
            self.models_loaded = False
    
    def connect_sensor(self):
        """连接传感器"""
        if not self.models_loaded:
            print("❌ 模型未加载，无法连接传感器")
            return False
            
        try:
            self.serial_conn = serial.Serial(self.port, 115200, timeout=0.1)
            self.serial_conn.reset_input_buffer()
            print(f"✅ 已连接到 {self.port}")
            return True
        except Exception as e:
            print(f"❌ 连接失败: {e}")
            return False
    
    def read_sensor_data(self):
        """读取12个传感器数据 - 基于分号分割"""
        if not self.serial_conn or not self.serial_conn.is_open:
            return None
            
        try:
            # 读取一行数据
            if self.serial_conn.in_waiting > 0:
                line = self.serial_conn.readline().decode('utf-8').strip()
                
                if line:
                    # 移除末尾的分号
                    if line.endswith(';'):
                        line = line[:-1]
                    
                    # 解析逗号分隔的格式
                    if ',' in line:
                        values = line.split(',')
                        if len(values) >= 12:  # 可能有多余的值
                            try:
                                # 只取前12个值
                                sensors = [int(float(v.strip())) for v in values[:12]]
                                return sensors
                            except ValueError:
                                pass
                    
        except Exception as e:
            pass  # 静默处理错误，避免干扰实时性
        
        return None
    
    def predict_posture(self, sensor_data):
        """预测坐姿"""
        if not self.models_loaded or sensor_data is None:
            return None

        try:
            # 数据验证
            if len(sensor_data) != 12:
                return None

            # 如果所有传感器数据都为0，直接返回normal（无人坐）
            if all(s == 0 for s in sensor_data):
                return "normal"

            # 转换为numpy数组
            sensor_array = np.array(sensor_data).reshape(1, -12)

            # 预处理
            sensor_scaled = self.scaler.transform(sensor_array)
            sensor_pca = self.pca.transform(sensor_scaled)

            # 预测
            pred_encoded = self.clf.predict(sensor_pca)
            prediction = self.label_encoder.inverse_transform(pred_encoded)

            return prediction[0]

        except Exception as e:
            return None
    
    def setup_data_saving(self):
        """设置数据保存"""
        if not self.save_data:
            return
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.filename = f"data/12_sensor_realtime_{timestamp}.csv"
        os.makedirs("data", exist_ok=True)
        
        # 写入CSV头
        with open(self.filename, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["label"] + [f"s{i+1}" for i in range(12)])
        
        print(f"📊 数据将保存到: {self.filename}")
    
    def save_data_point(self, label, sensor_data):
        """保存单个数据点"""
        if not self.save_data:
            return
        
        # 检查是否与上一个数据相同（防重复策略）
        if self.saved_data and self.saved_data[-1][1:] == sensor_data:
            return
        
        # 保存数据
        with open(self.filename, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([label] + sensor_data)
        
        self.saved_data.append([label] + sensor_data)
    
    def display_prediction_fast(self, sensor_data, prediction):
        """高速显示预测结果"""
        current_time = time.time()
        
        # 控制显示更新频率
        if current_time - self.last_display_time < self.display_interval:
            return
        
        self.last_display_time = current_time
        
        # 使用ANSI转义序列实现快速更新
        sys.stdout.write("\033[H")  # 移动到顶部
        sys.stdout.write("\033[J")  # 清除屏幕
        
        print("🪑 12传感器实时坐姿预测 (高速版)")
        print("=" * 60)
        
        # 显示传感器数据（新布局：左右分组）
        print("📡 传感器实时数据 (新布局):")
        print("-" * 60)
        print("     左侧              |              右侧")
        print("-" * 60)
        
        # 按照新布局显示：左(1,2,5,6,9,10) | 右(3,4,7,8,11,12)
        left_sensors = [0, 1, 4, 5, 8, 9]   # 1,2,5,6,9,10
        right_sensors = [2, 3, 6, 7, 10, 11] # 3,4,7,8,11,12
        
        for i in range(6):
            left_idx = left_sensors[i]
            right_idx = right_sensors[i]
            left_val = sensor_data[left_idx]
            right_val = sensor_data[right_idx]
            
            left_name = f"S{left_idx+1:2d}"
            right_name = f"S{right_idx+1:2d}"
            
            print(f"   {left_name}:{left_val:4d}              |              {right_name}:{right_val:4d}")
        
        print("-" * 60)
        
        # 显示预测结果
        print(f"🎯 预测坐姿: {prediction.upper()}")
        
        # 统计信息
        total_pressure = sum(sensor_data)
        max_pressure = max(sensor_data)
        min_pressure = min(sensor_data)
        avg_pressure = total_pressure / 12
        
        # 左右压力统计（新布局）
        left_pressure = sum(sensor_data[i] for i in [0, 1, 4, 5, 8, 9])   # 1,2,5,6,9,10
        right_pressure = sum(sensor_data[i] for i in [2, 3, 6, 7, 10, 11]) # 3,4,7,8,11,12
        
        print(f"📈 压力统计: 总:{total_pressure:4d} 最大:{max_pressure:4d} 最小:{min_pressure:4d} 平均:{avg_pressure:5.1f}")
        print(f"   左侧:{left_pressure:4d} 右侧:{right_pressure:4d} 差值:{abs(left_pressure-right_pressure):4d}")
        print(f"   非零传感器: {sum(1 for s in sensor_data if s > 0)}/12")
        
        # 显示实时性信息
        print(f"⚡ 更新频率: {1/self.display_interval:.1f}Hz")
        
        # 显示已保存数据条数
        if self.save_data:
            print(f"💾 已保存数据: {len(self.saved_data)} 条")
        
        print(f"\n💡 按 Ctrl+C 可随时停止预测")
        print("=" * 60)
        
        sys.stdout.flush()  # 强制刷新输出缓冲区
    
    def run_realtime_prediction(self):
        """运行实时预测"""
        if not self.models_loaded:
            print("❌ 模型未加载")
            return
            
        print("🚀 启动高速实时坐姿预测")
        
        # 设置数据保存
        self.setup_data_saving()
        
        # 连接传感器
        if not self.connect_sensor():
            return
        
        print("\n🔄 开始高速实时预测...")
        print("请坐到传感器上，系统将自动预测您的坐姿")
        print("按 Ctrl+C 可随时停止\n")
        
        failed_count = 0
        max_failures = 20
        last_prediction = "normal"
        
        try:
            while True:
                # 读取传感器数据（事件驱动，来一条处理一条）
                sensor_data = self.read_sensor_data()
                
                if sensor_data is not None:
                    # 数据质量检查
                    if len(sensor_data) == 12 and all(0 <= s <= 10000 for s in sensor_data):
                        # 预测坐姿
                        prediction = self.predict_posture(sensor_data)
                        
                        if prediction:
                            # 保存数据（如果启用）
                            if self.save_data:
                                self.save_data_point(prediction, sensor_data)
                            
                            # 显示结果
                            self.display_prediction_fast(sensor_data, prediction)
                            failed_count = 0
                            last_prediction = prediction
                        else:
                            failed_count += 1
                    else:
                        failed_count += 1
                        print(f"⚠️ 数据质量异常: {sensor_data}")
                else:
                    # 没有数据时短暂休眠，避免CPU占用过高
                    time.sleep(0.001)  # 1ms
                
                # 检查失败次数
                if failed_count >= max_failures:
                    print(f"\n❌ 连续失败 {max_failures} 次，请检查传感器连接")
                    retry = input("是否继续？(y/n): ").strip().lower()
                    if retry != 'y':
                        break
                    failed_count = 0
                
        except KeyboardInterrupt:
            print("\n🛑 用户中断预测")
        except Exception as e:
            print(f"\n❌ 预测错误: {e}")
        finally:
            # 关闭连接
            if self.serial_conn and self.serial_conn.is_open:
                self.serial_conn.close()
                print("🔌 传感器连接已关闭")
            
            # 显示保存的数据统计
            if self.save_data and self.filename:
                print(f"💾 数据已保存: {self.filename}")
                print(f"   共 {len(self.saved_data)} 条数据")

def main():
    """主函数"""
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="12传感器高速实时坐姿预测系统")
    parser.add_argument("--port", default="/dev/cu.usbmodem144301", 
                       help="传感器串口地址 (默认: /dev/cu.usbmodem144301)")
    parser.add_argument("--save", action="store_true", 
                       help="保存预测数据和标签到CSV文件")
    
    args = parser.parse_args()
    
    print("🪑 12传感器高速实时坐姿预测系统")
    print("=" * 50)
    
    # 创建预测器
    predictor = FastRealtimePosturePredictor(port=args.port, save_data=args.save)
    
    # 运行实时预测
    predictor.run_realtime_prediction()

if __name__ == "__main__":
    main()