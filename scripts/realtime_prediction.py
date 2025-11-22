#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
12传感器实时坐姿预测
连接到 /dev/cu.usbmodem142301 进行实时预测
"""

import serial
import time
import joblib
import numpy as np
import os

class RealtimePosturePredictor:
    """实时坐姿预测器"""
    
    def __init__(self, port='/dev/cu.usbmodem142301'):
        """初始化预测器"""
        self.port = port
        self.serial_conn = None
        self.models_loaded = False
        
        # 加载模型
        self.load_models()
        
    def load_models(self):
        """加载训练好的模型"""
        print("📖 加载模型...")
        
        try:
            self.clf = joblib.load('models_12_sensors/svm_model.pkl')
            self.label_encoder = joblib.load('models_12_sensors/label_encoder.pkl')
            self.scaler = joblib.load('models_12_sensors/scaler.pkl')
            self.pca = joblib.load('models_12_sensors/pca.pkl')
            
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
            self.serial_conn = serial.Serial(self.port, 115200, timeout=2)
            self.serial_conn.reset_input_buffer()
            print(f"✅ 已连接到 {self.port}")
            return True
        except Exception as e:
            print(f"❌ 连接失败: {e}")
            return False
    
    def read_sensor_data(self):
        """读取12个传感器数据"""
        if not self.serial_conn or not self.serial_conn.is_open:
            return None
            
        try:
            if self.serial_conn.in_waiting > 0:
                # 读取一行数据
                line = self.serial_conn.readline().decode('utf-8').strip()
                
                # 移除末尾的分号
                if line.endswith(';'):
                    line = line[:-1]
                
                # 解析逗号分隔的12个数值
                if ',' in line:
                    values = line.split(',')
                    if len(values) == 12:
                        try:
                            sensors = [int(float(v.strip())) for v in values]
                            return sensors
                        except ValueError:
                            pass
                
        except Exception as e:
            print(f"⚠️ 读取错误: {e}")
        
        return None
    
    def predict_posture(self, sensor_data):
        """预测坐姿"""
        if not self.models_loaded or sensor_data is None:
            return None
            
        try:
            # 数据验证
            if len(sensor_data) != 12:
                return None
                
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
            print(f"❌ 预测错误: {e}")
            return None
    
    def display_prediction(self, sensor_data, prediction, confidence=None):
        """显示预测结果"""
        # 只在第一次显示时清屏，后续更新不清屏以提高实时性
        if not hasattr(self, '_display_initialized'):
            import os
            os.system('clear' if os.name == 'posix' else 'cls')
            self._display_initialized = True
        
        # 使用回车符覆盖上一行，实现实时更新
        print("\033[H", end="")  # 移动光标到顶部
        print("🪑 12传感器实时坐姿预测")
        print("=" * 60)
        
        # 显示传感器数据（2排6列）
        print("📡 传感器实时数据:")
        print("-" * 60)
        
        # 第一排: 传感器1-6
        row1_data = []
        for i in range(6):
            value = sensor_data[i]
            name = f"传感器{i+1}"
            row1_data.append(f"{name:8s}: {value:4d}")
        print("   " + "  ".join(row1_data))
        
        # 第二排: 传感器7-12
        row2_data = []
        for i in range(6, 12):
            value = sensor_data[i]
            name = f"传感器{i+1}"
            row2_data.append(f"{name:8s}: {value:4d}")
        print("   " + "  ".join(row2_data))
        
        print("-" * 60)
        
        # 显示预测结果
        print(f"🎯 预测坐姿: {prediction.upper()}")
        
        # 统计信息
        total_pressure = sum(sensor_data)
        max_pressure = max(sensor_data)
        min_pressure = min(sensor_data)
        avg_pressure = total_pressure / 12
        
        print(f"📈 压力统计:")
        print(f"   总压力: {total_pressure:,} 克")
        print(f"   最大值: {max_pressure:,} 克")
        print(f"   最小值: {min_pressure:,} 克")
        print(f"   平均值: {avg_pressure:.1f} 克")
        print(f"   非零传感器: {sum(1 for s in sensor_data if s > 0)}/12")
        
        print(f"\n💡 按 Ctrl+C 可随时停止预测")
        print("=" * 60)
    
    def run_realtime_prediction(self):
        """运行实时预测"""
        if not self.models_loaded:
            print("❌ 模型未加载")
            return
            
        print("🚀 启动实时坐姿预测")
        
        # 连接传感器
        if not self.connect_sensor():
            return
        
        print("\n🔄 开始实时预测...")
        print("请坐到传感器上，系统将自动预测您的坐姿")
        print("按 Ctrl+C 可随时停止\n")
        
        failed_count = 0
        max_failures = 10
        
        try:
            while True:
                # 读取传感器数据
                sensor_data = self.read_sensor_data()
                
                if sensor_data is not None:
                    # 数据质量检查
                    if len(sensor_data) == 12 and all(0 <= s <= 10000 for s in sensor_data):
                        # 预测坐姿
                        prediction = self.predict_posture(sensor_data)
                        
                        if prediction:
                            # 显示结果
                            self.display_prediction(sensor_data, prediction)
                            failed_count = 0
                        else:
                            print("⚠️ 预测失败")
                            failed_count += 1
                    else:
                        print("⚠️ 数据质量不佳")
                        failed_count += 1
                else:
                    print("⚠️ 未读取到有效数据")
                    failed_count += 1
                
                # 检查失败次数
                if failed_count >= max_failures:
                    print(f"❌ 连续失败 {max_failures} 次，请检查传感器连接")
                    retry = input("是否继续？(y/n): ").strip().lower()
                    if retry != 'y':
                        break
                    failed_count = 0
                
                # 减少延迟，提高实时性
                time.sleep(0.05)
                
        except KeyboardInterrupt:
            print("\n🛑 用户中断预测")
        except Exception as e:
            print(f"❌ 预测错误: {e}")
        finally:
            # 关闭连接
            if self.serial_conn and self.serial_conn.is_open:
                self.serial_conn.close()
                print("🔌 传感器连接已关闭")

def main():
    """主函数"""
    print("🪑 12传感器实时坐姿预测系统")
    print("=" * 50)
    
    # 创建预测器
    predictor = RealtimePosturePredictor()
    
    # 运行实时预测
    predictor.run_realtime_prediction()

if __name__ == "__main__":
    main()