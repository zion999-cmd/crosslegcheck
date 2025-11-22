#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简化的12传感器数据采集脚本
连接到 /dev/cu.usbmodem142301
保存格式: label,s1,s2,...,s12
"""

import serial
import time
import csv
import os
from datetime import datetime

def connect_sensor(port='/dev/cu.usbmodem142301'):
    """连接传感器"""
    try:
        ser = serial.Serial(port, 115200, timeout=2)
        ser.reset_input_buffer()
        print(f"✅ 已连接到 {port}")
        return ser
    except Exception as e:
        print(f"❌ 连接失败: {e}")
        return None

def read_12_sensors(ser):
    """读取12个传感器数据
    支持格式: x,x,x......x; (12个压力值，以分号结尾)
    """
    try:
        if ser.in_waiting > 0:
            # 读取一行数据
            line = ser.readline().decode('utf-8').strip()
            
            # 移除末尾的分号
            if line.endswith(';'):
                line = line[:-1]
            
            # 尝试解析逗号分隔的12个数值
            if ',' in line:
                values = line.split(',')
                if len(values) == 12:
                    try:
                        sensors = [int(float(v.strip())) for v in values]
                        return sensors
                    except ValueError:
                        pass
            
            # 如果不是逗号分隔，尝试其他格式
            # 这里可以添加更多的解析逻辑
            
    except Exception as e:
        print(f"⚠️ 读取错误: {e}")
    
    return None

def display_sensor_data(sensors, sample_num, total_samples, label):
    """显示传感器实时数据"""
    # 清屏
    import os
    os.system('clear' if os.name == 'posix' else 'cls')
    
    print("🪑 12传感器实时数据采集")
    print("=" * 60)
    
    # 显示采集进度
    progress = (sample_num / total_samples) * 100
    print(f"🎯 坐姿类型: {label.upper()}")
    print(f"📊 采集进度: {sample_num}/{total_samples} ({progress:.1f}%)")
    print(f"⏱️  完成度: {'█' * int(progress//5)}{'░' * (20 - int(progress//5))}")
    
    print(f"\n📡 传感器实时数据:")
    print("-" * 60)
    
    # 显示12个传感器数据，分2行6列显示
    sensor_names = ['传感器1', '传感器2', '传感器3', '传感器4', '传感器5', '传感器6',
                   '传感器7', '传感器8', '传感器9', '传感器10', '传感器11', '传感器12']
    
    # 第一排: 传感器1-6
    row1_data = []
    for i in range(6):
        value = sensors[i]
        name = sensor_names[i]
        row1_data.append(f"{name:8s}: {value:4d}")
    print("   " + "  ".join(row1_data))
    
    # 第二排: 传感器7-12
    row2_data = []
    for i in range(6, 12):
        value = sensors[i]
        name = sensor_names[i]
        row2_data.append(f"{name:8s}: {value:4d}")
    print("   " + "  ".join(row2_data))
    
    # 统计信息
    total_pressure = sum(sensors)
    max_pressure = max(sensors)
    min_pressure = min(sensors)
    avg_pressure = total_pressure / 12
    
    print("-" * 60)
    print(f"📈 统计信息:")
    print(f"   总压力: {total_pressure:,} 克")
    print(f"   最大值: {max_pressure:,} 克")
    print(f"   最小值: {min_pressure:,} 克")
    print(f"   平均值: {avg_pressure:.1f} 克")
    print(f"   非零传感器: {sum(1 for s in sensors if s > 0)}/12")
    
    # 数据可视化（2排6列布局）
    print(f"\n📊 压力分布图:")
    print("-" * 60)
    max_bar_length = 20
    
    # 第一排: 传感器1-6
    print("   第一排:")
    for i in range(6):
        value = sensors[i]
        name = sensor_names[i]
        bar_length = int((value / max(max_pressure, 1)) * max_bar_length)
        bar = "█" * bar_length + "░" * (max_bar_length - bar_length)
        print(f"   {name:8s}: {bar} {value:4d}")
    
    print()
    # 第二排: 传感器7-12
    print("   第二排:")
    for i in range(6, 12):
        value = sensors[i]
        name = sensor_names[i]
        bar_length = int((value / max(max_pressure, 1)) * max_bar_length)
        bar = "█" * bar_length + "░" * (max_bar_length - bar_length)
        print(f"   {name:8s}: {bar} {value:4d}")
    
    print(f"\n💡 按 Ctrl+C 可随时停止采集")
    print("=" * 60)

def collect_data():
    """主采集函数"""
    print("🪑 12传感器数据采集工具")
    print("=" * 40)
    
    # 连接传感器
    ser = connect_sensor()
    if not ser:
        return
    
    # 选择坐姿类型
    print("\n请选择要采集的坐姿类型:")
    print("1. normal  - 正常坐姿")
    print("2. left    - 左腿交叉") 
    print("3. right   - 右腿交叉")
    
    label_map = {'1': 'normal', '2': 'left', '3': 'right'}
    
    while True:
        choice = input("\n请输入选择 (1/2/3): ").strip()
        if choice in label_map:
            label = label_map[choice]
            break
        print("❌ 无效选择，请重新输入")
    
    print(f"\n✅ 选择坐姿: {label}")
    
    # 采集数量
    try:
        count = int(input("采集样本数量 (默认50): ") or "50")
    except:
        count = 50
    
    print(f"\n🎯 开始采集 {count} 个 {label} 坐姿样本")
    print("请保持目标坐姿，按回车开始采集...")
    input()
    
    # 采集数据
    data = []
    collected = 0
    failed_count = 0
    max_failures = 10
    
    print("\n🔄 正在读取传感器数据...")
    
    while collected < count:
        try:
            sensors = read_12_sensors(ser)
            
            if sensors:
                # 数据验证
                if len(sensors) == 12 and all(0 <= s <= 10000 for s in sensors):
                    data.append([label] + sensors)
                    collected += 1
                    
                    # 显示实时数据和进度
                    display_sensor_data(sensors, collected, count, label)
                    
                    # 短暂延迟，避免采集过快
                    time.sleep(0.3)
                else:
                    failed_count += 1
                    print(f"⚠️ 数据质量不佳，跳过 (失败{failed_count}次)")
                    if failed_count >= max_failures:
                        print(f"❌ 连续失败{max_failures}次，请检查传感器连接")
                        retry = input("是否继续？(y/n): ").strip().lower()
                        if retry != 'y':
                            break
                        failed_count = 0
            else:
                failed_count += 1
                print(f"⚠️ 未读取到有效数据 (失败{failed_count}次)")
                if failed_count >= max_failures:
                    print(f"❌ 连续失败{max_failures}次，请检查传感器连接")
                    retry = input("是否继续？(y/n): ").strip().lower()
                    if retry != 'y':
                        break
                    failed_count = 0
            
        except KeyboardInterrupt:
            print("\n🛑 用户中断采集")
            break
        except Exception as e:
            print(f"❌ 采集错误: {e}")
            failed_count += 1
    
    # 保存数据
    if data:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"data/12_sensor_{label}_{timestamp}.csv"
        
        try:
            # 确保data目录存在
            os.makedirs('data', exist_ok=True)
            
            with open(filename, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                
                # 写入表头
                header = ['label'] + [f's{i+1}' for i in range(12)]
                writer.writerow(header)
                
                # 写入数据
                writer.writerows(data)
            
            print(f"\n✅ 数据已保存到: {filename}")
            print(f"📊 共采集 {len(data)} 个样本")
            print(f"📁 文件大小: {os.path.getsize(filename):,} 字节")
            
            # 显示数据统计
            labels = [row[0] for row in data]
            print(f"🏷️  标签分布: {label} - {len(data)} 个样本")
            
        except Exception as e:
            print(f"❌ 保存失败: {e}")
    else:
        print("📭 没有采集到有效数据")
    
    # 关闭连接
    ser.close()
    print("🔌 传感器连接已关闭")

if __name__ == "__main__":
    collect_data()