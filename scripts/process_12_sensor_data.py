#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
处理12传感器数据集
合并3种坐姿数据，随机分割为训练集和测试集
"""

import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split


testSet = 200    # 每个标签测试集数量

def process_sensor_data():
    """处理传感器数据"""
    print("🔄 开始处理12传感器数据集...")
    
    # 检查文件是否存在
    required_files = [
        'data/12_sensor_normal.csv',
        'data/12_sensor_left.csv', 
        'data/12_sensor_right.csv'
    ]
    
    for file in required_files:
        if not os.path.exists(file):
            print(f"❌ 文件不存在: {file}")
            return False
    
    # 读取数据
    print("📖 读取数据文件...")
    try:
        df_normal = pd.read_csv('data/12_sensor_normal.csv')
        df_left = pd.read_csv('data/12_sensor_left.csv')
        df_right = pd.read_csv('data/12_sensor_right.csv')
        
        print(f"   normal: {len(df_normal)} 条")
        print(f"   left: {len(df_left)} 条")
        print(f"   right: {len(df_right)} 条")
        
    except Exception as e:
        print(f"❌ 读取数据失败: {e}")
        return False
    
    # 合并数据
    print("🔗 合并数据...")
    df_all = pd.concat([df_normal, df_left, df_right], ignore_index=True)
    print(f"✅ 合并后总数据量: {len(df_all)} 条")
    
    # 显示标签分布
    label_counts = df_all['label'].value_counts()
    print("📊 标签分布:")
    for label, count in label_counts.items():
        print(f"   {label}: {count} 条")
    
    # 按标签分组，每个标签取1000条作为测试集
    print("\n🎲 分割训练集和测试集...")
    test_data = []
    train_data = []
    
    for label in ['normal', 'left', 'right']:
        print(f"   处理 {label} 数据...")
        label_data = df_all[df_all['label'] == label]
        
        # 随机打乱
        label_data_shuffled = label_data.sample(frac=1, random_state=42).reset_index(drop=True)
        
        # 取前3000条作为测试集，其余作为训练集
        test_subset = label_data_shuffled.head(testSet)
        train_subset = label_data_shuffled.tail(len(label_data_shuffled) - testSet)
        
        test_data.append(test_subset)
        train_data.append(train_subset)
        
        print(f"     测试集: {len(test_subset)} 条")
        print(f"     训练集: {len(train_subset)} 条")
    
    # 合并训练集和测试集
    df_test = pd.concat(test_data, ignore_index=True)
    df_train = pd.concat(train_data, ignore_index=True)
    
    # 随机打乱最终数据集
    df_test = df_test.sample(frac=1, random_state=42).reset_index(drop=True)
    df_train = df_train.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"\n📈 最终数据集:")
    print(f"   训练集: {len(df_train)} 条")
    print(f"   测试集: {len(df_test)} 条")
    
    # 显示最终分布
    print("\n📊 训练集标签分布:")
    train_counts = df_train['label'].value_counts()
    for label, count in train_counts.items():
        print(f"   {label}: {count} 条")
    
    print("\n📊 测试集标签分布:")
    test_counts = df_test['label'].value_counts()
    for label, count in test_counts.items():
        print(f"   {label}: {count} 条")
    
    # 保存数据
    print("\n💾 保存数据集...")
    try:
        # 确保data目录存在
        os.makedirs('data', exist_ok=True)
        
        # 保存训练集
        df_train.to_csv('data/12_sensor_dataset.csv', index=False)
        print(f"✅ 训练集已保存: data/12_sensor_dataset.csv ({len(df_train)} 条)")
        
        # 保存测试集
        df_test.to_csv('data/12_sensor_test.csv', index=False)
        print(f"✅ 测试集已保存: data/12_sensor_test.csv ({len(df_test)} 条)")
        
        # 显示文件大小
        train_size = os.path.getsize('data/12_sensor_dataset.csv')
        test_size = os.path.getsize('data/12_sensor_test.csv')
        
        print(f"\n📁 文件信息:")
        print(f"   训练集文件大小: {train_size:,} 字节")
        print(f"   测试集文件大小: {test_size:,} 字节")
        print(f"   总计: {train_size + test_size:,} 字节")
        
        return True
        
    except Exception as e:
        print(f"❌ 保存失败: {e}")
        return False

def analyze_data_quality():
    """分析数据质量"""
    print("\n🔍 分析数据质量...")
    
    try:
        # 读取处理后的数据
        df_train = pd.read_csv('data/12_sensor_dataset.csv')
        df_test = pd.read_csv('data/12_sensor_test.csv')
        
        # 检查数据完整性
        print("📋 数据完整性检查:")
        print(f"   训练集缺失值: {df_train.isnull().sum().sum()}")
        print(f"   测试集缺失值: {df_test.isnull().sum().sum()}")
        
        # 检查传感器数据范围
        sensor_columns = [f's{i+1}' for i in range(12)]
        
        print("\n📊 传感器数据统计 (训练集):")
        train_stats = df_train[sensor_columns].describe()
        print(train_stats)
        
        print("\n📊 传感器数据统计 (测试集):")
        test_stats = df_test[sensor_columns].describe()
        print(test_stats)
        
        # 检查是否有异常值
        print("\n⚠️  异常值检查:")
        for col in sensor_columns:
            train_outliers = (df_train[col] < 0) | (df_train[col] > 10000)
            test_outliers = (df_test[col] < 0) | (df_test[col] > 10000)
            
            if train_outliers.any():
                print(f"   {col} 训练集异常值: {train_outliers.sum()} 个")
            if test_outliers.any():
                print(f"   {col} 测试集异常值: {test_outliers.sum()} 个")
        
        if not train_outliers.any() and not test_outliers.any():
            print("   ✅ 未发现异常值")
            
    except Exception as e:
        print(f"❌ 数据质量分析失败: {e}")

def main():
    """主函数"""
    print("🚀 12传感器数据处理工具")
    print("=" * 50)
    
    # 处理数据
    if process_sensor_data():
        # 分析数据质量
        analyze_data_quality()
        
        print("\n🎉 数据处理完成！")
        print("📁 生成的文件:")
        print("   - data/12_sensor_dataset.csv (训练集)")
        print("   - data/12_sensor_test.csv (测试集)")
        print("\n💡 下一步可以使用这些文件进行模型训练")
    else:
        print("\n❌ 数据处理失败")

if __name__ == "__main__":
    main()