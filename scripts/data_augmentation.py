#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
12传感器数据增强
通过真实数据变换扩展数据集，提高模型泛化能力
"""

import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler
import joblib

class SensorDataAugmenter:
    """传感器数据增强器"""
    
    def __init__(self):
        self.augmentation_methods = [
            'add_noise',
            'scale_amplitude', 
            'time_shift',
            'sensor_dropout',
            'interpolate',
            'mirror_horizontal'
        ]
    
    def load_data(self, filepath):
        """加载数据"""
        try:
            df = pd.read_csv(filepath)
            print(f"✅ 加载数据: {df.shape}")
            return df
        except Exception as e:
            print(f"❌ 加载失败: {e}")
            return None
    
    def add_noise(self, data, noise_factor=0.05):
        """添加高斯噪声"""
        noise = np.random.normal(0, noise_factor * np.std(data), data.shape)
        return np.clip(data + noise, 0, 10000).astype(int)
    
    def scale_amplitude(self, data, scale_range=(0.9, 1.1)):
        """幅度缩放"""
        scale = np.random.uniform(scale_range[0], scale_range[1])
        return np.clip(data * scale, 0, 10000).astype(int)
    
    def time_shift(self, data, max_shift=2):
        """时间平移 - 对于传感器数据，模拟小幅的时间延迟"""
        shifted_data = data.copy()
        sensor_columns = [f's{i+1}' for i in range(12)]
        
        # 随机选择1-3个传感器进行小幅平移
        num_shifts = np.random.randint(1, min(4, len(sensor_columns)))
        sensors_to_shift = np.random.choice(sensor_columns, num_shifts, replace=False)
        
        for sensor in sensors_to_shift:
            shift = np.random.uniform(-max_shift, max_shift)
            shifted_data[sensor] = np.clip(data[sensor] + shift, 0, 10000)
        
        # 只转换传感器列为整数
        for sensor in sensor_columns:
            if sensor in shifted_data.columns:
                shifted_data[sensor] = shifted_data[sensor].astype(int)
        
        return shifted_data
    
    def sensor_dropout(self, data, dropout_prob=0.1):
        """传感器缺失模拟"""
        dropout_data = data.copy()
        sensor_columns = [f's{i+1}' for i in range(12)]
        
        for sensor in sensor_columns:
            if np.random.random() < dropout_prob:
                dropout_data[sensor] = 0
        
        return dropout_data
    
    def interpolate_between_sensors(self, data, prob=0.3):
        """传感器间插值"""
        interpolated_data = data.copy()
        sensor_columns = [f's{i+1}' for i in range(12)]
        
        if np.random.random() < prob:
            # 随机选择相邻传感器对进行插值
            for i in range(0, len(sensor_columns)-1, 2):
                if np.random.random() < 0.5:
                    s1, s2 = sensor_columns[i], sensor_columns[i+1]
                    avg = (data[s1] + data[s2]) / 2
                    weight = np.random.uniform(0.7, 1.0)
                    interpolated_data[s1] = int(weight * data[s1] + (1-weight) * avg)
                    interpolated_data[s2] = int(weight * data[s2] + (1-weight) * avg)
        
        # 确保传感器数据在有效范围内
        for sensor in sensor_columns:
            if sensor in interpolated_data.columns:
                interpolated_data[sensor] = np.clip(interpolated_data[sensor], 0, 10000).astype(int)
        
        return interpolated_data
    
    def mirror_horizontal(self, data):
        """水平镜像 - 交换左右传感器"""
        mirrored_data = data.copy()
        
        # 定义左右传感器对应关系
        left_sensors = ['s1', 's2', 's3', 's4', 's5', 's6']
        right_sensors = ['s7', 's8', 's9', 's10', 's11', 's12']
        
        # 交换左右传感器数据
        for left, right in zip(left_sensors, right_sensors):
            mirrored_data[left], mirrored_data[right] = data[right], data[left]
        
        # 对于left和right标签进行镜像
        if 'label' in data and isinstance(data, pd.Series):
            if data['label'] == 'left':
                mirrored_data['label'] = 'right'
            elif data['label'] == 'right':
                mirrored_data['label'] = 'left'
        
        return mirrored_data
    
    def augment_single_row(self, row, method=None):
        """对单行数据进行增强"""
        if method is None:
            method = np.random.choice(self.augmentation_methods)
        
        # 提取传感器数据
        sensor_columns = [f's{i+1}' for i in range(12)]
        sensor_data = np.array([row[sensor] for sensor in sensor_columns])
        
        if method == 'add_noise':
            augmented = self.add_noise(sensor_data)
        elif method == 'scale_amplitude':
            augmented = self.scale_amplitude(sensor_data)
        elif method == 'time_shift':
            augmented = sensor_data.copy()
            # 随机选择1-3个传感器进行小幅平移
            num_shifts = np.random.randint(1, min(4, len(sensor_columns)))
            sensors_to_shift = np.random.choice(len(sensor_columns), num_shifts, replace=False)
            for idx in sensors_to_shift:
                shift = np.random.uniform(-2, 2)
                augmented[idx] = np.clip(augmented[idx] + shift, 0, 10000)
        elif method == 'sensor_dropout':
            augmented = sensor_data.copy()
            for i in range(len(sensor_columns)):
                if np.random.random() < 0.1:
                    augmented[i] = 0
        elif method == 'interpolate':
            augmented = sensor_data.copy()
            if np.random.random() < 0.3:
                for i in range(0, len(sensor_columns)-1, 2):
                    if np.random.random() < 0.5:
                        avg = (augmented[i] + augmented[i+1]) / 2
                        weight = np.random.uniform(0.7, 1.0)
                        augmented[i] = int(weight * augmented[i] + (1-weight) * avg)
                        augmented[i+1] = int(weight * augmented[i+1] + (1-weight) * avg)
            augmented = np.clip(augmented, 0, 10000).astype(int)
        elif method == 'mirror_horizontal':
            # 水平镜像：交换左右传感器
            augmented = sensor_data.copy()
            augmented[:6], augmented[6:] = sensor_data[6:], sensor_data[:6]
            # 更新标签
            new_row = row.copy()
            for i, sensor in enumerate(sensor_columns):
                new_row[sensor] = augmented[i]
            if 'label' in new_row and new_row['label'] == 'left':
                new_row['label'] = 'right'
            elif 'label' in new_row and new_row['label'] == 'right':
                new_row['label'] = 'left'
            return new_row
        else:
            return row
        
        # 更新传感器数据
        new_row = row.copy()
        for i, sensor in enumerate(sensor_columns):
            new_row[sensor] = int(augmented[i])
        
        return new_row
    
    def augment_dataset(self, df, augment_factor=2, save_path=None):
        """增强整个数据集"""
        print(f"🔄 开始数据增强，增强倍数: {augment_factor}x")
        print(f"原始数据: {df.shape}")
        
        augmented_data = []
        
        # 保留原始数据
        augmented_data.append(df)
        
        # 生成增强数据
        for i in range(augment_factor):
            print(f"生成第 {i+1}/{augment_factor} 批增强数据...")
            
            augmented_batch = df.copy()
            for idx, row in df.iterrows():
                augmented_row = self.augment_single_row(row)
                augmented_batch.iloc[idx] = augmented_row
            
            augmented_data.append(augmented_batch)
        
        # 合并所有数据
        final_df = pd.concat(augmented_data, ignore_index=True)
        
        print(f"✅ 增强完成: {final_df.shape}")
        print(f"数据分布:")
        print(final_df['label'].value_counts())
        
        # 保存数据
        if save_path:
            final_df.to_csv(save_path, index=False)
            print(f"💾 已保存到: {save_path}")
        
        return final_df
    
    def analyze_augmentation_quality(self, original_df, augmented_df):
        """分析增强数据质量"""
        print("\n📊 数据增强质量分析")
        print("=" * 50)
        
        # 统计分析
        sensor_columns = [f's{i+1}' for i in range(12)]
        
        print("原始数据统计:")
        original_stats = original_df[sensor_columns].describe()
        print(original_stats.loc[['mean', 'std', 'min', 'max']])
        
        print("\n增强数据统计:")
        augmented_stats = augmented_df[sensor_columns].describe()
        print(augmented_stats.loc[['mean', 'std', 'min', 'max']])
        
        # 检查数据分布变化
        print(f"\n📈 数据分布变化:")
        for col in sensor_columns:
            orig_mean = original_stats.loc['mean', col]
            aug_mean = augmented_stats.loc['mean', col]
            change = abs(aug_mean - orig_mean) / orig_mean * 100
            print(f"   {col}: {change:.2f}%")
        
        print(f"\n🎯 标签分布对比:")
        print("原始:", original_df['label'].value_counts().to_dict())
        print("增强:", augmented_df['label'].value_counts().to_dict())

def main():
    """主函数"""
    print("🔧 12传感器数据增强")
    print("=" * 50)
    
    # 创建增强器
    augmenter = SensorDataAugmenter()
    
    # 加载原始数据
    train_df = augmenter.load_data('data/12_sensor_dataset.csv')
    if train_df is None:
        return
    
    # 执行数据增强
    augmented_df = augmenter.augment_dataset(
        train_df, 
        augment_factor=2,  # 生成2倍增强数据
        save_path='data/12_sensor_dataset_augmented.csv'
    )
    
    # 质量分析
    augmenter.analyze_augmentation_quality(train_df, augmented_df)
    
    print(f"\n🎉 数据增强完成！")
    print(f"💾 增强数据已保存到: data/12_sensor_dataset_augmented.csv")
    print(f"📊 可以用增强数据重新训练模型以提高泛化能力")

if __name__ == "__main__":
    main()