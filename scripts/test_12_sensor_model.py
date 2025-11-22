#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试12传感器SVM模型
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

def load_models():
    """加载训练好的模型"""
    print("📖 加载模型...")
    
    try:
        clf = joblib.load('models_12_sensors/svm_model.pkl')
        label_encoder = joblib.load('models_12_sensors/label_encoder.pkl')
        scaler = joblib.load('models_12_sensors/scaler.pkl')
        pca = joblib.load('models_12_sensors/pca.pkl')
        
        print("✅ 模型加载成功")
        return clf, label_encoder, scaler, pca
        
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return None, None, None, None

def test_model(clf, label_encoder, scaler, pca):
    """测试模型性能"""
    print("\n🧪 测试模型...")
    
    try:
        # 加载测试数据
        test_df = pd.read_csv('data/12_sensor_test.csv')
        print(f"✅ 测试数据加载成功: {test_df.shape}")
        
        # 提取特征和标签
        sensor_columns = [f's{i+1}' for i in range(12)]
        X_test = test_df[sensor_columns].values
        y_test = test_df['label'].values
        
        # 预处理
        X_test_scaled = scaler.transform(X_test)
        X_test_pca = pca.transform(X_test_scaled)
        
        # 预测
        y_pred_encoded = clf.predict(X_test_pca)
        y_pred = label_encoder.inverse_transform(y_pred_encoded)
        
        # 评估
        accuracy = accuracy_score(y_test, y_pred)
        print(f"\n🎯 测试准确率: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        # 分类报告
        print("\n📋 分类报告:")
        print(classification_report(y_test, y_pred))
        
        # 混淆矩阵
        print("\n🔢 混淆矩阵:")
        cm = confusion_matrix(y_test, y_pred)
        print(cm)
        
        # 显示一些预测示例
        print("\n📝 预测示例 (前10个):")
        for i in range(min(10, len(y_test))):
            actual = y_test[i]
            predicted = y_pred[i]
            correct = "✅" if actual == predicted else "❌"
            print(f"   {i+1:2d}. 实际: {actual:6s} | 预测: {predicted:6s} {correct}")
        
        return accuracy
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        return None

def predict_single_sample(sample_data, clf, label_encoder, scaler, pca):
    """预测单个样本"""
    try:
        # 确保数据是正确的形状
        if len(sample_data) != 12:
            print(f"❌ 样本数据长度错误: 期望12个值，实际{len(sample_data)}个")
            return None
        
        # 转换为numpy数组并重塑
        sample_array = np.array(sample_data).reshape(1, -1)
        
        # 预处理
        sample_scaled = scaler.transform(sample_array)
        sample_pca = pca.transform(sample_scaled)
        
        # 预测
        pred_encoded = clf.predict(sample_pca)
        prediction = label_encoder.inverse_transform(pred_encoded)
        
        return prediction[0]
        
    except Exception as e:
        print(f"❌ 单样本预测失败: {e}")
        return None

def demo_prediction(clf, label_encoder, scaler, pca):
    """演示预测功能"""
    print("\n🎮 演示预测功能...")
    
    # 从测试集中随机选择几个样本进行演示
    try:
        test_df = pd.read_csv('data/12_sensor_test.csv')
        sensor_columns = [f's{i+1}' for i in range(12)]
        
        # 随机选择3个样本
        samples = test_df.sample(n=3, random_state=42)
        
        for idx, row in samples.iterrows():
            actual_label = row['label']
            sensor_values = row[sensor_columns].values
            
            # 预测
            predicted_label = predict_single_sample(sensor_values, clf, label_encoder, scaler, pca)
            
            print(f"\n样本 {idx}:")
            print(f"   传感器值: {sensor_values.tolist()}")
            print(f"   实际标签: {actual_label}")
            print(f"   预测标签: {predicted_label}")
            print(f"   预测结果: {'✅ 正确' if actual_label == predicted_label else '❌ 错误'}")
        
    except Exception as e:
        print(f"❌ 演示失败: {e}")

def main():
    """主函数"""
    print("🚀 12传感器SVM模型测试")
    print("=" * 50)
    
    # 1. 加载模型
    clf, label_encoder, scaler, pca = load_models()
    if clf is None:
        return
    
    # 2. 测试模型
    accuracy = test_model(clf, label_encoder, scaler, pca)
    
    # 3. 演示预测
    demo_prediction(clf, label_encoder, scaler, pca)
    
    if accuracy is not None:
        print(f"\n🎉 测试完成！模型准确率: {accuracy*100:.2f}%")
    else:
        print("\n❌ 测试失败")

if __name__ == "__main__":
    main()