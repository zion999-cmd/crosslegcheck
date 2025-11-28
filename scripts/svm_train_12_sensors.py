import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn import svm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib  # 用于保存模型
# import matplotlib.pyplot as plt
# import seaborn as sns

def load_and_validate_data():
    """加载并验证数据"""
    print("📖 加载数据集...")
    
    try:
        # 使用pandas读取数据，自动处理表头
        train_df = pd.read_csv('data/12_sensor_dataset.csv')
        test_df = pd.read_csv('data/12_sensor_test.csv')
        
        print(f"✅ 训练集加载成功: {train_df.shape}")
        print(f"✅ 测试集加载成功: {test_df.shape}")
        
        # 检查数据结构
        print("\n📋 数据结构检查:")
        print(f"训练集列名: {list(train_df.columns)}")
        print(f"测试集列名: {list(test_df.columns)}")
        
        # 检查缺失值
        print(f"\n🔍 缺失值检查:")
        print(f"训练集缺失值: {train_df.isnull().sum().sum()}")
        print(f"测试集缺失值: {test_df.isnull().sum().sum()}")
        
        # 检查标签分布
        print(f"\n📊 标签分布:")
        print("训练集:")
        print(train_df['label'].value_counts())
        print("测试集:")
        print(test_df['label'].value_counts())
        
        return train_df, test_df
        
    except Exception as e:
        print(f"❌ 数据加载失败: {e}")
        return None, None

def preprocess_data(train_df, test_df):
    """预处理数据"""
    print("\n🔄 数据预处理...")
    
    # 提取特征和标签
    sensor_columns = [f's{i+1}' for i in range(12)]
    
    X_train = train_df[sensor_columns].values
    y_train = train_df['label'].values
    
    X_test = test_df[sensor_columns].values
    y_test = test_df['label'].values
    
    print(f"✅ 特征提取完成: 训练集 {X_train.shape}, 测试集 {X_test.shape}")
    
    # 标签编码
    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train)
    y_test_encoded = label_encoder.transform(y_test)
    
    print(f"✅ 标签编码: {dict(zip(label_encoder.classes_, range(len(label_encoder.classes_))))}")
    
    # 数据标准化
    print("📏 数据标准化...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"✅ 标准化完成: 均值={X_train_scaled.mean():.4f}, 标准差={X_train_scaled.std():.4f}")
    
    return X_train_scaled, X_test_scaled, y_train_encoded, y_test_encoded, label_encoder, scaler

def apply_pca(X_train, X_test, n_components=6):
    """应用PCA降维"""
    print(f"\n🎯 PCA降维到 {n_components} 维...")
    
    pca = PCA(n_components=n_components)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)
    
    print(f"✅ PCA降维完成:")
    print(f"   解释方差比: {pca.explained_variance_ratio_}")
    print(f"   累计解释方差: {pca.explained_variance_ratio_.sum():.4f}")
    print(f"   降维后形状: 训练集 {X_train_pca.shape}, 测试集 {X_test_pca.shape}")
    
    return X_train_pca, X_test_pca, pca

def train_svm_model(X_train, y_train):
    """训练SVM模型"""
    print("\n🤖 训练SVM模型...")
    
    # 创建SVM分类器
    clf = svm.SVC(kernel='linear', C=1.0, gamma=0.01, random_state=42)
    # clf = svm.SVC(kernel='rbf', C=1.0, gamma=0.01, random_state=42)
    
    # 训练模型
    clf.fit(X_train, y_train)
    
    print("✅ SVM模型训练完成")
    print(f"   核函数: {clf.kernel}")
    print(f"   C参数: {clf.C}")
    print(f"   gamma参数: {clf.gamma}")
    
    return clf

def evaluate_model(clf, X_test, y_test, label_encoder):
    """评估模型性能"""
    print("\n📈 模型评估...")
    
    # 预测
    y_pred = clf.predict(X_test)
    
    # 计算准确率
    accuracy = accuracy_score(y_test, y_pred)
    print(f"🎯 准确率: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # 分类报告
    print("\n📋 分类报告:")
    target_names = label_encoder.classes_
    print(classification_report(y_test, y_pred, target_names=target_names))
    
    # 混淆矩阵
    print("\n🔢 混淆矩阵:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    # 混淆矩阵可视化（可选）
    print("💡 如需可视化混淆矩阵，请安装: pip install matplotlib seaborn")
    
    return accuracy, cm

def save_models(clf, label_encoder, scaler, pca):
    """保存所有模型组件"""
    print("\n💾 保存模型...")
    
    try:
        # 确保目录存在
        import os
        os.makedirs('models_12_sensors', exist_ok=True)
        os.makedirs('results', exist_ok=True)
        
        # 保存模型
        joblib.dump(clf, 'models_12_sensors/svm_model.pkl')
        joblib.dump(label_encoder, 'models_12_sensors/label_encoder.pkl')
        joblib.dump(scaler, 'models_12_sensors/scaler.pkl')
        joblib.dump(pca, 'models_12_sensors/pca.pkl')
        
        print("✅ 模型保存完成:")
        print("   - models_12_sensors/svm_model.pkl (SVM模型)")
        print("   - models_12_sensors/label_encoder.pkl (标签编码器)")
        print("   - models_12_sensors/scaler.pkl (标准化器)")
        print("   - models_12_sensors/pca.pkl (PCA降维器)")
        
    except Exception as e:
        print(f"❌ 模型保存失败: {e}")

def main():
    """主函数"""
    print("🚀 12传感器SVM模型训练")
    print("=" * 50)
    
    # 1. 加载数据
    train_df, test_df = load_and_validate_data()
    if train_df is None:
        return
    
    # 2. 预处理数据
    X_train_scaled, X_test_scaled, y_train, y_test, label_encoder, scaler = preprocess_data(train_df, test_df)
    
    # 3. PCA降维
    X_train_pca, X_test_pca, pca = apply_pca(X_train_scaled, X_test_scaled, n_components=6)
    
    # 4. 训练SVM模型
    clf = train_svm_model(X_train_pca, y_train)
    
    # 5. 评估模型
    accuracy, cm = evaluate_model(clf, X_test_pca, y_test, label_encoder)
    
    # 6. 保存模型
    save_models(clf, label_encoder, scaler, pca)
    
    print(f"\n🎉 训练完成！模型准确率: {accuracy*100:.2f}%")
    print("📁 模型文件已保存到 models_12_sensors/ 目录")

if __name__ == "__main__":
    main()