#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
导出12传感器坐姿预测模型参数到STM32 C代码
"""

import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def export_model_to_c():
    """导出模型参数到C代码"""
    
    print("🔄 加载模型...")
    
    # 加载模型
    scaler = joblib.load('models_12_sensors/scaler.pkl')
    pca = joblib.load('models_12_sensors/pca.pkl')
    clf = joblib.load('models_12_sensors/svm_model.pkl')
    label_encoder = joblib.load('models_12_sensors/label_encoder.pkl')
    
    print("✅ 模型加载成功")
    
    # 创建C代码文件
    c_code = []
    c_code.append("/*")
    c_code.append(" * 12传感器坐姿预测模型参数")
    c_code.append(" * 自动生成 - 请勿手动修改")
    c_code.append(" */")
    c_code.append("")
    c_code.append('#include "posture_model.h"')
    c_code.append("")
    c_code.append("// ==================== 标准化参数 ====================")
    c_code.append("// StandardScaler: mean_ 和 scale_ 参数")
    c_code.append(f"const float scaler_mean[{len(scaler.mean_)}] = {{")
    c_code.append(", ".join([f"{x:.8f}f" for x in scaler.mean_]))
    c_code.append("};")
    c_code.append("")
    c_code.append(f"const float scaler_scale[{len(scaler.scale_)}] = {{")
    c_code.append(", ".join([f"{x:.8f}f" for x in scaler.scale_]))
    c_code.append("};")
    c_code.append("")
    
    # PCA参数
    c_code.append("// ==================== PCA参数 ====================")
    c_code.append("// PCA: components_ (主成分矩阵)")
    c_code.append(f"const float pca_components[{pca.components_.shape[0]}][{pca.components_.shape[1]}] = {{")
    for i, component in enumerate(pca.components_):
        c_code.append("    {" + ", ".join([f"{x:.8f}f" for x in component]) + "}" + ("," if i < len(pca.components_) - 1 else ""))
    c_code.append("};")
    c_code.append("")
    
    c_code.append(f"const float pca_mean[{len(pca.mean_)}] = {{")
    c_code.append(", ".join([f"{x:.8f}f" for x in pca.mean_]))
    c_code.append("};")
    c_code.append("")
    
    # SVM参数
    c_code.append("// ==================== SVM参数 ====================")
    c_code.append("// SVM: 支持向量")
    c_code.append(f"const float svm_support_vectors[{len(clf.support_vectors_)}][{len(clf.support_vectors_[0])}] = {{")
    for i, sv in enumerate(clf.support_vectors_):
        c_code.append("    {" + ", ".join([f"{x:.8f}f" for x in sv]) + "}" + ("," if i < len(clf.support_vectors_) - 1 else ""))
    c_code.append("};")
    c_code.append("")
    
    c_code.append("// SVM: 对偶系数")
    c_code.append(f"const float svm_dual_coef[{len(clf.dual_coef_)}][{len(clf.dual_coef_[0])}] = {{")
    for i, coef in enumerate(clf.dual_coef_):
        c_code.append("    {" + ", ".join([f"{x:.8f}f" for x in coef]) + "}" + ("," if i < len(clf.dual_coef_) - 1 else ""))
    c_code.append("};")
    c_code.append("")
    
    c_code.append("// SVM: 偏置项")
    c_code.append(f"const float svm_intercept[{len(clf.intercept_)}] = {{")
    c_code.append(", ".join([f"{x:.8f}f" for x in clf.intercept_]))
    c_code.append("};")
    c_code.append("")
    
    # 标签编码
    c_code.append("// ==================== 标签编码 ====================")
    c_code.append("// 坐姿标签映射")
    c_code.append("const char* posture_labels[] = {")
    for label in label_encoder.classes_:
        c_code.append(f'    "{label}",')
    c_code.append("};")
    c_code.append("")
    c_code.append(f"const int num_posture_classes = {len(label_encoder.classes_)};")
    c_code.append("")
    
    # 模型维度信息
    c_code.append("// ==================== 模型维度信息 ====================")
    c_code.append(f"const int num_sensors = {len(scaler.mean_)};")
    c_code.append(f"const int num_pca_components = {pca.n_components_};")
    c_code.append(f"const int num_support_vectors = {len(clf.support_vectors_)};")
    c_code.append("")
    
    # 保存C代码
    c_content = "\n".join(c_code)
    
    with open('cubeide/Core/Src/posture_model.c', 'w') as f:
        f.write(c_content)
    
    print("✅ 模型参数已导出到 cubeide/Core/Src/posture_model.c")
    
    # 创建头文件
    h_code = []
    h_code.append("/*")
    h_code.append(" * 12传感器坐姿预测模型头文件")
    h_code.append(" * 自动生成 - 请勿手动修改")
    h_code.append(" */")
    h_code.append("")
    h_code.append("#ifndef __POSTURE_MODEL_H")
    h_code.append("#define __POSTURE_MODEL_H")
    h_code.append("")
    h_code.append("#include <stdint.h>")
    h_code.append("")
    h_code.append("// ==================== 外部变量声明 ====================")
    h_code.append("")
    h_code.append("// 标准化参数")
    h_code.append("extern const float scaler_mean[12];")
    h_code.append("extern const float scaler_scale[12];")
    h_code.append("")
    h_code.append("// PCA参数")
    h_code.append("extern const float pca_components[8][12];")
    h_code.append("extern const float pca_mean[12];")
    h_code.append("")
    h_code.append("// SVM参数")
    h_code.append("extern const float svm_support_vectors[33][8];")
    h_code.append("extern const float svm_dual_coef[4][33];")
    h_code.append("extern const float svm_intercept[4];")
    h_code.append("")
    h_code.append("// 标签编码")
    h_code.append("extern const char* posture_labels[];")
    h_code.append("extern const int num_posture_classes;")
    h_code.append("")
    h_code.append("// 模型维度信息")
    h_code.append("extern const int num_sensors;")
    h_code.append("extern const int num_pca_components;")
    h_code.append("extern const int num_support_vectors;")
    h_code.append("")
    h_code.append("// ==================== 函数声明 ====================")
    h_code.append("")
    h_code.append("/**")
    h_code.append(" * @brief 预测坐姿")
    h_code.append(" * @param sensor_data 12个传感器数据数组")
    h_code.append(" * @return 预测的坐姿标签索引")
    h_code.append(" */")
    h_code.append("int predict_posture(const float sensor_data[12]);")
    h_code.append("")
    h_code.append("/**")
    h_code.append(" * @brief 获取坐姿标签字符串")
    h_code.append(" * @param label_index 标签索引")
    h_code.append(" * @return 坐姿标签字符串")
    h_code.append(" */")
    h_code.append("const char* get_posture_label(int label_index);")
    h_code.append("")
    h_code.append("#endif // __POSTURE_MODEL_H")
    
    with open('cubeide/Core/Inc/posture_model.h', 'w') as f:
        f.write("\n".join(h_code))
    
    print("✅ 头文件已创建到 cubeide/Core/Inc/posture_model.h")
    
    # 打印模型信息
    print("\n📊 模型信息:")
    print(f"   传感器数量: {len(scaler.mean_)}")
    print(f"   PCA主成分数: {pca.n_components_}")
    print(f"   SVM支持向量数: {len(clf.support_vectors_)}")
    print(f"   坐姿类别数: {len(label_encoder.classes_)}")
    print(f"   坐姿标签: {list(label_encoder.classes_)}")
    
    return c_content, "\n".join(h_code)

if __name__ == "__main__":
    export_model_to_c()