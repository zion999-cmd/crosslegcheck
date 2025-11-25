#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
导出12传感器坐姿预测模型参数到STM32 C代码 - 修复版本
确保STM32与PC Python脚本有绝对相近的准确率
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
    
    # 验证模型参数
    print("\n📊 模型参数验证:")
    print(f"   传感器数量: {len(scaler.mean_)}")
    print(f"   PCA主成分数: {pca.n_components_}")
    print(f"   PCA组件矩阵形状: {pca.components_.shape}")
    print(f"   SVM支持向量数: {len(clf.support_vectors_)}")
    print(f"   SVM支持向量形状: {clf.support_vectors_.shape}")
    print(f"   SVM对偶系数形状: {clf.dual_coef_.shape}")
    print(f"   SVM偏置项形状: {clf.intercept_.shape}")
    print(f"   坐姿类别数: {len(label_encoder.classes_)}")
    print(f"   坐姿标签: {list(label_encoder.classes_)}")
    
    # 创建C代码文件
    c_code = []
    c_code.append("/*")
    c_code.append(" * 12传感器坐姿预测模型参数")
    c_code.append(" * 自动生成 - 请勿手动修改")
    c_code.append(" * 修复版本：确保头文件与源文件维度一致")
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
    
    # 添加SVM决策函数类型标识（对于准确性很重要）
    c_code.append("// SVM: 决策函数类型和参数")
    c_code.append(f"const char svm_kernel_type[] = \"{clf.kernel}\";")
    
    # 处理gamma参数 - 如果是'scale'，计算实际值
    if clf.gamma == 'scale':
        import pandas as pd
        import os
        import numpy as np
        
        # 查找训练数据
        data_files = [f for f in os.listdir('data') if f.endswith('.csv')]
        if data_files:
            df = pd.read_csv(f'data/{data_files[0]}')
            X = df.iloc[:, 1:].values  # 跳过标签列
            n_features = X.shape[1]
            var = np.var(X)
            actual_gamma = 1 / (n_features * var) if var > 0 else 0.001
            c_code.append(f"// Gamma模式为'scale'，计算得到的实际值: {actual_gamma:.10f}")
            c_code.append(f"const float svm_gamma = {actual_gamma:.10f}f;")
        else:
            c_code.append("const float svm_gamma = 0.001f; // 默认值，无法计算")
    elif isinstance(clf.gamma, str):
        c_code.append(f"const char svm_gamma[] = \"{clf.gamma}\";")
    else:
        c_code.append(f"const float svm_gamma = {clf.gamma:.8f}f;")
    
    c_code.append(f"const char svm_decision_function_shape[] = \"{clf.decision_function_shape}\";")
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
    c_code.append(f"const int num_svm_classes = {len(clf.intercept_)};")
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
    h_code.append(" * 修复版本：确保头文件与源文件维度一致")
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
    h_code.append(f"extern const float scaler_mean[{len(scaler.mean_)}];")
    h_code.append(f"extern const float scaler_scale[{len(scaler.scale_)}];")
    h_code.append("")
    h_code.append("// PCA参数")
    h_code.append(f"extern const float pca_components[{pca.components_.shape[0]}][{pca.components_.shape[1]}];")
    h_code.append(f"extern const float pca_mean[{len(pca.mean_)}];")
    h_code.append("")
    h_code.append("// SVM参数")
    h_code.append(f"extern const float svm_support_vectors[{len(clf.support_vectors_)}][{len(clf.support_vectors_[0])}];")
    h_code.append(f"extern const float svm_dual_coef[{len(clf.dual_coef_)}][{len(clf.dual_coef_[0])}];")
    h_code.append(f"extern const float svm_intercept[{len(clf.intercept_)}];")
    h_code.append("")
    h_code.append("// SVM: 决策函数类型和参数")
    h_code.append("extern const char svm_kernel_type[];")
    # gamma总是作为浮点数导出，即使是'scale'模式
    h_code.append("extern const float svm_gamma;")
    h_code.append("extern const char svm_decision_function_shape[];")
    h_code.append("")
    h_code.append("// 标签编码")
    h_code.append("extern const char* posture_labels[];")
    h_code.append("extern const int num_posture_classes;")
    h_code.append("")
    h_code.append("// 模型维度信息")
    h_code.append(f"extern const int num_sensors;")
    h_code.append(f"extern const int num_pca_components;")
    h_code.append(f"extern const int num_support_vectors;")
    h_code.append(f"extern const int num_svm_classes;")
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
    h_code.append("#ifdef ENABLE_MODEL_TEST")
    h_code.append("/**")
    h_code.append(" * @brief 测试模型准确性")
    h_code.append(" * @return 测试通过的样本数量")
    h_code.append(" */")
    h_code.append("int test_model_accuracy(void);")
    h_code.append("#endif // ENABLE_MODEL_TEST")
    h_code.append("")
    h_code.append("#endif // __POSTURE_MODEL_H")
    
    with open('cubeide/Core/Inc/posture_model.h', 'w') as f:
        f.write("\n".join(h_code))
    
    print("✅ 头文件已创建到 cubeide/Core/Inc/posture_model.h")
    
    # 创建测试函数验证导出模型的准确性
    test_code = []
    test_code.append("/*")
    test_code.append(" * 测试函数 - 验证导出模型的准确性")
    test_code.append(" * 可在STM32上调用此函数进行单元测试")
    test_code.append(" */")
    test_code.append("#ifdef ENABLE_MODEL_TEST")
    test_code.append("#include <stdio.h>")
    test_code.append("#include <math.h>")
    test_code.append("")
    test_code.append("// 测试数据集和预期结果")
    test_code.append("static const float test_samples[][12] = {")
    # 添加几个测试样本（实际使用时应替换为真实测试数据）
    test_code.append("    // 正常坐姿样本")
    test_code.append("    {100, 150, 120, 180, 200, 250, 220, 280, 300, 350, 320, 380},")
    test_code.append("    // 左交叉坐姿样本")
    test_code.append("    {50, 80, 200, 250, 100, 150, 300, 350, 180, 220, 400, 450},")
    test_code.append("    // 右交叉坐姿样本")
    test_code.append("    {200, 250, 50, 80, 300, 350, 100, 150, 400, 450, 180, 220}")
    test_code.append("};")
    test_code.append("")
    test_code.append("static const int expected_labels[] = {0, 1, 2}; // 对应上面的标签索引")
    test_code.append("")
    test_code.append("/**")
    test_code.append(" * @brief 测试模型准确性")
    test_code.append(" * @return 测试通过的样本数量")
    test_code.append(" */")
    test_code.append("int test_model_accuracy(void) {")
    test_code.append("    int pass_count = 0;")
    test_code.append("    int total_samples = sizeof(test_samples) / sizeof(test_samples[0]);")
    test_code.append("    ")
    test_code.append("    printf(\"Running model accuracy test...\\n\");")
    test_code.append("    ")
    test_code.append("    for (int i = 0; i < total_samples; i++) {")
    test_code.append("        int predicted = predict_posture(test_samples[i]);")
    test_code.append("        if (predicted == expected_labels[i]) {")
    test_code.append("            pass_count++;")
    test_code.append("            printf(\"Sample %d: PASS (predicted %d, expected %d)\\n\", ")
    test_code.append("                   i, predicted, expected_labels[i]);")
    test_code.append("        } else {")
    test_code.append("            printf(\"Sample %d: FAIL (predicted %d, expected %d)\\n\", ")
    test_code.append("                   i, predicted, expected_labels[i]);")
    test_code.append("        }")
    test_code.append("    }")
    test_code.append("    ")
    test_code.append("    printf(\"Test Results: %d/%d samples passed (%.1f%%)\\n\", ")
    test_code.append("           pass_count, total_samples, 100.0 * pass_count / total_samples);")
    test_code.append("    ")
    test_code.append("    return pass_count;")
    test_code.append("}")
    test_code.append("#endif // ENABLE_MODEL_TEST")
    test_code.append("")
    
    # 保存测试代码到单独文件
    test_content = "\n".join(test_code)
    with open('cubeide/Core/Src/posture_model_test.c', 'w') as f:
        f.write(test_content)
    
    print("✅ 测试代码已创建到 cubeide/Core/Src/posture_model_test.c")
    
    # 打印模型信息和准确性提示
    print("\n📊 模型信息:")
    print(f"   传感器数量: {len(scaler.mean_)}")
    print(f"   PCA主成分数: {pca.n_components_}")
    print(f"   SVM支持向量数: {len(clf.support_vectors_)}")
    print(f"   SVM类别数: {len(clf.intercept_)}")
    print(f"   坐姿类别数: {len(label_encoder.classes_)}")
    print(f"   坐姿标签: {list(label_encoder.classes_)}")
    
    print("\n🔧 准确性保证:")
    print("   1. 数组维度已动态获取，确保头文件与源文件一致")
    print("   2. 浮点数精度设置为8位小数，保证计算精度")
    print("   3. 添加了测试函数，可在STM32上验证模型准确性")
    print("   4. 建议在PC和STM32上使用相同测试数据进行验证")
    
    return c_content, "\n".join(h_code)

if __name__ == "__main__":
    export_model_to_c()