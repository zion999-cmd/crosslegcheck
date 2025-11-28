#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
使用MicroMLGen重新导出12传感器坐姿预测模型到STM32 C代码
MicroMLGen提供更准确和优化的模型转换
"""

import numpy as np
import joblib
from micromlgen import port
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def export_model_with_micromlgen():
    """使用MicroMLGen导出模型参数到C代码"""
    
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
    
    # 使用MicroMLGen导出SVM模型（生成C++代码）
    print("\n🎯 使用MicroMLGen导出SVM模型（C++代码）...")
    print("⚠️ 注意：MicroMLGen生成的是C++代码，需要转换为C代码")
    
    # 获取SVM模型参数（C++代码）
    svm_code = port(clf, normalize=True)
    
    # 创建完整的C代码文件
    c_code = []
    c_code.append("/*")
    c_code.append(" * 12传感器坐姿预测模型参数")
    c_code.append(" * 使用MicroMLGen自动生成 - 请勿手动修改")
    c_code.append(" * 确保STM32与PC Python脚本有绝对相近的准确率")
    c_code.append(" */")
    c_code.append("")
    c_code.append('#include "posture_model.h"')
    c_code.append("")
    
    # 标准化参数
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
    c_code.append(", ".join([f"{x:.15e}f" for x in pca.mean_]))  # 使用科学计数法保留精度
    c_code.append("};")
    c_code.append("")
    
    # 使用MicroMLGen生成的SVM代码（C++代码，需要手动转换为C）
    c_code.append("// ==================== SVM参数 (MicroMLGen生成 - C++代码) ====================")
    c_code.append("// 注意：以下代码是C++语法，需要手动转换为C代码")
    c_code.append("// 请使用convert_micromlgen_to_c.py脚本进行转换")
    
    # 将MicroMLGen生成的C++代码保存到临时文件
    svm_cpp_path = 'cubeide/Core/Src/svm_micromlgen_pure.c'
    with open(svm_cpp_path, 'w') as f:
        f.write(svm_code)
    
    # 在C文件中添加注释说明需要转换
    c_code.append(f"// MicroMLGen生成的C++代码已保存到: {svm_cpp_path}")
    c_code.append("// 请运行以下命令转换为C代码:")
    c_code.append("// python scripts/convert_micromlgen_to_c.py")
    c_code.append("")
    c_code.append("// ==================== 临时SVM实现 (手动转换前) ====================")
    
    c_code.append("")
    
    # 添加标签编码
    c_code.append("// ==================== 标签编码 ====================")
    c_code.append(f"const char* posture_labels[] = {{")
    for i, label in enumerate(label_encoder.classes_):
        c_code.append(f'    "{label}"' + ("," if i < len(label_encoder.classes_) - 1 else ""))
    c_code.append("};")
    c_code.append("")
    c_code.append(f"const int num_posture_classes = {len(label_encoder.classes_)};")
    c_code.append("")
    
    # 模型维度信息
    c_code.append("// ==================== 模型维度信息 ====================")
    c_code.append(f"const int num_sensors = {len(scaler.mean_)};")
    c_code.append(f"const int num_pca_components = {pca.n_components_};")
    c_code.append(f"const int num_support_vectors = {len(clf.support_vectors_)};")
    c_code.append(f"const int num_svm_classes = {len(clf.classes_)};")
    c_code.append("")
    
    # SVM参数常量
    c_code.append("// ==================== SVM参数常量 ====================")
    c_code.append(f"const char svm_kernel_type[] = \"{clf.kernel}\";")
    
    # 处理gamma参数
    if clf.gamma == 'scale':
        # 计算scale gamma值
        gamma_value = 1.0 / (len(scaler.mean_) * scaler.var_.mean())
        c_code.append(f"const float svm_gamma = {gamma_value:.8f}f;")
    else:
        c_code.append(f"const float svm_gamma = {clf.gamma:.8f}f;")
    
    c_code.append("const char svm_decision_function_shape[] = \"ovr\";")
    
    # 保存C代码文件 - 直接覆盖标准文件
    output_path = 'cubeide/Core/Src/posture_model.c'
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(c_code))
    
    print(f"✅ 模型参数已保存到: {output_path} (直接覆盖标准文件)")
    print(f"✅ MicroMLGen C++代码已保存到: {svm_cpp_path}")
    print("⚠️ 注意：需要运行转换脚本将C++代码转换为C代码")
    
    # 创建头文件
    h_code = []
    h_code.append("/*")
    h_code.append(" * 12传感器坐姿预测模型头文件")
    h_code.append(" * 使用MicroMLGen自动生成 - 请勿手动修改")
    h_code.append(" */")
    h_code.append("")
    h_code.append("#ifndef __POSTURE_MODEL_MICROMLGEN_H")
    h_code.append("#define __POSTURE_MODEL_MICROMLGEN_H")
    h_code.append("")
    h_code.append("#include <stdint.h>")
    h_code.append("")
    
    # 外部变量声明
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
    
    # MicroMLGen生成的SVM函数声明
    h_code.append("// SVM预测函数 (MicroMLGen生成)")
    h_code.append("int predict_svm(const float* x);")
    h_code.append("")
    
    h_code.append("// 标签编码")
    h_code.append("extern const char* posture_labels[];")
    h_code.append("extern const int num_posture_classes;")
    h_code.append("")
    
    h_code.append("// 模型维度信息")
    h_code.append("extern const int num_sensors;")
    h_code.append("extern const int num_pca_components;")
    h_code.append("extern const int num_support_vectors;")
    h_code.append("extern const int num_svm_classes;")
    h_code.append("")
    
    h_code.append("// SVM参数常量")
    h_code.append("extern const char svm_kernel_type[];")
    h_code.append("extern const float svm_gamma;")
    h_code.append("extern const char svm_decision_function_shape[];")
    h_code.append("")
    
    # 函数声明
    h_code.append("// ==================== 函数声明 ====================")
    h_code.append("")
    h_code.append("/**")
    h_code.append(" * @brief 预测坐姿 (使用MicroMLGen优化版本)")
    h_code.append(" * @param sensor_data 12个传感器数据数组")
    h_code.append(" * @return 预测的坐姿标签索引")
    h_code.append(" */")
    h_code.append("int predict_posture_micromlgen(const float sensor_data[12]);")
    h_code.append("")
    h_code.append("/**")
    h_code.append(" * @brief 获取坐姿标签字符串")
    h_code.append(" * @param label_index 标签索引")
    h_code.append(" * @return 坐姿标签字符串")
    h_code.append(" */")
    h_code.append("const char* get_posture_label_micromlgen(int label_index);")
    h_code.append("")
    h_code.append("#endif // __POSTURE_MODEL_MICROMLGEN_H")
    
    # 保存头文件 - 直接覆盖标准文件
    h_output_path = 'cubeide/Core/Inc/posture_model_micromlgen.h'
    with open(h_output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(h_code))
    
    print(f"✅ 头文件已保存到: {h_output_path} (直接覆盖标准文件)")
    
    # 创建简化的预测函数实现
    pred_code = []
    pred_code.append("/*")
    pred_code.append(" * 12传感器坐姿预测实现 - MicroMLGen优化版本")
    pred_code.append(" */")
    pred_code.append("")
    pred_code.append("#include \"posture_model_micromlgen.h\"")
    pred_code.append("#include <math.h>")
    pred_code.append("#include <string.h>")
    pred_code.append("")
    pred_code.append("// 外部声明蓝牙调试函数")
    pred_code.append("extern void bluetooth_printf(const char *format, ...);")
    pred_code.append("")
    pred_code.append("/**")
    pred_code.append(" * @brief 标准化传感器数据")
    pred_code.append(" */")
    pred_code.append("static void standardize_sensor_data(const float input[12], float output[12])")
    pred_code.append("{")
    pred_code.append("    for (int i = 0; i < 12; i++) {")
    pred_code.append("        output[i] = (input[i] - scaler_mean[i]) / scaler_scale[i];")
    pred_code.append("    }")
    pred_code.append("}")
    pred_code.append("")
    pred_code.append("/**")
    pred_code.append(" * @brief 应用PCA变换")
    pred_code.append(" */")
    pred_code.append("static void apply_pca_transform(const float normalized[12], float pca_output[6])")
    pred_code.append("{")
    pred_code.append("    float centered[12];")
    pred_code.append("    ")
    pred_code.append("    for (int i = 0; i < 12; i++) {")
    pred_code.append("        centered[i] = normalized[i] - pca_mean[i];")
    pred_code.append("    }")
    pred_code.append("    ")
    pred_code.append("    for (int i = 0; i < 6; i++) {")
    pred_code.append("        pca_output[i] = 0.0f;")
    pred_code.append("        for (int j = 0; j < 12; j++) {")
    pred_code.append("            pca_output[i] += centered[j] * pca_components[i][j];")
    pred_code.append("        }")
    pred_code.append("    }")
    pred_code.append("}")
    pred_code.append("")
    pred_code.append("/**")
    pred_code.append(" * @brief 预测坐姿 - MicroMLGen优化版本")
    pred_code.append(" */")
    pred_code.append("int predict_posture_micromlgen(const float sensor_data[12])")
    pred_code.append("{")
    pred_code.append("    // 第一步：数据标准化")
    pred_code.append("    float normalized[12];")
    pred_code.append("    standardize_sensor_data(sensor_data, normalized);")
    pred_code.append("    ")
    pred_code.append("    // 第二步：PCA降维")
    pred_code.append("    float pca_features[6];")
    pred_code.append("    apply_pca_transform(normalized, pca_features);")
    pred_code.append("    ")
    pred_code.append("    // 第三步：使用MicroMLGen生成的SVM预测函数")
    pred_code.append("    int predicted_class = predict_svm(pca_features);")
    pred_code.append("    ")
    pred_code.append("    // 调试输出")
    pred_code.append("    const char* posture_names[] = {\"L\", \"N\", \"R\"};")
    pred_code.append("    bluetooth_printf(\"Pred(Microml): %s\", posture_names[predicted_class]);")
    pred_code.append("    ")
    pred_code.append("    return predicted_class;")
    pred_code.append("}")
    pred_code.append("")
    pred_code.append("/**")
    pred_code.append(" * @brief 获取坐姿标签字符串")
    pred_code.append(" */")
    pred_code.append("const char* get_posture_label_micromlgen(int label_index)")
    pred_code.append("{")
    pred_code.append("    if (label_index >= 0 && label_index < num_posture_classes) {")
    pred_code.append("        return posture_labels[label_index];")
    pred_code.append("    }")
    pred_code.append("    return \"unknown\";")
    pred_code.append("}")
    
    # 保存预测函数文件
    pred_output_path = 'cubeide/Core/Src/posture_prediction_micromlgen.c'
    with open(pred_output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(pred_code))
    
    print(f"✅ 预测函数已保存到: {pred_output_path}")
    
    print("\n🎉 MicroMLGen模型导出完成！")
    print("📁 生成的文件:")
    print(f"   - {output_path} (模型参数)")
    print(f"   - {svm_cpp_path} (MicroMLGen C++代码)")
    print(f"   - {h_output_path} (头文件)")
    print(f"   - {pred_output_path} (预测函数)")
    print("\n💡 下一步：")
    print("   1. 运行转换脚本: 转换C++代码为C代码")
    print("   2. 将转换后的C代码集成到项目中")
    print("   3. 编译并测试新版本的识别准确率")

def main():
    """主函数"""
    print("🚀 使用MicroMLGen重新导出12传感器坐姿预测模型")
    print("⚠️ 注意：此脚本生成C++代码，需要额外转换步骤")
    print("=" * 60)
    
    try:
        export_model_with_micromlgen()
    except Exception as e:
        print(f"❌ 导出失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()