#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成 STM32 SVM/PCA/Scaler 参数的 C 代码文件
并提供对照测试工具
"""

import joblib
import numpy as np

# 1️⃣ 加载模型
clf = joblib.load('models_12_sensors/svm_model.pkl')
scaler = joblib.load('models_12_sensors/scaler.pkl')
pca = joblib.load('models_12_sensors/pca.pkl')
label_encoder = joblib.load('models_12_sensors/label_encoder.pkl')

# 2️⃣ 导出 scaler 参数
scaler_mean = scaler.mean_
scaler_scale = scaler.scale_

# 3️⃣ 导出 PCA 参数
pca_components = pca.components_
pca_mean = pca.mean_

# 4️⃣ 导出 SVM 参数（多类 one-vs-one）
if hasattr(clf, "coef_") and hasattr(clf, "intercept_"):
    svm_coef = clf.coef_
    svm_intercept = clf.intercept_
else:
    # 对于 SVC kernel='rbf'，没有 coef_，只能导出 support vectors
    print("⚠️ 注意：非线性 SVM 需要用 support_vectors + dual_coef + intercept_ 实现")

# 5️⃣ 导出 label encoder 类别
labels = label_encoder.classes_

# 6️⃣ 生成 C 代码文件
with open("svm_pca_params.c", "w") as f:
    f.write("// Auto-generated SVM/PCA/Scaler parameters for STM32\n\n")

    # Scaler
    f.write(f"float scaler_mean[12] = {{ {', '.join([f'{v:.6f}' for v in scaler_mean])} }};\n")
    f.write(f"float scaler_scale[12] = {{ {', '.join([f'{v:.6f}' for v in scaler_scale])} }};\n\n")

    # PCA
    f.write(f"float pca_mean[12] = {{ {', '.join([f'{v:.6f}' for v in pca_mean])} }};\n")
    f.write("float pca_components[{}][12] = {{\n".format(pca_components.shape[0]))
    for row in pca_components:
        f.write("    {" + ", ".join([f"{v:.6f}" for v in row]) + "},\n")
    f.write("};\n\n")

    # SVM
    if hasattr(clf, "coef_"):
        f.write("float svm_coef[{}][{}] = {{\n".format(svm_coef.shape[0], svm_coef.shape[1]))
        for row in svm_coef:
            f.write("    {" + ", ".join([f"{v:.6f}" for v in row]) + "},\n")
        f.write("};\n")
        f.write("float svm_intercept[{}] = {{ {} }};\n\n".format(len(svm_intercept),
                                                               ", ".join([f"{v:.6f}" for v in svm_intercept])))

    # Labels
    f.write("const char* posture_labels[] = { " + ", ".join([f'"{l}"' for l in labels]) + " };\n")

print("✅ C 参数文件生成完成: svm_pca_params.c")

# 7️⃣ 对照测试函数
def predict_c_style(sensor_values):
    """Python 版本 C-style predict"""
    x = np.array(sensor_values, dtype=np.float32)
    # Scaler
    x_scaled = (x - scaler_mean) / scaler_scale
    # PCA
    x_pca = np.dot(pca_components, x_scaled - pca_mean)
    # SVM decision
    if hasattr(clf, "coef_"):
        dec = np.dot(svm_coef, x_pca) + svm_intercept
        # 多类投票策略
        pred_idx = np.argmax(dec)
        return labels[pred_idx], dec
    else:
        return None, None

# 测试
if __name__ == "__main__":
    test_sample = [300, 500, 400, 600, 200, 100, 500, 400, 300, 200, 100, 50]
    pred_label, dec = predict_c_style(test_sample)
    print("Test sample:", test_sample)
    print("Predicted label:", pred_label)
    print("Decision values:", dec)
