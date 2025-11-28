#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
将 micromlgen C++ SVM 导出结果转换为 STM32 C 风格数组
生成：
- model_weights.h  -> svm_weights[classes][PCA_SIZE]
- model_bias.h     -> svm_bias[classes]
"""

import os
import re

# micromlgen C++ 文件路径
INPUT_CPP = "scripts/model_weights.h"
OUTPUT_DIR = "cubeide/Core/Inc"

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

with open(INPUT_CPP, "r") as f:
    cpp_content = f.read()

# --- 提取 kernels --- 
# 格式示例：
# kernels[0] = compute_kernel(x, 0.810672168939, -1.839770485064, ...);
kernel_pattern = re.compile(r'kernels\[\d+\]\s*=\s*compute_kernel\(x,(.*?)\);', re.DOTALL)
kernel_lines = kernel_pattern.findall(cpp_content)

support_vectors = []
for line in kernel_lines:
    # 拆成浮点数
    nums = [float(x.strip()) for x in line.split(",")]
    support_vectors.append(nums)

print(f"Found {len(support_vectors)} support vectors, each with {len(support_vectors[0])} features")

# --- 提取决策组合 coefficients --- 
# OvR 决策的 alpha/coef 目前 micromlgen 没有显式 alpha，权重在 kernels 累加时体现
# 对于线性核 micromlgen 生成的 OvR SVM，每个 kernel 对应 coef = 1 或 -1，bias = svm_bias
# 简单方法：直接按 Python coef/intercept 导出即可使用

# 如果你有原始 Python SVC 模型，可以直接生成 C 数组
import joblib
svm = joblib.load("models_12_sensors/svm_model.pkl")
coef = svm.coef_.astype("float32")
intercept = svm.intercept_.astype("float32")
n_classes, n_features = coef.shape

# --- 生成 model_weights.h ---
with open(f"{OUTPUT_DIR}/model_weights.h", "w") as f:
    f.write("#ifndef MODEL_WEIGHTS_H\n#define MODEL_WEIGHTS_H\n\n")
    f.write(f"#define MODEL_CLASSES {n_classes}\n")
    f.write(f"#define PCA_SIZE {n_features}\n\n")
    f.write("static const float svm_weights[MODEL_CLASSES][PCA_SIZE] = {\n")
    for row in coef:
        f.write("  {" + ", ".join(f"{v:.6f}f" for v in row) + "},\n")
    f.write("};\n\n")

    f.write("static const float svm_bias[MODEL_CLASSES] = {")
    f.write(",".join(f"{v:.6f}f" for v in intercept))
    f.write("};\n\n")
    f.write("#endif\n")

print("✔ model_weights.h generated")

# --- 生成标签映射 ---
labels = joblib.load("models_12_sensors/label_encoder.pkl").classes_
with open(f"{OUTPUT_DIR}/model_labels.h", "w") as f:
    f.write("#ifndef MODEL_LABELS_H\n#define MODEL_LABELS_H\n\n")
    for i, label in enumerate(labels):
        f.write(f"#define LABEL_{label.upper()} {i}\n")
    f.write("\n#endif\n")

print("✔ model_labels.h generated")
