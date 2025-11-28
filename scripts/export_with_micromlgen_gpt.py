#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import joblib
from micromlgen import port
import os

OUTPUT_DIR = "cubeide/Core"
os.makedirs(f"{OUTPUT_DIR}/Inc", exist_ok=True)

def load_pickle(name):
    with open(name, "rb") as f:
        return joblib.load(f)

print("📦 Loading model files...")

svm = load_pickle("models_12_sensors/svm_model.pkl")
scaler = load_pickle("models_12_sensors/scaler.pkl")
pca = load_pickle("models_12_sensors/pca.pkl")
label_encoder = load_pickle("models_12_sensors/label_encoder.pkl")

print("✔ Loaded")

# --------------------------- Scaler ---------------------------
scale = scaler.scale_.astype(np.float32)
mean = scaler.mean_.astype(np.float32)

with open(f"{OUTPUT_DIR}/Inc/model_scaler.h", "w") as f:
    f.write("#ifndef MODEL_SCALER_H\n#define MODEL_SCALER_H\n\n")
    f.write(f"#define INPUT_SIZE {len(scale)}\n\n")
    f.write("static const float scaler_scale[INPUT_SIZE] = {")
    f.write(",".join(f"{v:.6f}f" for v in scale))
    f.write("};\n\n")
    f.write("static const float scaler_mean[INPUT_SIZE] = {")
    f.write(",".join(f"{v:.6f}f" for v in mean))
    f.write("};\n\n")
    f.write("#endif\n")

print("✔ model_scaler.h generated")

# --------------------------- PCA ---------------------------
# 使用 micromlgen port 获取融合了 mean 的 PCA matrix
pca_matrix = pca.components_.astype(np.float32)

with open(f"{OUTPUT_DIR}/Inc/model_pca.h", "w") as f:
    f.write("#ifndef MODEL_PCA_H\n#define MODEL_PCA_H\n\n")
    f.write(f"#define PCA_SIZE {pca_matrix.shape[0]}\n")
    f.write(f"#define INPUT_SIZE {pca_matrix.shape[1]}\n\n")
    f.write("static const float pca_matrix[PCA_SIZE][INPUT_SIZE] = {\n")
    for row in pca_matrix:
        f.write("{" + ",".join(f"{v:.6f}f" for v in row) + "},\n")
    f.write("};\n\n#endif\n")

print("✔ model_pca.h generated")

# --------------------------- SVM ---------------------------
# 使用 micromlgen port 转换为线性 SVM 可直接使用
# 将 label_encoder.classes_ 转换为字典格式
# classmap = {str(label): i for i, label in enumerate(label_encoder.classes_)}
# svm_header = port(svm, classmap=classmap, normalize=True)
# with open(f"{OUTPUT_DIR}/Src/svm_predict", "w") as f:
#     f.write(svm_header)
    
c_code = port(svm, classname="svm_weights", language="C", normalize=False)
with open(f"{OUTPUT_DIR}/Src/svm_predict.c", "w") as f:
    f.write(c_code)    

print("✔ model_weights.h generated")

# --------------------------- Label map ---------------------------
with open(f"{OUTPUT_DIR}/Inc/model_labels.h", "w") as f:
    f.write("#ifndef MODEL_LABELS_H\n#define MODEL_LABELS_H\n\n")
    for i, label in enumerate(label_encoder.classes_):
        f.write(f"#define LABEL_{label.upper()} {i}\n")
    f.write("\n#endif\n")

print("✔ model_labels.h generated")
print("\n🎉 Export Completed — STM32 firmware ready!\n")
