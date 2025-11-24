import numpy as np
from joblib import load

# 加载 SVM 模型
clf = load('models_12_sensors/svm_model.pkl')

# 获取 SVM 的支持向量和其他参数
support_vectors = clf.support_vectors_
dual_coef = clf.dual_coef_
intercept = clf.intercept_

# 打印支持向量、对偶系数和偏置项
print(f"支持向量: {support_vectors}")
print(f"对偶系数: {dual_coef}")
print(f"偏置项: {intercept}")
