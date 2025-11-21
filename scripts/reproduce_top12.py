#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
复现 Top-12 传感器选择（基于 RandomForest 特征重要性）
"""
import os
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# 文件路径
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, '..', 'data')
MODELS_DIR = os.path.join(SCRIPT_DIR, '..', 'models_12_sensors')

# 读取数据
df = pd.read_csv(os.path.join(DATA_DIR, 'dataset.csv'))
X = df.drop('Label', axis=1).values
y = df['Label'].values

# 标签编码
le = LabelEncoder()
y_enc = le.fit_transform(y)

print(f"样本数: {X.shape[0]}, 原始特征数: {X.shape[1]}")

# 训练随机森林以计算 feature importance
print('\n训练 RandomForestClassifier (n_estimators=200) 以计算特征重要性...')
rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
rf.fit(X, y_enc)
importances = rf.feature_importances_

# 排序并选 top-12
indices_desc = np.argsort(importances)[::-1]
topk = 12
top_indices = indices_desc[:topk]

# 输出结果
print('\nTop-20 特征重要性 (index: importance, grid pos row,col):')
for rank, idx in enumerate(indices_desc[:20], start=1):
    importance = importances[idx]
    row, col = divmod(idx, 16)
    print(f"{rank:2d}. idx={idx:3d}, imp={importance:.6f}, grid=({row},{col})")

print('\n=== Reproduced TOP-12 indices (0-based) ===')
print(list(top_indices))

# 对比现有 mapping
mapping_path = os.path.join(MODELS_DIR, 'sensor_mapping.json')
if os.path.exists(mapping_path):
    mapping = json.load(open(mapping_path, 'r'))
    existing = mapping.get('sensor_positions', [])
    print('\nExisting mapping (as in models_12_sensors/sensor_mapping.json):')
    print(existing)
    # existing are sensor IDs (0..255) while our top_indices are 0-based feature columns
    # compare sets
    # convert existing to zero-based indices if necessary (they are already 0..255 matching)
    top_set = set(int(i) for i in top_indices)
    existing_set = set(existing)
    # We expect top_indices to match feature columns; here both are indices into 0..255
    common = sorted(list(top_set & existing_set))
    print('\nIntersection (common indices):')
    print(common)
    print(f"\nOverlap count: {len(common)}/{topk}")
else:
    print('\nNo existing mapping file to compare.')

# Save reproduced mapping
out = {
    'reproduced_topk': [int(i) for i in top_indices],
    'topk_importances': [float(importances[int(i)]) for i in top_indices],
    'feature_count': int(X.shape[1])
}
with open(os.path.join(MODELS_DIR, 'reproduced_top12.json'), 'w') as f:
    json.dump(out, f, indent=2)

print('\nSaved reproduced mapping to models_12_sensors/reproduced_top12.json')
print('\nDone.')
