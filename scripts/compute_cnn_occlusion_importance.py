#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compute occlusion importance per input feature for Keras models.
Usage: python compute_cnn_occlusion_importance.py <model_path> <test_csv> [--model-type cnn|simple]

For 'cnn' model: per-sample normalization used in cnn_augmented.py (divide by max).
For 'simple': uses StandardScaler saved as ../models/simple_scaler.pkl

Saves JSON with importances to models_12_sensors/<modelname>_occlusion_importances.json
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from tqdm import tqdm

# tensorflow imports may be heavy; import when needed

MODEL_PATH = sys.argv[1] if len(sys.argv) > 1 else '../models/cnn_augmented_model.keras'
TEST_CSV = sys.argv[2] if len(sys.argv) > 2 else '../data/test_dataset.csv'
MODEL_TYPE = sys.argv[3] if len(sys.argv) > 3 else None  # 'cnn' or 'simple'

# helpers
from pathlib import Path

def load_features_labels(csv_path):
    try:
        df = pd.read_csv(csv_path, encoding='utf-8')
    except:
        df = pd.read_csv(csv_path, encoding='gbk')
    if 'Label' in df.columns:
        labels = df['Label'].values
        features = df.drop('Label', axis=1).values
    else:
        labels = None
        features = df.values
    return features, labels

# Load model
import tensorflow as tf
from tensorflow import keras

print(f"Loading model: {MODEL_PATH}")
model = keras.models.load_model(MODEL_PATH)
model_name = Path(MODEL_PATH).stem
print(model.summary())

# Load test data
features, labels = load_features_labels(TEST_CSV)
print(f"Loaded test features: {features.shape}, labels: {None if labels is None else labels.shape}")

# Preprocessing depending on model type
if MODEL_TYPE is None:
    if 'cnn' in model_name:
        MODEL_TYPE = 'cnn'
    elif 'simple' in model_name:
        MODEL_TYPE = 'simple'
    else:
        # default to cnn
        MODEL_TYPE = 'cnn'

print('Model type detected:', MODEL_TYPE)

if MODEL_TYPE == 'cnn':
    # per-sample normalization to 0-1 and reshape to 16x16x1
    def preprocess(X_raw):
        imgs = []
        for row in X_raw:
            img = row.reshape(16,16).astype(np.float32)
            maxv = img.max()
            if maxv > 0:
                img = img / maxv
            imgs.append(img)
        imgs = np.array(imgs)[..., np.newaxis]
        return imgs
    X = preprocess(features)
    # baseline values: for occlusion replace with per-feature mean across dataset in original feature space
    feature_means = np.mean(features, axis=0)

elif MODEL_TYPE == 'simple':
    # load scaler
    import joblib
    scaler_path = '../models/simple_scaler.pkl'
    scaler = joblib.load(scaler_path)
    # features_scaled = scaler.transform(features)
    features_scaled = scaler.transform(features)
    # reshape to 16x16
    X = np.array([row.reshape(16,16) for row in features_scaled])[..., np.newaxis]
    feature_means = np.mean(features_scaled, axis=0)
else:
    raise ValueError('Unknown MODEL_TYPE')

n_samples = X.shape[0]
n_features = features.shape[1]
print(f"Prepared input X shape: {X.shape}, n_features: {n_features}")

# Get baseline predictions and baseline confidences
preds = model.predict(X, batch_size=64, verbose=0)
# use predicted class probability for the predicted class (max) as baseline
baseline_maxprob = np.max(preds, axis=1)

# If labels available, compute baseline prob of true class
if labels is not None:
    # map label strings to indices if needed
    class_names = None
    try:
        # try to infer class names from model or external file - fallback: assume ['left','normal','right']
        class_names = ['left','normal','right']
    except:
        class_names = ['left','normal','right']

# Occlusion: for each feature index, replace that feature with mean and compute drop in avg max-prob
importances = np.zeros(n_features, dtype=float)

print('Computing occlusion importances (this may take a while)')
for feat_idx in tqdm(range(n_features)):
    # create modified features
    if MODEL_TYPE == 'cnn':
        # need to work in original feature space: create copy of original features and set feat to mean
        X_mod_raw = features.copy()
        X_mod_raw[:, feat_idx] = feature_means[feat_idx]
        X_mod = preprocess(X_mod_raw)
    else:
        X_mod_scaled = features_scaled.copy()
        X_mod_scaled[:, feat_idx] = feature_means[feat_idx]
        X_mod = np.array([row.reshape(16,16) for row in X_mod_scaled])[..., np.newaxis]

    preds_mod = model.predict(X_mod, batch_size=64, verbose=0)
    maxprob_mod = np.max(preds_mod, axis=1)
    # importance = average decrease in maxprob
    importance = np.mean(baseline_maxprob - maxprob_mod)
    importances[feat_idx] = importance

# Normalize importances
importances = importances / (np.max(importances) + 1e-12)

# Get top-k
k = 24
indices_desc = np.argsort(importances)[::-1]
topk = indices_desc[:k]

out = {
    'model': model_name,
    'model_type': MODEL_TYPE,
    'n_samples': int(n_samples),
    'n_features': int(n_features),
    'importances': {int(i): float(importances[int(i)]) for i in range(n_features)},
    'top_k': [int(i) for i in topk.tolist()]
}

out_dir = os.path.join('..', 'models_12_sensors')
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, f'{model_name}_occlusion_importances.json')
with open(out_path, 'w') as f:
    json.dump(out, f, indent=2)

print(f'Saved importances to {out_path}')
print('Top k indices:', list(topk[:12]))
