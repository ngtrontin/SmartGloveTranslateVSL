
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
# ===== LOAD FULL RAW DATA =====
df = pd.read_csv("data_final_VN_main.csv")
label_col = "label"
# ===== CLEAN LABEL =====
df[label_col] = df[label_col].str.strip().str.upper()

# ======================================================
# ===== SPLIT TRAIN / VALID THEO LABEL =====
# mỗi label lấy 5 sample cho validation
# ======================================================

train_list = []
valid_list = []

# random seed để luôn reproducible
SEED = 42

for label in df[label_col].unique():

    # lấy riêng từng label
    df_label = df[df[label_col] == label]

    # xáo trộn sample trong label
    df_label = df_label.sample(frac=1, random_state=SEED).reset_index(drop=True)

    # lấy 5 sample cho validation
    df_valid_part = df_label.iloc[:5]

    # phần còn lại train
    df_train_part = df_label.iloc[5:]

    valid_list.append(df_valid_part)
    train_list.append(df_train_part)

# gộp lại
df_train = pd.concat(train_list, ignore_index=True)
df_valid = pd.concat(valid_list, ignore_index=True)

# xáo trộn toàn bộ dataset lần nữa
df_train = df_train.sample(frac=1, random_state=SEED).reset_index(drop=True)
df_valid = df_valid.sample(frac=1, random_state=SEED).reset_index(drop=True)

# ===== SAVE =====
df_train.to_csv("train_raw.csv", index=False, encoding="utf-8-sig")
df_valid.to_csv("valid_raw.csv", index=False, encoding="utf-8-sig")

print("✅ Saved train_raw.csv")
print("✅ Saved valid_raw.csv")

print("Train shape:", df_train.shape)
print("Valid shape:", df_valid.shape)