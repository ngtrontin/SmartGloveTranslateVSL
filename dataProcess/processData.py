import pandas as pd
import numpy as np
import joblib

# # tách valid dataset từ training dataset

# import pandas as pd

# # ==== Load dataset (ép encoding đúng) ====
# df = pd.read_csv("../saveData/data_25_4_AL.csv", encoding="utf-8")

# label_col = "label"

# # =========================
# # STEP 1: VALID
# # =========================
# valid_df = (
#     df.groupby(label_col, group_keys=False)
#       .apply(lambda x: x.sample(n=5, random_state=42) if len(x) >= 5 else x)
# )

# # Lưu với encoding chuẩn cho Excel
# valid_df.to_csv("../dataProcess/valid_AL.csv", index=False, encoding="utf-8-sig")

# # =========================
# # STEP 2: Loại VALID
# # =========================
# remaining_df = df.drop(valid_df.index)

# # =========================
# # STEP 3: TEST
# # =========================
# test_df = (
#     remaining_df.groupby(label_col, group_keys=False)
#       .apply(lambda x: x.sample(n=5, random_state=42) if len(x) >= 5 else x)
# )

# test_df.to_csv("../dataProcess/test_AL.csv", index=False, encoding="utf-8-sig")

# # =========================
# # STEP 4: TRAIN
# # =========================
# train_df = remaining_df.drop(test_df.index)

# train_df.to_csv("../dataProcess/train_AL.csv", index=False, encoding="utf-8-sig")

# # =========================
# # CHECK
# # =========================
# print("\nValid samples per label:\n", valid_df[label_col].value_counts())
# print("\nTest samples per label:\n", test_df[label_col].value_counts())
# print("\nTrain samples per label:\n", train_df[label_col].value_counts())











# # ==== Load dataset ====
# df = pd.read_csv("../saveData/data_21_4_VN.csv")

# # ==== Tên cột label ====
# label_col = "label"   # sửa nếu tên cột của bạn khác

# # ==== Lấy 7 sample mỗi label ====
# valid_df = (
#     df.groupby(label_col, group_keys=False)
#       .apply(lambda x: x.sample(n=5, random_state=42) if len(x) >= 4 else x)
# )

# # ==== Lưu file valid ====
# valid_df.to_csv("../dataProcess/valid.csv", index=False)

# # ==== (Optional) Xóa valid khỏi training để tạo train mới ====
# train_df = df.drop(valid_df.index)
# train_df.to_csv("../dataProcess/train_new_2.csv", index=False)

# # ==== Kiểm tra ====
# print("Valid samples per label:\n", valid_df[label_col].value_counts())
# print("Train samples per label:\n", train_df[label_col].value_counts())



# # -------------------------------------------------------------------------------------------
# # resampling


# import pandas as pd

# # ==== Load dataset (fix encoding khi đọc) ====
# df = pd.read_csv("../dataProcess/train_AL.csv", encoding="utf-8")

# # ==== Config ====
# label_col = "label"
# TARGET_SAMPLES = 30

# # ==== Đếm số lượng mỗi label ====
# label_counts = df[label_col].value_counts()
# print("Số sample mỗi label ban đầu:\n", label_counts)

# df_balanced = []

# # ==== Xử lý từng label ====
# for label, count in label_counts.items():
#     df_label = df[df[label_col] == label]

#     if count < TARGET_SAMPLES:
#         # Oversampling
#         needed = TARGET_SAMPLES - count
#         sampled = df_label.sample(needed, replace=True, random_state=42)
#         df_label = pd.concat([df_label, sampled], ignore_index=True)

#     elif count > TARGET_SAMPLES:
#         # Undersampling
#         df_label = df_label.sample(TARGET_SAMPLES, replace=False, random_state=42)

#     df_balanced.append(df_label)

# # ==== Gộp lại ====
# df_final = pd.concat(df_balanced, ignore_index=True)

# # ==== Shuffle lại cho đều ====
# df_final = df_final.sample(frac=1, random_state=42).reset_index(drop=True)

# # ==== Kiểm tra ====
# print("Số sample mỗi label sau xử lý:\n", df_final[label_col].value_counts())

# # ==== Lưu (QUAN TRỌNG) ====
# df_final.to_csv(
#     "../dataProcess/train_data_agumented_AL.csv",
#     index=False,
#     encoding="utf-8-sig"   # 👈 FIX lỗi tiếng Việt trong Excel
# )







# #---------------------------------------------------------------------------------------------

# normalized


import pandas as pd
import joblib

# ==== LOAD DATA (FIX ENCODING) ====
train_df = pd.read_csv("../dataProcess/train_data_agumented_AL.csv", encoding="utf-8")
valid_df = pd.read_csv("../dataProcess/valid_AL.csv", encoding="utf-8")
test_df  = pd.read_csv("../dataProcess/test_AL.csv", encoding="utf-8")

label_col = "label"

# ==== TÁCH X, y ====
def split_xy(df):
    X = df.drop(columns=[label_col])
    y = df[label_col]
    return X, y

X_train, y_train = split_xy(train_df)
X_valid, y_valid = split_xy(valid_df)
X_test,  y_test  = split_xy(test_df)


# ==== TÍNH MIN-MAX CHỈ TỪ TRAIN ====
X_min = X_train.min()
X_max = X_train.max()

# ==== FIX CHIA 0 ====
denominator = X_max - X_min
denominator[denominator == 0] = 1

# ==== HÀM NORMALIZE ====
def normalize(X):
    return (X - X_min) / denominator

# ==== NORMALIZE ====
X_train_norm = normalize(X_train)
X_valid_norm = normalize(X_valid)
X_test_norm  = normalize(X_test)

# ==== GHÉP LẠI LABEL ====
def combine(X, y):
    df_out = X.copy()
    df_out[label_col] = y.values
    return df_out

df_train_norm = combine(X_train_norm, y_train)
df_valid_norm = combine(X_valid_norm, y_valid)
df_test_norm  = combine(X_test_norm, y_test)

# ==== SAVE FILE (QUAN TRỌNG) ====
df_train_norm.to_csv("../training/train_normalized.csv", index=False, encoding="utf-8-sig")
df_valid_norm.to_csv("../training/valid_normalized.csv", index=False, encoding="utf-8-sig")
df_test_norm.to_csv("../training/test_normalized.csv", index=False, encoding="utf-8-sig")



