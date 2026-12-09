import pandas as pd
import numpy as np
import joblib

# =====================================
# CONFIG
# =====================================

LABEL_COL = "label"
TIMESTEPS = 20
FEATURES = 17

# =====================================
# LOAD
# =====================================

train_df = pd.read_csv("train_raw.csv")
valid_df = pd.read_csv("valid_raw.csv")
test_df  = pd.read_csv("test_raw.csv")

# =====================================
# SPLIT X,Y
# =====================================

X_train = train_df.drop(columns=[LABEL_COL]).values
y_train = train_df[LABEL_COL]

X_valid = valid_df.drop(columns=[LABEL_COL]).values
y_valid = valid_df[LABEL_COL]

X_test = test_df.drop(columns=[LABEL_COL]).values
y_test = test_df[LABEL_COL]

# =====================================
# RESHAPE
# =====================================

X_train = X_train.reshape(-1, TIMESTEPS, FEATURES)
X_valid = X_valid.reshape(-1, TIMESTEPS, FEATURES)
X_test  = X_test.reshape(-1, TIMESTEPS, FEATURES)

# =====================================
# MIN MAX TỪ TRAIN ONLY
# =====================================

X_min = X_train.min(axis=(0, 1))
X_max = X_train.max(axis=(0, 1))

denominator = X_max - X_min
denominator[denominator == 0] = 1

# =====================================
# NORMALIZE
# =====================================

X_train = (X_train - X_min) / denominator
X_valid = (X_valid - X_min) / denominator
X_test  = (X_test  - X_min) / denominator

X_train = np.clip(X_train, 0, 1)
X_valid = np.clip(X_valid, 0, 1)
X_test  = np.clip(X_test , 0, 1)

# =====================================
# SAVE NORMALIZATION PARAMETER
# =====================================

joblib.dump(X_min, "min_final.save")
joblib.dump(X_max, "max_final.save")
joblib.dump(denominator, "denominator_final.save")

# =====================================
# FLATTEN LẠI ĐỂ LƯU CSV
# =====================================

X_train_save = X_train.reshape(len(X_train), TIMESTEPS * FEATURES)
X_valid_save = X_valid.reshape(len(X_valid), TIMESTEPS * FEATURES)
X_test_save  = X_test.reshape(len(X_test), TIMESTEPS * FEATURES)

# =====================================
# DATAFRAME
# =====================================

train_norm = pd.DataFrame(X_train_save)
valid_norm = pd.DataFrame(X_valid_save)
test_norm  = pd.DataFrame(X_test_save)

train_norm[LABEL_COL] = y_train.values
valid_norm[LABEL_COL] = y_valid.values
test_norm[LABEL_COL]  = y_test.values

# =====================================
# SAVE
# =====================================

train_norm.to_csv(
    "train_normalized.csv",
    index=False,
    encoding="utf-8-sig"
)

valid_norm.to_csv(
    "valid_normalized.csv",
    index=False,
    encoding="utf-8-sig"
)

test_norm.to_csv(
    "test_normalized.csv",
    index=False,
    encoding="utf-8-sig"
)

print("✅ train_normalized.csv")
print("✅ valid_normalized.csv")
print("✅ test_normalized.csv")
print("✅ min_final.save")
print("✅ max_final.save")
print("✅ denominator_final.save")