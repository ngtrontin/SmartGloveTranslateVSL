# # ======================================================
# # SMART GLOVE - FULL PIPELINE (TRAIN / VALID / TEST)
# # ======================================================

import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, classification_report

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, Bidirectional, LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# ================= CONFIG =================
TIMESTEPS = 20
FEATURES = 17

EPOCHS = 100
BATCH_SIZE = 64

SEED = 42
TARGET_SAMPLES = 40
label_col = "label"

# ================= LOAD DATA =================
df = pd.read_csv("../saveData/data_final_VN_AL.csv")
df[label_col] = df[label_col].astype(str).str.strip().str.upper()

# ================= SPLIT TRAIN / VALID / TEST =================
train_list, valid_list, test_list = [], [], []

for label in df[label_col].unique():

    df_label = df[df[label_col] == label]
    df_label = df_label.sample(frac=1, random_state=SEED).reset_index(drop=True)

    df_test  = df_label.iloc[:10]
    df_valid = df_label.iloc[10:15]
    df_train = df_label.iloc[15:]

    test_list.append(df_test)
    valid_list.append(df_valid)
    train_list.append(df_train)

df_train = pd.concat(train_list, ignore_index=True)
df_valid = pd.concat(valid_list, ignore_index=True)
df_test  = pd.concat(test_list, ignore_index=True)

print("===== BEFORE BALANCE =====")
print(df_train[label_col].value_counts())

# ================= BALANCE TRAIN =================
balanced = []

for label in df_train[label_col].unique():

    df_l = df_train[df_train[label_col] == label]
    n = len(df_l)

    if n > TARGET_SAMPLES:
        df_l = df_l.sample(TARGET_SAMPLES, random_state=SEED)

    elif n < TARGET_SAMPLES:
        extra = df_l.sample(TARGET_SAMPLES - n, replace=True, random_state=SEED)
        df_l = pd.concat([df_l, extra], ignore_index=True)

    balanced.append(df_l)

df_train = pd.concat(balanced, ignore_index=True)

df_train = df_train.sample(frac=1, random_state=SEED).reset_index(drop=True)
df_valid = df_valid.sample(frac=1, random_state=SEED).reset_index(drop=True)
df_test  = df_test.sample(frac=1, random_state=SEED).reset_index(drop=True)

print("\n===== AFTER BALANCE =====")
print(df_train[label_col].value_counts())

# ================= SAVE DATASETS =================
df_train.to_csv("train_raw.csv", index=False, encoding="utf-8-sig")
df_valid.to_csv("valid_raw.csv", index=False, encoding="utf-8-sig")
df_test.to_csv("test_raw.csv", index=False, encoding="utf-8-sig")

print("\n✅ Saved train/valid/test")

# ================= SPLIT XY =================
def split_xy(df):
    X = df.drop(columns=[label_col]).values
    y = df[label_col].values
    return X, y

X_train, y_train = split_xy(df_train)
X_valid, y_valid = split_xy(df_valid)
X_test,  y_test  = split_xy(df_test)

# ================= RESHAPE =================
X_train = X_train.reshape(len(X_train), TIMESTEPS, FEATURES)
X_valid = X_valid.reshape(len(X_valid), TIMESTEPS, FEATURES)
X_test  = X_test.reshape(len(X_test), TIMESTEPS, FEATURES)

# ================= NORMALIZATION (FIT ON TRAIN ONLY) =================
X_min = X_train.min(axis=(0,1))
X_max = X_train.max(axis=(0,1))
denom = X_max - X_min
denom[denom == 0] = 1

X_train = (X_train - X_min) / denom
X_valid = (X_valid - X_min) / denom
X_test  = (X_test  - X_min) / denom

X_train = np.clip(X_train, 0, 1)
X_valid = np.clip(X_valid, 0, 1)
X_test  = np.clip(X_test, 0, 1)

joblib.dump(X_min, "min.save")
joblib.dump(X_max, "max.save")
joblib.dump(denom, "denominator.save")

print("✅ Saved normalization")

# ================= LABEL ENCODER =================
le = LabelEncoder()

y_train_enc = to_categorical(le.fit_transform(y_train))
y_valid_enc = to_categorical(le.transform(y_valid))
y_test_enc  = to_categorical(le.transform(y_test))

joblib.dump(le, "label_encoder.save")

n_classes = y_train_enc.shape[1]
print("Classes:", le.classes_)

# ================= MODEL =================
model = Sequential()

model.add(Conv1D(64, 3, padding='same', activation='relu',
                 input_shape=(TIMESTEPS, FEATURES)))
model.add(BatchNormalization())
model.add(Dropout(0.1))

model.add(Bidirectional(LSTM(64, return_sequences=True)))
model.add(Dropout(0.1))

model.add(Bidirectional(LSTM(64)))
model.add(Dropout(0.1))

model.add(Dense(128, activation='relu'))
model.add(Dropout(0.1))

model.add(Dense(n_classes, activation='softmax'))

model.compile(
    optimizer=Adam(0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ================= CALLBACKS =================
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=8,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=5,
    min_lr=1e-5
)

# ================= TRAIN =================
history = model.fit(
    X_train, y_train_enc,
    validation_data=(X_valid, y_valid_enc),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stop, reduce_lr]
)

model.save("model_final.h5")
print("✅ Model saved")

# ================= EVALUATE ON TEST =================
y_pred_prob = model.predict(X_test)
y_pred = np.argmax(y_pred_prob, axis=1)
y_true = np.argmax(y_test_enc, axis=1)

# ================= CONFUSION MATRIX =================
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(12,10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=le.classes_,
            yticklabels=le.classes_)

plt.title("CONFUSION MATRIX (TEST SET)")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()

# ================= REPORT =================
print("\n===== CLASSIFICATION REPORT (TEST) =====\n")
print(classification_report(y_true, y_pred, target_names=le.classes_))

# ================= TRAIN HISTORY =================
plt.figure()
plt.plot(history.history['accuracy'], label='train')
plt.plot(history.history['val_accuracy'], label='val')
plt.legend()
plt.title("Accuracy")
plt.grid()
plt.show()

plt.figure()
plt.plot(history.history['loss'], label='train')
plt.plot(history.history['val_loss'], label='val')
plt.legend()
plt.title("Loss")
plt.grid()
plt.show()








# # ======================================================
# # LOAD MODEL + CONFUSION MATRIX
# # SORT: LETTERS FIRST -> WORDS/SENTENCES AFTER
# # ======================================================

# import os
# os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# import pandas as pd
# import numpy as np
# import joblib
# import matplotlib.pyplot as plt
# import seaborn as sns

# from tensorflow.keras.models import load_model
# from sklearn.metrics import confusion_matrix, classification_report

# # ================= CONFIG =================
# TIMESTEPS = 20
# FEATURES = 17
# label_col = "label"

# # ================= LOAD MODEL =================
# model = load_model("model_final.h5")

# # ================= LOAD NORMALIZATION =================
# X_min = joblib.load("min.save")
# denom = joblib.load("denominator.save")

# # ================= LOAD LABEL ENCODER =================
# le = joblib.load("label_encoder.save")

# # ================= LOAD TEST DATA =================
# df_test = pd.read_csv("test_raw.csv")

# df_test[label_col] = (
#     df_test[label_col]
#     .astype(str)
#     .str.strip()
#     .str.upper()
# )

# # ======================================================
# # SORT LABELS
# # LETTERS -> WORDS/SENTENCES
# # ======================================================

# all_labels = list(le.classes_)

# # chỉ gồm 1 ký tự alphabet
# letters = sorted([x for x in all_labels if len(x) == 1 and x.isalpha()])

# # còn lại là từ/câu
# words_sentences = sorted([x for x in all_labels if x not in letters])

# # thứ tự cuối cùng
# sorted_labels = letters + words_sentences

# print("===== FINAL LABEL ORDER =====")
# print(sorted_labels)

# # ======================================================
# # SPLIT X/Y
# # ======================================================

# X_test = df_test.drop(columns=[label_col]).values
# y_test = df_test[label_col].values

# # ================= RESHAPE =================
# X_test = X_test.reshape(len(X_test), TIMESTEPS, FEATURES)

# # ================= NORMALIZATION =================
# X_test = (X_test - X_min) / denom
# X_test = np.clip(X_test, 0, 1)

# # ================= PREDICT =================
# y_pred_prob = model.predict(X_test)

# # class index gốc
# y_pred_idx = np.argmax(y_pred_prob, axis=1)
# y_true_idx = le.transform(y_test)

# # đổi index -> label
# y_pred_labels = le.inverse_transform(y_pred_idx)
# y_true_labels = le.inverse_transform(y_true_idx)

# # ======================================================
# # CONFUSION MATRIX THEO THỨ TỰ MỚI
# # ======================================================

# cm = confusion_matrix(
#     y_true_labels,
#     y_pred_labels,
#     labels=sorted_labels
# )
# # ================= PLOT =================
# fig, ax = plt.subplots(figsize=(18, 20))

# sns.heatmap(
#     cm,
#     annot=True,
#     fmt='d',
#     cmap='Blues',
#     xticklabels=sorted_labels,
#     yticklabels=sorted_labels,
#     annot_kws={"size": 7},
#     ax=ax
# )

# ax.set_title("CONFUSION MATRIX (TEST SET)", fontsize=24, pad=20)

# ax.set_xlabel("Predicted Label", fontsize=18)
# ax.set_ylabel("True Label", fontsize=18)

# # label trục X
# plt.xticks(
#     rotation=45,
#     ha='right',
#     fontsize=9
# )

# # label trục Y
# plt.yticks(
#     rotation=0,
#     fontsize=9
# )

# # ================= FIX LABEL BỊ CẮT =================

# plt.subplots_adjust(
#     left=0.25,    # tăng lề trái
#     bottom=0.25,  # tăng lề dưới
#     right=0.98,
#     top=0.95
# )

# # ================= SAVE =================
# plt.savefig(
#     "confusion_matrix_big.png",
#     dpi=300,
#     bbox_inches='tight'  # cực kỳ quan trọng
# )

# plt.show()
# # ======================================================
# # CLASSIFICATION REPORT
# # ======================================================

# print("\n===== CLASSIFICATION REPORT =====\n")

# print(
#     classification_report(
#         y_true_labels,
#         y_pred_labels,
#         labels=sorted_labels,
#         target_names=sorted_labels
#     )
# )
# # ======================================================
# # PRECISION / RECALL / F1-SCORE
# # ======================================================

# from sklearn.metrics import precision_score, recall_score, f1_score

# precision = precision_score(
#     y_true_labels,
#     y_pred_labels,
#     average='macro'
# )

# recall = recall_score(
#     y_true_labels,
#     y_pred_labels,
#     average='macro'
# )

# f1 = f1_score(
#     y_true_labels,
#     y_pred_labels,
#     average='macro'
# )

# print("\n===== OVERALL METRICS =====\n")

# print(f"Precision : {precision:.4f}")
# print(f"Recall    : {recall:.4f}")
# print(f"F1-Score  : {f1:.4f}")