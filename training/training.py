# import pandas as pd
# import numpy as np
# import joblib
# import os

# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import LabelEncoder
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import LSTM, Dense
# from tensorflow.keras.utils import to_categorical

# # ===== CONFIG =====
# TIMESTEPS = 20
# FEATURES = 17
# EPOCHS = 50
# BATCH_SIZE = 32

# DATA_PATH = "../training/train_data_resampling.csv"
# SAVE_DIR = "../predict/model/"

# os.makedirs(SAVE_DIR, exist_ok=True)

# # ===== LOAD RAW DATA =====
# df = pd.read_csv(DATA_PATH)

# label_col = "label"

# # ===== SPLIT TRAIN / VALID =====
# train_df, valid_df = train_test_split(
#     df,
#     test_size=0.1,
#     stratify=df[label_col],
#     random_state=42
# )

# # ===== TÁCH X, y =====
# X_train = train_df.drop(columns=[label_col])
# y_train = train_df[label_col]

# X_valid = valid_df.drop(columns=[label_col])
# y_valid = valid_df[label_col]

# # ===== NORMALIZE (MIN-MAX) =====
# X_min = X_train.min()
# X_max = X_train.max()

# denominator = X_max - X_min
# denominator[denominator == 0] = 1

# X_train_norm = (X_train - X_min) / denominator
# X_valid_norm = (X_valid - X_min) / denominator

# # ===== SAVE MIN/MAX =====
# joblib.dump(X_min, SAVE_DIR + "min.save")
# joblib.dump(X_max, SAVE_DIR + "max.save")

# # ===== SAVE NORMALIZED DATA (OPTIONAL) =====
# df_train_norm = X_train_norm.copy()
# df_train_norm[label_col] = y_train.values

# df_valid_norm = X_valid_norm.copy()
# df_valid_norm[label_col] = y_valid.values

# df_train_norm.to_csv(SAVE_DIR + "data_train_normalized.csv", index=False)
# df_valid_norm.to_csv(SAVE_DIR + "data_valid_normalized.csv", index=False)

# # ===== RESHAPE CHO LSTM =====
# def reshape_X(X):
#     X = X.values
#     return X.reshape(-1, TIMESTEPS, FEATURES)

# X_train_lstm = reshape_X(X_train_norm)
# X_valid_lstm = reshape_X(X_valid_norm)

# # ===== ENCODE LABEL =====
# le = LabelEncoder()

# y_train_int = le.fit_transform(y_train)
# y_valid_int = le.transform(y_valid)

# y_train_enc = to_categorical(y_train_int)
# y_valid_enc = to_categorical(y_valid_int)

# # ===== SAVE LABEL ENCODER =====
# joblib.dump(le, SAVE_DIR + "label_encoder.save")

# n_classes = y_train_enc.shape[1]

# # ===== BUILD MODEL =====
# model = Sequential([
#     LSTM(64, input_shape=(TIMESTEPS, FEATURES)),
#     Dense(64, activation='relu'),
#     Dense(n_classes, activation='softmax')
# ])

# model.compile(
#     loss='categorical_crossentropy',
#     optimizer='adam',
#     metrics=['accuracy']
# )

# model.summary()

# # ===== TRAIN =====
# model.fit(
#     X_train_lstm, y_train_enc,
#     validation_data=(X_valid_lstm, y_valid_enc),
#     epochs=EPOCHS,
#     batch_size=BATCH_SIZE
# )

# # ===== SAVE MODEL =====
# model.save(SAVE_DIR + "model1.h5")

# print("\n✅ DONE FULL PIPELINE")
# print("📁 Saved in:", SAVE_DIR)





# # ----------------------------------------------------------
# # config 2 - FIXED + BiLSTM - được chọn hơn 1
# import os
# os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns

# from sklearn.preprocessing import LabelEncoder
# from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import Conv1D, MaxPooling1D, Bidirectional, LSTM, Dense, Dropout, BatchNormalization
# from tensorflow.keras.utils import to_categorical
# from tensorflow.keras.optimizers import Adam
# from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# # ==== CONFIG ====
# TIMESTEPS = 20
# FEATURES = 17
# EPOCHS = 100
# BATCH_SIZE = 64

# # ==== LOAD DATA ====
# df_train = pd.read_csv("train_normalized.csv")
# # df_valid = pd.read_csv("../Dataset_Step3/Normalized_Data_After_Aug/valid_normalized.csv")
# label_col = "label"

# X = df_train.drop(columns=[label_col]).values
# n_samples = X.shape[0]
# X.reshape(n_samples, TIMESTEPS, FEATURES)
# print(X)

# def prepare_X(df, timesteps=TIMESTEPS, features=FEATURES):
#     X = df.drop(columns=[label_col]).values
#     # X.shape trả về (số dòng, số cột)
#     n_samples = X.shape[0]
#     X = X.reshape(n_samples, timesteps, features)
#     return X

# # ==== DATA ====
# X_train = prepare_X(df_train)
# y_train = df_train[label_col].values

# X_valid = prepare_X(df_valid)
# y_valid = df_valid[label_col].values

# X_test = prepare_X(df_test)
# y_test = df_test[label_col].values

# # ==== ENCODE ====
# le = LabelEncoder()
# y_train_enc = to_categorical(le.fit_transform(y_train))
# y_valid_enc = to_categorical(le.transform(y_valid))
# y_test_enc  = to_categorical(le.transform(y_test))

# n_classes = y_train_enc.shape[1]

# # ==== MODEL (BiLSTM) ====
# # model = Sequential()
# # model.add(Bidirectional(LSTM(64), input_shape=(TIMESTEPS, FEATURES)))  
# # model.add(Dropout(0.2))
# # model.add(Dense(128, activation='relu'))
# # model.add(Dropout(0.2))
# # model.add(Dense(n_classes, activation='softmax'))

# # thêm Conv1D 
# model = Sequential()

# # Local feature extraction, thêm conv1D để extract những chuyển động nhỏ nhất giúp model
# # nhận biết được xu hướng, chuyển động và mối quan hệ giữa các giá trị

# model.add(Conv1D(64, 3, padding='same', activation='relu', input_shape=(TIMESTEPS, FEATURES)))
# model.add(BatchNormalization())
# model.add(Dropout(0.2))

# # ===== Temporal learning =====
# # return_sequences true có nghĩa là giữ nguyên toàn bộ time steps input trả ra output 
# model.add(Bidirectional(LSTM(64, return_sequences=True)))
# model.add(Dropout(0.3))

# model.add(Bidirectional(LSTM(64)))
# model.add(Dropout(0.3))

# # ===== Dense =====
# model.add(Dense(128, activation='relu'))
# model.add(Dropout(0.3))

# model.add(Dense(n_classes, activation='softmax'))

# # ==== COMPILE (FIX) ====
# model.compile(
#     optimizer=Adam(learning_rate=0.001),  
#     loss='categorical_crossentropy',
#     metrics=['accuracy']
# )

# model.summary()

# # ==== CALLBACKS ====
# early_stop = EarlyStopping(
#     monitor='val_loss',
#     patience=12,
#     restore_best_weights=True
# )

# reduce_lr = ReduceLROnPlateau(
#     monitor='val_loss',
#     factor=0.5,
#     patience=5,
#     min_lr=1e-5
# )

# # ==== TRAIN ====
# history = model.fit(
#     X_train, y_train_enc,
#     validation_data=(X_valid, y_valid_enc),
#     epochs=EPOCHS,
#     batch_size=BATCH_SIZE,
#     callbacks=[early_stop, reduce_lr]
# )

# # ==== TEST ====
# y_pred = model.predict(X_test, verbose=0)
# y_pred_classes = np.argmax(y_pred, axis=1)
# y_true_classes = le.transform(y_test)

# # ==== METRICS ====

# # ==== METRICS ====
# accuracy = accuracy_score(y_true_classes, y_pred_classes)
# precision_macro = precision_score(y_true_classes, y_pred_classes, average='macro', zero_division=0)
# recall_macro = recall_score(y_true_classes, y_pred_classes, average='macro', zero_division=0)
# f1_macro = f1_score(y_true_classes, y_pred_classes, average='macro', zero_division=0)

# precision_weighted = precision_score(y_true_classes, y_pred_classes, average='weighted', zero_division=0)
# recall_weighted = recall_score(y_true_classes, y_pred_classes, average='weighted', zero_division=0)
# f1_weighted = f1_score(y_true_classes, y_pred_classes, average='weighted', zero_division=0)
# # ==== PRINT ====
# print("\n===== EVALUATION METRICS =====")
# print(f"Accuracy            : {accuracy:.4f}")
# print(f"Precision (macro)   : {precision_macro:.4f}")
# print(f"Recall (macro)      : {recall_macro:.4f}")
# print(f"F1-score (macro)    : {f1_macro:.4f}")
# print(f"Precision (weighted): {precision_weighted:.4f}")
# print(f"Recall (weighted)   : {recall_weighted:.4f}")
# print(f"F1-score (weighted) : {f1_weighted:.4f}")
# print("\n===== EVALUATION =====")
# print(f"Accuracy : {accuracy:.4f}")
# print(f"F1-score : {f1_macro:.4f}")

# # ==== PLOT TRAINING ====
# plt.figure(figsize=(12, 5))

# # Accuracy
# plt.subplot(1, 2, 1)
# plt.plot(history.history['accuracy'], label='Train Accuracy')
# plt.plot(history.history['val_accuracy'], label='Val Accuracy')
# plt.title('Model Accuracy over Epochs')
# plt.xlabel('Epoch')
# plt.ylabel('Accuracy')
# plt.legend()

# # Loss
# plt.subplot(1, 2, 2)
# plt.plot(history.history['loss'], label='Train Loss')
# plt.plot(history.history['val_loss'], label='Val Loss')
# plt.title('Model Loss over Epochs')
# plt.xlabel('Epoch')
# plt.ylabel('Loss')
# plt.legend()

# plt.tight_layout()
# plt.show()

# # ==== CONFUSION MATRIX ====
# plt.figure(figsize=(10, 8))
# cm = confusion_matrix(y_true_classes, y_pred_classes)
# sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
#             xticklabels=le.classes_,
#             yticklabels=le.classes_)

# plt.xlabel("Predicted")
# plt.ylabel("True")
# plt.title("Confusion Matrix")
# plt.xticks(rotation=45)
# plt.yticks(rotation=0)
# plt.tight_layout()
# plt.show()






# import os
# os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns
# import joblib

# from sklearn.preprocessing import LabelEncoder
# from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import Conv1D, Bidirectional, LSTM, Dense, Dropout, BatchNormalization
# from tensorflow.keras.utils import to_categorical
# from tensorflow.keras.optimizers import Adam
# from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# # ==== CONFIG ====
# TIMESTEPS = 20
# FEATURES = 17
# EPOCHS = 100
# BATCH_SIZE = 64
# label_col = "label"

# # ==== LOAD RAW / AUGMENTED DATA ====
# df_train = pd.read_csv("train_data_agumented_2.csv")   # <-- đổi lại file của bạn
# df_valid = pd.read_csv("valid_2.csv")

# # ==== SPLIT X, y ====
# def split_xy(df):
#     X = df.drop(columns=[label_col])
#     y = df[label_col]
#     return X, y

# X_train_df, y_train = split_xy(df_train)
# X_valid_df, y_valid = split_xy(df_valid)

# # ==== SAVE FEATURE ORDER (QUAN TRỌNG) ====
# feature_columns = X_train_df.columns.tolist()
# joblib.dump(feature_columns, "feature_columns.save")

# # ==== TO NUMPY ====
# X_train = X_train_df.values
# X_valid = X_valid_df.values

# # ==== RESHAPE ====
# n_train = X_train.shape[0]
# n_valid = X_valid.shape[0]

# X_train = X_train.reshape(n_train, TIMESTEPS, FEATURES)
# X_valid = X_valid.reshape(n_valid, TIMESTEPS, FEATURES)

# # ======================================================
# # 🔥 NORMALIZE (CHUẨN)
# # ======================================================

# # chỉ dùng TRAIN
# X_min = X_train.min(axis=(0,1))   # (17,)
# X_max = X_train.max(axis=(0,1))   # (17,)

# denominator = X_max - X_min
# denominator[denominator == 0] = 1

# # normalize
# X_train = (X_train - X_min) / denominator
# X_valid = (X_valid - X_min) / denominator

# # clamp
# X_train = np.clip(X_train, 0, 1)
# X_valid = np.clip(X_valid, 0, 1)

# # ==== SAVE FOR REALTIME ====
# joblib.dump(X_min, "min.save")
# joblib.dump(X_max, "max.save")
# joblib.dump(denominator, "denominator.save")

# print("✅ Saved min/max/denominator")

# # ==== ENCODE LABEL ====
# le = LabelEncoder()
# y_train_enc = to_categorical(le.fit_transform(y_train))
# y_valid_enc = to_categorical(le.transform(y_valid))

# joblib.dump(le, "label_encoder.save")

# n_classes = y_train_enc.shape[1]

# # ======================================================
# # ==== MODEL (Conv1D + BiLSTM) ====
# # ======================================================

# model = Sequential()

# model.add(Conv1D(64, 3, padding='same', activation='relu', input_shape=(TIMESTEPS, FEATURES)))
# model.add(BatchNormalization())
# model.add(Dropout(0.1))

# model.add(Bidirectional(LSTM(64, return_sequences=True)))
# model.add(Dropout(0.1))

# model.add(Bidirectional(LSTM(64)))
# model.add(Dropout(0.1))

# model.add(Dense(128, activation='relu'))
# model.add(Dropout(0.1))

# model.add(Dense(n_classes, activation='softmax'))

# model.compile(
#     optimizer=Adam(learning_rate=0.001),
#     loss='categorical_crossentropy',
#     metrics=['accuracy']
# )

# model.summary()

# # ==== CALLBACKS ====
# early_stop = EarlyStopping(
#     monitor='val_loss',
#     patience=12,
#     restore_best_weights=True
# )

# reduce_lr = ReduceLROnPlateau(
#     monitor='val_loss',
#     factor=0.5,
#     patience=5,
#     min_lr=1e-5
# )

# # ==== TRAIN ====
# history = model.fit(
#     X_train, y_train_enc,
#     validation_data=(X_valid, y_valid_enc),
#     epochs=EPOCHS,
#     batch_size=BATCH_SIZE,
#     callbacks=[early_stop, reduce_lr]
# )

# # ==== SAVE MODEL ====
# model.save("model.h5")
# print("✅ Model saved")

# # ======================================================
# # ==== PLOT TRAINING ====
# # ======================================================

# plt.figure(figsize=(12, 5))

# plt.subplot(1, 2, 1)
# plt.plot(history.history['accuracy'], label='Train Accuracy')
# plt.plot(history.history['val_accuracy'], label='Val Accuracy')
# plt.title('Accuracy')
# plt.legend()

# plt.subplot(1, 2, 2)
# plt.plot(history.history['loss'], label='Train Loss')
# plt.plot(history.history['val_loss'], label='Val Loss')
# plt.title('Loss')
# plt.legend()

# plt.tight_layout()
# plt.show()


# print("Train Accuracy cuối:", history.history['accuracy'][-1])
# print("Val Accuracy cuối:", history.history['val_accuracy'][-1])




# # tách valid và train + normalized + training 

# import os
# os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# import pandas as pd
# import numpy as np
# import joblib
# import matplotlib.pyplot as plt
# from sklearn.metrics import confusion_matrix, classification_report
# import seaborn as sns
# from sklearn.model_selection import StratifiedKFold
# from sklearn.metrics import (
#     accuracy_score,
#     precision_score,
#     recall_score,
#     f1_score
# )
# from tensorflow.keras.losses import CategoricalCrossentropy
# from sklearn.preprocessing import LabelEncoder
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import Conv1D, Bidirectional, LSTM, Dense, Dropout, BatchNormalization
# from tensorflow.keras.utils import to_categorical
# from tensorflow.keras.optimizers import Adam
# from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# # ===== CONFIG =====
# TIMESTEPS = 20
# FEATURES = 17
# EPOCHS = 100
# BATCH_SIZE = 64
# label_col = "label"

# # ===== LOAD RAW DATA (KHÔNG normalize trước) =====
# # ===== LOAD FULL DATA =====
# df = pd.read_csv("../saveData/data_final_VN_main.csv")

# # ===== CLEAN LABEL =====
# df[label_col] = df[label_col].astype(str).str.strip().str.upper()

# SEED = 42
# TARGET_SAMPLES = 40

# train_list = []
# valid_list = []

# # ======================================================
# # ===== SPLIT VALID =====
# # mỗi label lấy 5 sample cho validation
# # ======================================================

# for label in df[label_col].unique():

#     # lấy toàn bộ sample của label
#     df_label = df[df[label_col] == label]

#     # shuffle
#     df_label = df_label.sample(frac=1, random_state=SEED).reset_index(drop=True)

#     # validation = 5 sample
#     df_valid_part = df_label.iloc[:5]

#     # train = phần còn lại
#     df_train_part = df_label.iloc[5:]

#     valid_list.append(df_valid_part)
#     train_list.append(df_train_part)

# # gộp train + valid
# df_train = pd.concat(train_list, ignore_index=True)
# df_valid = pd.concat(valid_list, ignore_index=True)

# print("===== BEFORE BALANCE =====")
# print(df_train[label_col].value_counts())

# # ======================================================
# # ===== BALANCE TRAIN DATA =====
# # ======================================================

# balanced_list = []

# for label in df_train[label_col].unique():

#     df_label = df_train[df_train[label_col] == label]

#     current_count = len(df_label)

#     # --------------------------------------------------
#     # CASE 1: nhiều hơn 50 -> random undersampling
#     # --------------------------------------------------
#     if current_count > TARGET_SAMPLES:

#         df_label = df_label.sample(
#             n=TARGET_SAMPLES,
#             random_state=SEED
#         )

#     # --------------------------------------------------
#     # CASE 2: ít hơn 50 -> random oversampling
#     # --------------------------------------------------
#     elif current_count < TARGET_SAMPLES:

#         needed = TARGET_SAMPLES - current_count

#         # random duplicate sample
#         extra_samples = df_label.sample(
#             n=needed,
#             replace=True,
#             random_state=SEED
#         )

#         df_label = pd.concat(
#             [df_label, extra_samples],
#             ignore_index=True
#         )

#     balanced_list.append(df_label)

# # ======================================================
# # ===== FINAL TRAIN =====
# # ======================================================

# df_train = pd.concat(balanced_list, ignore_index=True)

# # shuffle toàn bộ
# df_train = df_train.sample(
#     frac=1,
#     random_state=SEED
# ).reset_index(drop=True)

# df_valid = df_valid.sample(
#     frac=1,
#     random_state=SEED
# ).reset_index(drop=True)

# print("\n===== AFTER BALANCE =====")
# print(df_train[label_col].value_counts())

# # ======================================================
# # ===== SAVE =====
# # ======================================================

# df_train.to_csv(
#     "train_raw.csv",
#     index=False,
#     encoding="utf-8-sig"
# )

# df_valid.to_csv(
#     "valid_raw.csv",
#     index=False,
#     encoding="utf-8-sig"
# )

# print("\n✅ Saved train_raw.csv")
# print("✅ Saved valid_raw.csv")

# # ===== CLEAN LABEL (TRÁNH LỖI NGẦM) =====
# df_train[label_col] = df_train[label_col].str.strip().str.upper()
# df_valid[label_col] = df_valid[label_col].str.strip().str.upper()

# # ===== SPLIT =====
# def split_xy(df):
#     X = df.drop(columns=[label_col]).values
#     y = df[label_col].values
#     return X, y

# X_train, y_train = split_xy(df_train)
# X_valid, y_valid = split_xy(df_valid)

# # ===== RESHAPE =====
# n_train = X_train.shape[0]
# n_valid = X_valid.shape[0]

# X_train = X_train.reshape(n_train, TIMESTEPS, FEATURES)
# X_valid = X_valid.reshape(n_valid, TIMESTEPS, FEATURES)

# # ======================================================
# # 🔥 NORMALIZE (CHUẨN DUY NHẤT)
# # ======================================================

# X_min = X_train.min(axis=(0,1))   # (17,)
# X_max = X_train.max(axis=(0,1))   # (17,)

# denominator = X_max - X_min
# denominator[denominator == 0] = 1

# X_train = (X_train - X_min) / denominator
# X_valid = (X_valid - X_min) / denominator

# X_train = np.clip(X_train, 0, 1)
# X_valid = np.clip(X_valid, 0, 1)

# # ===== SAVE NORMALIZATION =====
# joblib.dump(X_min, "min_final.save")
# joblib.dump(X_max, "max_final.save")
# joblib.dump(denominator, "denominator_final.save")

# print("✅ Saved normalization")

# # ======================================================
# # ===== LABEL ENCODER =====
# # ======================================================

# le = LabelEncoder()
# y_train_enc = to_categorical(le.fit_transform(y_train))
# y_valid_enc = to_categorical(le.transform(y_valid))

# joblib.dump(le, "label_encoder_final.save")

# n_classes = y_train_enc.shape[1]

# print("Classes:", le.classes_)

# # ======================================================
# # ===== MODEL =====
# # ======================================================

# model = Sequential()

# model.add(Conv1D(64, 3, padding='same', activation='relu', input_shape=(TIMESTEPS, FEATURES)))
# model.add(BatchNormalization())
# model.add(Dropout(0.1))

# model.add(Bidirectional(LSTM(64, return_sequences=True)))
# model.add(Dropout(0.1))

# model.add(Bidirectional(LSTM(64)))
# model.add(Dropout(0.1))

# model.add(Dense(128, activation='relu'))
# model.add(Dropout(0.1))

# model.add(Dense(n_classes, activation='softmax'))

# model.compile(
#     optimizer=Adam(0.001),
#     loss=CategoricalCrossentropy(
#         label_smoothing=0.1
#     ),
#     metrics=['accuracy']
# )

# model.summary()

# # ===== CALLBACKS =====
# early_stop = EarlyStopping(
#     monitor='val_loss',
#     patience=12,
#     restore_best_weights=True
# )

# reduce_lr = ReduceLROnPlateau(
#     monitor='val_loss',
#     factor=0.5,
#     patience=5,
#     min_lr=1e-5
# )

# # ===== TRAIN =====
# history = model.fit(
#     X_train, y_train_enc,
#     validation_data=(X_valid, y_valid_enc),
#     epochs=EPOCHS,
#     batch_size=BATCH_SIZE,
#     callbacks=[early_stop, reduce_lr]
# )

# # ===== SAVE MODEL =====
# model.save("model_final1.h5")
# print("✅ Model saved")

# # ======================================================
# # ===== CHECK COLLAPSE =====
# # ======================================================

# preds = model.predict(X_valid[:50])
# pred_classes = np.argmax(preds, axis=1)

# print("\nPrediction distribution:")
# print(np.unique(pred_classes, return_counts=True))

# # ======================================================
# # ===== EVALUATE =====
# # ======================================================

# # predict validation
# y_pred_prob = model.predict(X_valid)

# # class index
# y_pred = np.argmax(y_pred_prob, axis=1)
# y_true = np.argmax(y_valid_enc, axis=1)

# # ======================================================
# # ===== CONFUSION MATRIX =====
# # ======================================================

# cm = confusion_matrix(y_true, y_pred)

# plt.figure(figsize=(12,10))

# sns.heatmap(
#     cm,
#     annot=True,
#     fmt='d',
#     cmap='Blues',
#     xticklabels=le.classes_,
#     yticklabels=le.classes_
# )

# plt.xlabel("Predicted")
# plt.ylabel("True")
# plt.title("Confusion Matrix")
# plt.show()

# # ======================================================
# # ===== CLASSIFICATION REPORT =====
# # ======================================================

# print("\n===== Classification Report =====\n")

# print(
#     classification_report(
#         y_true,
#         y_pred,
#         target_names=le.classes_
#     )
# )

# # ======================================================
# # ===== PLOT ACCURACY =====
# # ======================================================

# plt.figure(figsize=(8,5))

# plt.plot(history.history['accuracy'], label='Train Accuracy')
# plt.plot(history.history['val_accuracy'], label='Validation Accuracy')

# plt.xlabel("Epoch")
# plt.ylabel("Accuracy")
# plt.title("Training vs Validation Accuracy")

# plt.legend()
# plt.grid(True)

# plt.show()

# # ======================================================
# # ===== PLOT LOSS =====
# # ======================================================

# plt.figure(figsize=(8,5))

# plt.plot(history.history['loss'], label='Train Loss')
# plt.plot(history.history['val_loss'], label='Validation Loss')

# plt.xlabel("Epoch")
# plt.ylabel("Loss")
# plt.title("Training vs Validation Loss")

# plt.legend()
# plt.grid(True)

# plt.show()



# ===================================================
# KNN & SVM - Thay thế CNN+BiLSTM
# Giữ nguyên: data loading, balancing, normalization,
#             confusion matrix, loss curve, metrics
# ===================================================
# ===================================================
# CNN only (không dùng BiLSTM, KNN, SVM)
# Giữ nguyên: data loading, balancing, normalization,
#             confusion matrix, loss curve, metrics
# ===================================================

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
from tensorflow.keras.layers import (
    Conv1D, MaxPooling1D, GlobalAveragePooling1D,
    Dense, Dropout, BatchNormalization
)
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import CategoricalCrossentropy
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# ===== CONFIG =====
TIMESTEPS      = 20
FEATURES       = 17
EPOCHS         = 100
BATCH_SIZE     = 64
SEED           = 42
TARGET_SAMPLES = 40
label_col      = "label"

# ===================================================
# 1. LOAD DATA
# ===================================================
df = pd.read_csv("../Collect_data_code/data_final_VN_AL.csv")
df[label_col] = df[label_col].astype(str).str.strip().str.upper()

# ===================================================
# 2. TRAIN / VALID SPLIT  (5 samples mỗi class → valid)
# ===================================================
train_list, valid_list = [], []

for label in df[label_col].unique():
    df_label = (df[df[label_col] == label]
                .sample(frac=1, random_state=SEED)
                .reset_index(drop=True))
    valid_list.append(df_label.iloc[:5])
    train_list.append(df_label.iloc[5:])

df_train = pd.concat(train_list, ignore_index=True)
df_valid = pd.concat(valid_list, ignore_index=True)

print("===== BEFORE BALANCE =====")
print(df_train[label_col].value_counts())

# ===================================================
# 3. BALANCE TRAIN DATA
# ===================================================
balanced_list = []

for label in df_train[label_col].unique():
    df_lbl = df_train[df_train[label_col] == label]
    cnt = len(df_lbl)

    if cnt > TARGET_SAMPLES:
        df_lbl = df_lbl.sample(n=TARGET_SAMPLES, random_state=SEED)
    elif cnt < TARGET_SAMPLES:
        extra = df_lbl.sample(n=TARGET_SAMPLES - cnt, replace=True, random_state=SEED)
        df_lbl = pd.concat([df_lbl, extra], ignore_index=True)

    balanced_list.append(df_lbl)

df_train = (pd.concat(balanced_list, ignore_index=True)
            .sample(frac=1, random_state=SEED)
            .reset_index(drop=True))
df_valid = df_valid.sample(frac=1, random_state=SEED).reset_index(drop=True)

print("\n===== AFTER BALANCE =====")
print(df_train[label_col].value_counts())

# ===== SAVE RAW =====
df_train.to_csv("train_raw.csv", index=False, encoding="utf-8-sig")
df_valid.to_csv("valid_raw.csv", index=False, encoding="utf-8-sig")
print("\n✅ Saved train_raw.csv  /  valid_raw.csv")

# ===================================================
# 4. SPLIT X / y
# ===================================================
def split_xy(df):
    X = df.drop(columns=[label_col]).values
    y = df[label_col].values
    return X, y

X_train_raw, y_train = split_xy(df_train)
X_valid_raw, y_valid = split_xy(df_valid)

# ===================================================
# 5. RESHAPE  →  (n, TIMESTEPS, FEATURES)  3-D cho CNN
# ===================================================
X_train = X_train_raw.reshape(len(X_train_raw), TIMESTEPS, FEATURES)
X_valid = X_valid_raw.reshape(len(X_valid_raw), TIMESTEPS, FEATURES)

# ===================================================
# 6. NORMALIZE  (min-max fit trên train, áp lên valid)
# ===================================================
X_min  = X_train.min(axis=(0, 1))   # shape (17,)
X_max  = X_train.max(axis=(0, 1))
denom  = X_max - X_min
denom[denom == 0] = 1

X_train = np.clip((X_train - X_min) / denom, 0, 1)
X_valid = np.clip((X_valid - X_min) / denom, 0, 1)

joblib.dump(X_min,  "min_final.save")
joblib.dump(X_max,  "max_final.save")
joblib.dump(denom,  "denominator_final.save")
print("✅ Saved normalization")

# ===================================================
# 7. LABEL ENCODER
# ===================================================
le = LabelEncoder()
y_train_enc = to_categorical(le.fit_transform(y_train))
y_valid_enc = to_categorical(le.transform(y_valid))

joblib.dump(le, "label_encoder_final.save")
n_classes = y_train_enc.shape[1]
print("Classes:", le.classes_)

# ===================================================
# 8. CNN MODEL
#    Conv1D stack → GlobalAveragePooling → Dense head
#    Không dùng LSTM / RNN
# ===================================================
model = Sequential([
    # Block 1
    Conv1D(64, kernel_size=3, padding='same', activation='relu',
           input_shape=(TIMESTEPS, FEATURES)),
    BatchNormalization(),
    Dropout(0.2),

    # Block 2
    Conv1D(128, kernel_size=3, padding='same', activation='relu'),
    BatchNormalization(),
    Dropout(0.2),

    # Block 3
    Conv1D(256, kernel_size=3, padding='same', activation='relu'),
    BatchNormalization(),
    MaxPooling1D(pool_size=2),
    Dropout(0.2),

    # Block 4
    Conv1D(128, kernel_size=3, padding='same', activation='relu'),
    BatchNormalization(),
    Dropout(0.2),

    # Aggregate time dimension → 1-D vector
    GlobalAveragePooling1D(),

    # Classifier head
    Dense(256, activation='relu'),
    Dropout(0.3),
    Dense(128, activation='relu'),
    Dropout(0.2),
    Dense(n_classes, activation='softmax'),
])

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss=CategoricalCrossentropy(label_smoothing=0.1),
    metrics=['accuracy']
)

model.summary()

# ===================================================
# 9. CALLBACKS
# ===================================================
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=12,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=5,
    min_lr=1e-5,
    verbose=1
)

# ===================================================
# 10. TRAIN
# ===================================================
history = model.fit(
    X_train, y_train_enc,
    validation_data=(X_valid, y_valid_enc),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

# ===== SAVE MODEL =====
model.save("model_cnn_final.h5")
print("✅ Saved model_cnn_final.h5")

# ===================================================
# 11. PREDICT
# ===================================================
y_pred_prob = model.predict(X_valid)
y_pred      = np.argmax(y_pred_prob, axis=1)
y_true      = np.argmax(y_valid_enc, axis=1)

print("\nPrediction distribution (valid set):")
print(np.unique(y_pred, return_counts=True))

# ===================================================
# 12. CONFUSION MATRIX
# ===================================================
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("CNN – Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_cnn.png", dpi=150)
plt.show()

# ===================================================
# 13. CLASSIFICATION REPORT
# ===================================================
print("\n===== CNN – Classification Report =====\n")
print(classification_report(y_true, y_pred, target_names=le.classes_))

# ===================================================
# 14. ACCURACY CURVE
# ===================================================
plt.figure(figsize=(8, 5))
plt.plot(history.history['accuracy'],     label='Train Accuracy', color='steelblue')
plt.plot(history.history['val_accuracy'], label='Val Accuracy',   color='darkorange')
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("CNN – Training vs Validation Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("curve_cnn_accuracy.png", dpi=150)
plt.show()

# ===================================================
# 15. LOSS CURVE
# ===================================================
plt.figure(figsize=(8, 5))
plt.plot(history.history['loss'],     label='Train Loss', color='steelblue')
plt.plot(history.history['val_loss'], label='Val Loss',   color='darkorange')
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("CNN – Training vs Validation Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("curve_cnn_loss.png", dpi=150)
plt.show()