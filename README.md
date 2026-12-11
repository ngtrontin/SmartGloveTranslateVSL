# Smart Glove: Vietnamese Sign Language Translator

A sensor glove that recognizes Vietnamese sign gestures in real time and displays them as text. An ESP32 streams finger-bend and motion data to a computer, where a Conv1D + BiLSTM model classifies each gesture.

## Highlights

- **49 classes:** Vietnamese letters, symbols, common words and phrases, and a rest/reset gesture.
- **98.98% test accuracy** (485/490), macro-F1 **0.99**. See [Evaluation](#evaluation) for what this does and does not show.
- **Small model:** about 191K parameters.
- **Own data pipeline:** collection, labeling, balancing, training and real-time inference.

## How it works

```mermaid
flowchart LR
    A[5 flex sensors<br/>2 IMUs] --> B[ESP32]
    B -->|Serial 115200| C[Motion trigger]
    C --> D[20 × 17 window<br/>min-max scaling]
    D --> E[Conv1D + BiLSTM]
    E --> F[Tkinter text display]
```

**Input per frame (17 features):** 5 flex values, 2 × 3-axis accelerometer, 2 × 3-axis gyroscope.

**Gesture segmentation:** collection starts when the frame-to-frame change passes a threshold (flex > 30 or IMU > 0.5). The next 20 frames form one sample.

**Output:** predictions with confidence above 0.70 are appended to the sentence on screen. Immediate repeats are ignored, and the `RES` gesture clears the text.

## Vocabulary

| Group | Labels |
|---|---|
| Letters (28) | A Ă Â B C D Đ E Ê G H I K L M N O Ô Ơ P Q R T U Ư V X Y |
| Symbols and digits (6) | `'` `` ` `` `.` `?` `0` `7` |
| Words and phrases (14) | XIN CHÀO, TẠM BIỆT, BẠN, TÔI, CHÚNG TÔI, TÔI KHỎE, BẠN KHỎE KHÔNG, CÒN BẠN, THẾ NÀO, TÊN LÀ, LÀ NHÀ SÁNG TẠO, MÀU XANH, and more |
| Control (1) | RES (rest / reset) |

## Model

```
Input (20, 17)
Conv1D(64) → BatchNorm → Dropout
BiLSTM(64) → BiLSTM(64)
Dense(128) → Softmax(49)
```

Trained with Adam, early stopping and learning-rate reduction on plateau.

## Evaluation

| Split | Samples | Per class | Accuracy |
|---|---|---|---|
| Train | 2,450 | 50 (oversampled where needed) | n/a |
| Validation | 245 | 5 | 100% |
| Test | 490 | 10 | **98.98%** |

![Confusion matrix](training/confusion_matrix_big.png)

The five test errors: `U → V`, `Y → I`, `0 → I`, `RES → CỦA DỰ ÁN`, `BẠN KHỎE KHÔNG → THẾ NÀO`.

**Scope of this result:** the splits are random samples from the same collected dataset. It does not measure performance on new users, new recording sessions or a re-fitted glove.

## Getting started

### Requirements

- Python 3.12
- ESP32 glove sending 17 comma-separated values per line at 115200 baud

```bash
pip install tensorflow numpy pandas scikit-learn==1.5.1 joblib pyserial matplotlib seaborn
```

### Run real-time translation

1. Connect the glove and set `SERIAL_PORT` in `predict copy/predict.py`.
2. Run from inside that folder, because model paths are relative:

```bash
cd "predict copy"
python predict.py
```

The same file also keeps earlier variants as commented blocks, including Vietnamese text-to-speech (gTTS) and Firebase sync.

## Project structure

```
saveData/        Serial data collection and the main dataset
dataProcess/     Splitting, balancing and normalization
training/        Training scripts, notebook, trained model and scalers
predict copy/    Real-time inference GUI
```

## Limitations and next steps

- Evaluate with several signers and leave-one-signer-out testing.
- Replace the fixed 20-frame trigger with continuous recognition.
- Add the ESP32 firmware and wiring diagram to the repository.
- Move inference onto the device or a phone (TensorFlow Lite).
