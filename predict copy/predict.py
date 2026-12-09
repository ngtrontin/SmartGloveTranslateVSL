# import serial
# import numpy as np
# import joblib
# from tensorflow.keras.models import load_model

# # ===== LOAD =====
# model = load_model("../training/model_final.h5")

# X_min = joblib.load("../training/min.save")
# X_max = joblib.load("../training/max.save")
# le = joblib.load("./training/label_encoder.save")

# # convert về numpy để tính nhanh
# X_min = np.array(X_min)
# X_max = np.array(X_max)

# # ===== SERIAL =====
# ser = serial.Serial('COM5', 115200)
# ser.reset_input_buffer()

# # ===== CONFIG =====
# TIMESTEPS = 20
# FEATURES = 17

# buffer = []
# prev = None

# # ===== THRESHOLD =====
# MOTION_THRESHOLD = 30     # flex mạnh
# IMU_THRESHOLD = 0.8       # IMU nhẹ
# CONF_THRESHOLD = 0.8

# collecting = False

# print("🔵 Waiting for gesture...")

# while True:
#     line = ser.readline().decode('utf-8', errors='ignore').strip()

#     try:
#         values = np.array(list(map(float, line.split(","))))
#     except:
#         continue

#     if len(values) != FEATURES:
#         continue

#     # ===== VELOCITY =====
#     if prev is None:
#         velocity = np.zeros_like(values)
#     else:
#         velocity = values - prev

#     prev = values

#     # ===== MOTION DETECTION =====
#     flex_motion = np.mean(np.abs(velocity[:5]))      # flex
#     imu_motion  = np.mean(np.abs(velocity[5:]))      # IMU

#     motion_score = flex_motion + imu_motion

#     # ===== START DETECT =====
#     if not collecting:
#         if flex_motion > MOTION_THRESHOLD or imu_motion > IMU_THRESHOLD:
#             collecting = True
#             buffer.clear()
#             print("🟢 Start gesture")

#     # ===== COLLECT =====
#     if collecting:
#         buffer.append(values)

#     # ===== PREDICT =====
#     if collecting and len(buffer) == TIMESTEPS:

#         sample = np.array(buffer).reshape(1, -1)

#         # ===== NORMALIZE (MIN-MAX) =====
#         sample = (sample - X_min) / (X_max - X_min + 1e-8)

#         # reshape cho LSTM
#         sample = sample.reshape(1, TIMESTEPS, FEATURES)

#         pred = model.predict(sample, verbose=0)

#         confidence = np.max(pred)
#         label = le.inverse_transform([np.argmax(pred)])[0]

#         # ===== FILTER CONFIDENCE =====
#         if confidence > CONF_THRESHOLD:
#             print(f"👉 {label} ({confidence:.2f})")

#         # ===== RESET =====
#         buffer.clear()
#         collecting = False
#         print("🔵 Waiting...")




# # sử dụng
# # ===== LOAD =====
# model = load_model("../training/model_final.h5")

# X_min = joblib.load("../training/min.save")
# X_max = joblib.load("../training/max.save")
# le = joblib.load("../training/label_encoder.save")
# denominator = joblib.load("../training/denominator.save")

# X_min = np.array(X_min)
# X_max = np.array(X_max)


# # ===== SERIAL =====
# ser = serial.Serial('COM5', 115200)
# ser.reset_input_buffer()

# # ===== CONFIG =====
# TIMESTEPS = 20
# FEATURES = 17

# buffer = []
# prev = None

# # ===== THRESHOLD =====
# MOTION_THRESHOLD = 30
# IMU_THRESHOLD = 0.5
# CONF_THRESHOLD = 0.5

# collecting = False

# print("🔵")

# while True:
#     line = ser.readline().decode('utf-8', errors='ignore').strip()

#     try:
#         values = np.array(list(map(float, line.split(","))))
#     except:
#         continue

#     if len(values) != FEATURES:
#         continue

#     # ===== VELOCITY =====
#     if prev is None:
#         velocity = np.zeros_like(values)
#     else:
#         velocity = values - prev

#     prev = values

#     # ===== MOTION DETECTION =====
#     flex_motion = np.mean(np.abs(velocity[:5]))
#     imu_motion  = np.mean(np.abs(velocity[5:]))

#     # ===== START DETECT =====
#     if not collecting:
#         if flex_motion > MOTION_THRESHOLD or imu_motion > IMU_THRESHOLD:
#             collecting = True
#             buffer.clear()
#             print("🟢")

#     # ===== COLLECT =====
#     if collecting:
#         buffer.append(values)

#     # ===== PREDICT =====
#     if collecting and len(buffer) == TIMESTEPS:

#         # ❗ KHÔNG flatten nữa
#         sample = np.array(buffer)   # shape (20,17)

#         # ===== NORMALIZE (CHUẨN GIỐNG TRAINING) =====
#         sample = (sample - X_min) / (denominator + 1e-8)

#         # clamp tránh out-of-range
#         sample = np.clip(sample, 0, 1)

#         # reshape cho LSTM
#         sample = sample.reshape(1, TIMESTEPS, FEATURES)

#         pred = model.predict(sample, verbose=0)

#         confidence = np.max(pred)
#         label = le.inverse_transform([np.argmax(pred)])[0]

#         # ===== FILTER CONFIDENCE =====
#         if confidence > CONF_THRESHOLD:
#             print(f"👉 {label} ({confidence:.2f})")

#         # ===== RESET =====
#         buffer.clear()
#         collecting = False







# ======================================================
# REALTIME PREDICTION + GOOGLE TTS (TIẾNG VIỆT)
# ======================================================

# import os
# os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# import time
# import uuid
# import numpy as np
# import joblib
# import serial

# from gtts import gTTS
# from playsound import playsound

# from tensorflow.keras.models import load_model

# # ======================================================
# # LOAD MODEL
# # ======================================================

# model = load_model("../training/model_final.h5")

# X_min = joblib.load("../training/min.save")
# X_max = joblib.load("../training/max.save")
# le = joblib.load("../training/label_encoder.save")
# denominator = joblib.load("../training/denominator.save")

# X_min = np.array(X_min)
# X_max = np.array(X_max)

# # ======================================================
# # GOOGLE TTS
# # ======================================================

# def speak(text):

#     try:

#         filename = f"temp_{uuid.uuid4()}.mp3"

#         tts = gTTS(
#             text=text,
#             lang='vi'
#         )

#         tts.save(filename)

#         playsound(filename)

#         os.remove(filename)

#     except Exception as e:

#         print("TTS Error:", e)

# # ======================================================
# # SERIAL
# # ======================================================

# try:

#     ser = serial.Serial('COM3', 115200)
#     ser.reset_input_buffer()

# except Exception as e:

#     print("❌ Serial Error")
#     print(e)
#     exit()

# # ======================================================
# # CONFIG
# # ======================================================

# TIMESTEPS = 20
# FEATURES = 17

# buffer = []
# prev = None

# # ======================================================
# # THRESHOLD
# # ======================================================

# MOTION_THRESHOLD = 30
# IMU_THRESHOLD = 0.5
# CONF_THRESHOLD = 0.7

# collecting = False

# # ======================================================
# # SPEAK CONTROL
# # ======================================================

# last_label = ""

# print("🔵 System Ready")

# # ======================================================
# # MAIN LOOP
# # ======================================================

# while True:

#     # ======================================================
#     # READ SERIAL
#     # ======================================================

#     line = ser.readline().decode('utf-8', errors='ignore').strip()

#     try:
#         values = np.array(list(map(float, line.split(","))))
#     except:
#         continue

#     if len(values) != FEATURES:
#         continue

#     # ======================================================
#     # VELOCITY
#     # ======================================================

#     if prev is None:
#         velocity = np.zeros_like(values)
#     else:
#         velocity = values - prev

#     prev = values

#     # ======================================================
#     # MOTION DETECTION
#     # ======================================================

#     flex_motion = np.mean(np.abs(velocity[:5]))
#     imu_motion  = np.mean(np.abs(velocity[5:]))

#     # ======================================================
#     # START COLLECTING
#     # ======================================================

#     if not collecting:

#         if flex_motion > MOTION_THRESHOLD or imu_motion > IMU_THRESHOLD:

#             collecting = True
#             buffer.clear()

#             print("🟢 Collecting...")

#     # ======================================================
#     # COLLECT
#     # ======================================================

#     if collecting:
#         buffer.append(values)

#     # ======================================================
#     # PREDICT
#     # ======================================================

#     if collecting and len(buffer) == TIMESTEPS:

#         sample = np.array(buffer)

#         # ======================================================
#         # NORMALIZE
#         # ======================================================

#         sample = (sample - X_min) / (denominator + 1e-8)

#         sample = np.clip(sample, 0, 1)

#         sample = sample.reshape(1, TIMESTEPS, FEATURES)

#         # ======================================================
#         # MODEL PREDICT
#         # ======================================================

#         pred = model.predict(sample, verbose=0)

#         confidence = np.max(pred)

#         label = le.inverse_transform([np.argmax(pred)])[0]

#         # ======================================================
#         # CONFIDENCE FILTER
#         # ======================================================

#         if confidence > CONF_THRESHOLD:

#             print(f"👉 {label} ({confidence:.2f})")

#             # ======================================================
#             # RES = KHÔNG ĐỌC
#             # ======================================================

#             if label == "RES":

#                 last_label = ""

#             else:

#                 # tránh đọc lặp liên tục
#                 if label != last_label:

#                     # thay "_" thành khoảng trắng
#                     speak_text = label.replace("_", " ")

#                     # ======================================================
#                     # SPEAK
#                     # ======================================================

#                     speak(speak_text)

#                     last_label = label

#                     # delay nhỏ
#                     time.sleep(0.3)

#         # ======================================================
#         # RESET
#         # ======================================================

#         buffer.clear()
#         collecting = False











#code predict và TTS trên máy tính 
# import os
# os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# import time
# import uuid
# import numpy as np
# import joblib
# import serial

# from gtts import gTTS
# from playsound import playsound
# from tensorflow.keras.models import load_model

# # ======================================================
# # CẤU HÌNH HỆ THỐNG & BLUETOOTH
# # ======================================================
# BLUETOOTH_PORT = 'COM3' 
# BAUD_RATE = 115200

# TIMESTEPS = 20
# FEATURES = 17

# MOTION_THRESHOLD = 30
# IMU_THRESHOLD = 0.5
# CONF_THRESHOLD = 0.7

# # ======================================================
# # LOAD MODEL & SCALER
# # ======================================================
# print("[HỆ THỐNG] Đang tải Model và Scaler vào bộ nhớ...")
# try:
#     model = load_model("../training/model_final.h5")
    
#     X_min = np.array(joblib.load("../training/min.save"))
#     X_max = np.array(joblib.load("../training/max.save"))
#     le = joblib.load("../training/label_encoder.save")
#     denominator = joblib.load("../training/denominator.save")
    
#     print("✅ Tải Model AI thành công!")
# except Exception as e:
#     print("❌ Lỗi khi tải Model hoặc Scaler:", e)
#     exit()

# # ======================================================
# # GOOGLE TTS (TIẾNG VIỆT)
# # ======================================================
# def speak(text):
#     try:
#         # Tạo tên file random để tránh lỗi file đang bị chiếm dụng
#         filename = f"temp_{uuid.uuid4()}.mp3"
#         tts = gTTS(text=text, lang='vi')
#         tts.save(filename)
#         playsound(filename)
#         os.remove(filename)
#     except Exception as e:
#         print("TTS Error:", e)

# # ======================================================
# # CHƯƠNG TRÌNH CHÍNH
# # ======================================================
# if __name__ == "__main__":
#     print(f"[HỆ THỐNG] Đang kích hoạt cổng {BLUETOOTH_PORT} để tìm kiếm găng tay...")

#     try:
#         # Mở luồng Bluetooth
#         ser = serial.Serial(BLUETOOTH_PORT, BAUD_RATE, timeout=1)
#         time.sleep(2) # Đợi luồng sóng ổn định
#         ser.reset_input_buffer()

#         print("\n" + "="*50)
#         print("ĐÃ KẾT NỐI BLUE VỚI MODEL - SẴN SÀNG DỊCH THỦ NGỮ")
#         print("="*50 + "\n")

#         # Khởi tạo biến theo dõi thuật toán
#         buffer = []
#         prev = None
#         collecting = False
#         last_label = ""

#         # VÒNG LẶP XỬ LÝ REALTIME
#         while True:
#             if ser.in_waiting > 0:
#                 try:
#                     # 1. Đọc dữ liệu từ Bluetooth
#                     line = ser.readline().decode('utf-8', errors='ignore').strip()
#                     values = np.array(list(map(float, line.split(","))))

#                     # Bộ lọc nhiễu gói tin
#                     if len(values) != FEATURES:
#                         continue

#                     # ======================================================
#                     # 2. TÍNH TOÁN VẬN TỐC (VELOCITY)
#                     # ======================================================
#                     if prev is None:
#                         velocity = np.zeros_like(values)
#                     else:
#                         velocity = values - prev

#                     prev = values

#                     # ======================================================
#                     # 3. PHÁT HIỆN CỬ CHỈ ĐỘNG (MOTION DETECTION)
#                     # ======================================================
#                     flex_motion = np.mean(np.abs(velocity[:5]))
#                     imu_motion  = np.mean(np.abs(velocity[5:]))

#                     # Kích hoạt thu thập dữ liệu khi cử chỉ vượt ngưỡng
#                     if not collecting:
#                         if flex_motion > MOTION_THRESHOLD or imu_motion > IMU_THRESHOLD:
#                             collecting = True
#                             buffer.clear()
#                             print("🟢 Đang thu thập cử chỉ...")

#                     # ======================================================
#                     # 4. ĐƯA VÀO BỘ ĐỆM (BUFFER)
#                     # ======================================================
#                     if collecting:
#                         buffer.append(values)

#                     # ======================================================
#                     # 5. DỰ ĐOÁN (PREDICT) & ĐỌC GIỌNG NÓI
#                     # ======================================================
#                     if collecting and len(buffer) == TIMESTEPS:
#                         sample = np.array(buffer)

#                         # Chuẩn hóa mảng dữ liệu
#                         sample = (sample - X_min) / (denominator + 1e-8)
#                         sample = np.clip(sample, 0, 1)
#                         sample = sample.reshape(1, TIMESTEPS, FEATURES)

#                         # Chạy Model dự đoán
#                         pred = model.predict(sample, verbose=0)
#                         confidence = np.max(pred)
#                         label = le.inverse_transform([np.argmax(pred)])[0]

#                         # Lọc độ tin cậy để loại bỏ nhiễu
#                         if confidence > CONF_THRESHOLD:
#                             print(f"👉 Dịch được: {label} (Độ tin cậy: {confidence:.2f})")

#                             # Loại bỏ Label rác (Ví dụ: trạng thái nghỉ RES)
#                             if label == "RES":
#                                 last_label = ""
#                             else:
#                                 # Tránh đọc lặp lại liên tục một từ
#                                 if label != last_label:
#                                     speak_text = label.replace("_", " ")
#                                     speak(speak_text) # Phát âm thanh
#                                     last_label = label
#                                     time.sleep(0.3) # Delay nhỏ để tránh loạn bộ đệm âm thanh

#                         # Hoàn tất 1 Frame, reset luồng để chờ cử chỉ tiếp theo
#                         buffer.clear()
#                         collecting = False

#                 except Exception:
#                     # Bỏ qua các dòng dữ liệu bị đứt gãy trong quá trình truyền Bluetooth
#                     continue

#     except serial.SerialException:
#         print(f"\n[LỖI] Không thể truy cập cổng {BLUETOOTH_PORT}!")
#         print("Hãy chắc chắn mạch đã được cấp nguồn và PuTTY đã được TẮT hoàn toàn.")
#     except KeyboardInterrupt:
#         print("\n[HỆ THỐNG] Ngắt kết nối luồng dữ liệu Bluetooth.")
#         if 'ser' in locals() and ser.is_open:
#             ser.close()











# import os
# os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# import time
# import numpy as np
# import joblib
# import serial

# import firebase_admin
# from firebase_admin import credentials
# from firebase_admin import db
# from tensorflow.keras.models import load_model

# # ======================================================
# # CẤU HÌNH HỆ THỐNG & BLUETOOTH
# # ======================================================
# BLUETOOTH_PORT = 'COM3' 
# BAUD_RATE = 115200

# TIMESTEPS = 20
# FEATURES = 17

# MOTION_THRESHOLD = 30
# IMU_THRESHOLD = 0.5
# CONF_THRESHOLD = 0.7

# # ======================================================
# # KHỞI TẠO FIREBASE REALTIME DATABASE
# # ======================================================
# print("[HỆ THỐNG] Đang kết nối tới Firebase...")
# try:
#     # Đường dẫn tới file JSON quyền Admin bạn vừa tải về
#     cred = credentials.Certificate("serviceAccountKey.json")
    
#     # Sửa lại URL cho đúng địa chỉ Server Châu Á của bạn
#     firebase_admin.initialize_app(cred, {
#         'databaseURL': 'https://nckh-665b3-default-rtdb.asia-southeast1.firebasedatabase.app/'
#     })
    
#     # Tạo node tham chiếu đến gốc database (hoặc thay bằng 'glove_data' nếu muốn vào thư mục con)
#     db_ref = db.reference('/') 
#     print("✅ Kết nối Firebase thành công!")
# except Exception as e:
#     print("❌ Lỗi cấu hình Firebase:", e)
#     print("-> Hãy chắc chắn đã đặt file 'serviceAccountKey.json' cùng thư mục code.")
#     exit()

# # ======================================================
# # LOAD MODEL & SCALER
# # ======================================================
# print("[HỆ THỐNG] Đang tải Model và Scaler vào bộ nhớ...")
# try:
#     model = load_model("../training/model_final.h5")
#     X_min = np.array(joblib.load("../training/min.save"))
#     X_max = np.array(joblib.load("../training/max.save"))
#     le = joblib.load("../training/label_encoder.save")
#     denominator = joblib.load("../training/denominator.save")
    
#     print("✅ Tải Model AI thành công!")
# except Exception as e:
#     print("❌ Lỗi khi tải Model hoặc Scaler:", e)
#     exit()

# # ======================================================
# # CHƯƠNG TRÌNH CHÍNH
# # ======================================================
# if __name__ == "__main__":
#     print(f"[HỆ THỐNG] Đang kích hoạt cổng {BLUETOOTH_PORT} để tìm kiếm găng tay...")

#     try:
#         # Mở luồng Bluetooth
#         ser = serial.Serial(BLUETOOTH_PORT, BAUD_RATE, timeout=1)
#         time.sleep(2) 
#         ser.reset_input_buffer()

#         print("\n" + "="*50)
#         print("ĐÃ KẾT NỐI BLUE VỚI MODEL - SẴN SÀNG ĐẨY FIREBASE")
#         print("="*50 + "\n")

#         buffer = []
#         prev = None
#         collecting = False
#         last_label = ""

#         while True:
#             if ser.in_waiting > 0:
#                 try:
#                     # 1. Đọc dữ liệu từ Bluetooth
#                     line = ser.readline().decode('utf-8', errors='ignore').strip()
#                     values = np.array(list(map(float, line.split(","))))

#                     if len(values) != FEATURES:
#                         continue

#                     # 2. TÍNH TOÁN VẬN TỐC (VELOCITY)
#                     if prev is None:
#                         velocity = np.zeros_like(values)
#                     else:
#                         velocity = values - prev

#                     prev = values

#                     # 3. PHÁT HIỆN CỬ CHỈ ĐỘNG
#                     flex_motion = np.mean(np.abs(velocity[:5]))
#                     imu_motion  = np.mean(np.abs(velocity[5:]))

#                     if not collecting:
#                         if flex_motion > MOTION_THRESHOLD or imu_motion > IMU_THRESHOLD:
#                             collecting = True
#                             buffer.clear()
#                             print("🟢 Đang thu thập cử chỉ...")

#                     # 4. ĐƯA VÀO BỘ ĐỆM (BUFFER)
#                     if collecting:
#                         buffer.append(values)

#                     # 5. DỰ ĐOÁN (PREDICT) & ĐẨY LÊN FIREBASE
#                     if collecting and len(buffer) == TIMESTEPS:
#                         sample = np.array(buffer)

#                         # Chuẩn hóa dữ liệu
#                         sample = (sample - X_min) / (denominator + 1e-8)
#                         sample = np.clip(sample, 0, 1)
#                         sample = sample.reshape(1, TIMESTEPS, FEATURES)

#                         # Chạy Model dự đoán
#                         pred = model.predict(sample, verbose=0)
#                         confidence = np.max(pred)
#                         label = le.inverse_transform([np.argmax(pred)])[0]

#                         # Lọc độ tin cậy để loại bỏ nhiễu
#                         if confidence > CONF_THRESHOLD:
#                             print(f"👉 Dịch được: {label} (Độ tin cậy: {confidence:.2f})")

#                             if label == "RES":
#                                 last_label = ""
#                             else:
#                                 if label != last_label:
#                                     clean_text = label.replace("_", " ")
                                    
#                                     # ======================================================
#                                     # TIẾN HÀNH ĐẨY DỮ LIỆU LÊN FIREBASE REALTIME
#                                     # ======================================================
#                                     try:
#                                         db_ref.update({
#                                             'current_gesture': clean_text,
#                                             'confidence': float(round(confidence, 2)),
#                                             'timestamp': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
#                                         })
#                                         print(f"☁️  Đã đồng bộ lên Firebase: {clean_text}")
#                                     except Exception as firebase_err:
#                                         print(f"❌ Lỗi đẩy Firebase: {firebase_err}")

#                                     last_label = label
#                                     time.sleep(0.1) # Delay rất nhỏ để luồng mạng ổn định

#                         buffer.clear()
#                         collecting = False

#                 except Exception: 
#                     continue

#     except serial.SerialException:
#         print(f"\n[LỖI] Không thể truy cập cổng {BLUETOOTH_PORT}!")
#     except KeyboardInterrupt:
#         print("\n[HỆ THỐNG] Ngắt kết nối luồng dữ liệu.")
#         if 'ser' in locals() and ser.is_open:
#             ser.close()





import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import time
import threading
import numpy as np
import joblib
import serial
import tkinter as tk

from tensorflow.keras.models import load_model

# ======================================================
# CẤU HÌNH SERIAL USB
# ======================================================
SERIAL_PORT = 'COM5'      # Đổi thành COM của ESP32
BAUD_RATE = 115200

TIMESTEPS = 20
FEATURES = 17

MOTION_THRESHOLD = 30
IMU_THRESHOLD = 0.5
CONF_THRESHOLD = 0.7

# ======================================================
# LOAD MODEL
# ======================================================
print("[HỆ THỐNG] Đang tải Model AI...")

try:
    model = load_model("../training/model_final.h5")

    X_min = np.array(joblib.load("../training/min.save"))
    X_max = np.array(joblib.load("../training/max.save"))

    le = joblib.load("../training/label_encoder.save")
    denominator = joblib.load("../training/denominator.save")

    print("✅ Model AI sẵn sàng")
except Exception as e:
    print("❌ Lỗi load model:", e)
    exit()

# ======================================================
# GUI
# ======================================================
root = tk.Tk()
root.title("Smart Glove Sign Language Translator")
root.geometry("1200x350")
root.resizable(True, True)

title_label = tk.Label(
    root,
    text="SMART GLOVE SIGN LANGUAGE TRANSLATOR",
    font=("Arial", 22, "bold")
)
title_label.pack(pady=15)

translated_label = tk.Label(
    root,
    text="",
    font=("Arial", 30),
    wraplength=1100,
    justify="left"
)
translated_label.pack(pady=40)

status_label = tk.Label(
    root,
    text="Status : Waiting...",
    font=("Arial", 12)
)
status_label.pack()

display_text = ""


# ======================================================
# NÚT CLEAR
# ======================================================
def clear_text():
    global display_text

    display_text = ""
    translated_label.config(text="")


clear_button = tk.Button(
    root,
    text="CLEAR",
    font=("Arial", 12, "bold"),
    command=clear_text
)
clear_button.pack(pady=10)


# ======================================================
# LUỒNG NHẬN SERIAL + AI
# ======================================================
def serial_loop():

    global display_text

    print(f"[HỆ THỐNG] Đang kết nối ESP32 qua {SERIAL_PORT}")

    try:
        ser = serial.Serial(
            SERIAL_PORT,
            BAUD_RATE,
            timeout=1
        )

        time.sleep(2)
        ser.reset_input_buffer()

        print("\n" + "=" * 60)
        print("ESP32 ĐÃ KẾT NỐI - SẴN SÀNG DỊCH KÝ HIỆU")
        print("=" * 60 + "\n")

        status_label.config(
            text=f"Status : Connected ({SERIAL_PORT})"
        )

        buffer = []

        prev = None

        collecting = False

        last_label = ""

        while True:

            if ser.in_waiting > 0:

                try:

                    line = (
                        ser.readline()
                        .decode(
                            'utf-8',
                            errors='ignore'
                        )
                        .strip()
                    )

                    values = np.array(
                        list(
                            map(
                                float,
                                line.split(",")
                            )
                        )
                    )

                    if len(values) != FEATURES:
                        continue

                    # ==================================
                    # TÍNH VELOCITY
                    # ==================================
                    if prev is None:
                        velocity = np.zeros_like(values)
                    else:
                        velocity = values - prev

                    prev = values

                    flex_motion = np.mean(
                        np.abs(velocity[:5])
                    )

                    imu_motion = np.mean(
                        np.abs(velocity[5:])
                    )

                    # ==================================
                    # PHÁT HIỆN BẮT ĐẦU CỬ CHỈ
                    # ==================================
                    if not collecting:

                        if (
                            flex_motion > MOTION_THRESHOLD
                            or
                            imu_motion > IMU_THRESHOLD
                        ):

                            collecting = True

                            buffer.clear()

                            print(
                                "🟢 Đang thu thập cử chỉ..."
                            )

                    # ==================================
                    # THU THẬP DỮ LIỆU
                    # ==================================
                    if collecting:
                        buffer.append(values)

                    # ==================================
                    # DỰ ĐOÁN
                    # ==================================
                    if (
                        collecting
                        and
                        len(buffer) == TIMESTEPS
                    ):

                        sample = np.array(buffer)

                        sample = (
                            sample - X_min
                        ) / (
                            denominator + 1e-8
                        )

                        sample = np.clip(
                            sample,
                            0,
                            1
                        )

                        sample = sample.reshape(
                            1,
                            TIMESTEPS,
                            FEATURES
                        )

                        pred = model.predict(
                            sample,
                            verbose=0
                        )

                        confidence = np.max(pred)

                        label = le.inverse_transform(
                            [np.argmax(pred)]
                        )[0]

                        if confidence > CONF_THRESHOLD:

                            print(
                                f"👉 Dịch được: "
                                f"{label} "
                                f"(Độ tin cậy: "
                                f"{confidence:.2f})"
                            )

                            # =====================
                            # RESET CÂU
                            # =====================
                            if label == "RES":

                                display_text = ""

                                translated_label.config(
                                    text=""
                                )

                                last_label = ""

                                print(
                                    "🔄 Đã xóa nội dung"
                                )

                            else:

                                if label != last_label:

                                    clean_text = (
                                        label.replace(
                                            "_",
                                            " "
                                        )
                                    )

                                    display_text += (
                                        clean_text + " "
                                    )

                                    translated_label.config(
                                        text=display_text
                                    )

                                    last_label = label

                                    time.sleep(0.1)

                        buffer.clear()

                        collecting = False

                except Exception:
                    continue

    except serial.SerialException:

        print(
            f"❌ Không mở được "
            f"{SERIAL_PORT}"
        )

        status_label.config(
            text="Status : Serial Error"
        )


# ======================================================
# CHẠY THREAD
# ======================================================
threading.Thread(
    target=serial_loop,
    daemon=True
).start()

# ======================================================
# GUI LOOP
# ======================================================
root.mainloop()
