# # 1. 7/4: Data đã đủ bang chữ cái và 2 dấu sắc , huyền
# # 2. 8/4: Thu lại dấu sắc, huyền và thêm 2 dấu ~, . , bạn khỏe không, chữ I, 
# # thu kĩ lại xin chào, res ( có thể không có res nên các hành động di chuyển nhiều nó quy vào là xc )

# # 3. 10/4: Test lại các chữ cái, hoàn thiện quy trình thêm dấu vào chữ và test  đánh vần 
# # PHẠM VĂN TUẤN, thu thêm các câu nói phổ biến để hoàn thiện. 

# import serial
# import time
# import os

# # ===== CONFIG =====
# PORT = 'COM5'   # 🔥 sửa đúng COM của bạn
# BAUD = 115200
# FILE_NAME = "data_final_added5.csv"

# TIMESTEPS = 20
# FEATURES = 17
# EXPECTED_VALUES = TIMESTEPS * FEATURES  # 340

# # ===== TẠO HEADER =====
# def create_header():
#     headers = []

#     for t in range(TIMESTEPS):
#         headers += [
#             f"f1_t{t}", f"f2_t{t}", f"f3_t{t}", f"f4_t{t}", f"f5_t{t}",
#             f"a1x_t{t}", f"a1y_t{t}", f"a1z_t{t}",
#             f"a2x_t{t}", f"a2y_t{t}", f"a2z_t{t}",
#             f"g1x_t{t}", f"g1y_t{t}", f"g1z_t{t}",
#             f"g2x_t{t}", f"g2y_t{t}", f"g2z_t{t}"
#         ]

#     headers.append("label")
#     return ",".join(headers)

# # ===== TẠO FILE CSV =====
# if not os.path.exists(FILE_NAME):
#     with open(FILE_NAME, "w") as f:
#         f.write(create_header() + "\n")

# # ===== CONNECT SERIAL =====
# ser = serial.Serial(PORT, BAUD, timeout=1)
# time.sleep(2)
# ser.reset_input_buffer()

# print("Connected to ESP32 ✅")

# # ===== MAIN LOOP =====
# while True:
#     input("\nPress ENTER to capture...")

#     # gửi lệnh bắt đầu
#     ser.write(b's')

#     print("Waiting for GO...")

#     # ===== CHỜ GO =====
#     while True:
#         line = ser.readline().decode(errors='ignore').strip()

#         if not line:
#             continue

#         print(">>", line)

#         if "GO" in line:
#             print("\n=== GO! START YOUR GESTURE ===\n")
#             break

#     # ===== NHẬN DATA =====
#     data_line = None

#     while True:
#         line = ser.readline().decode(errors='ignore').strip()

#         if not line:
#             continue

#         print(">>", line)

#         # bỏ boot log / rác
#         if line.count(",") < 50:
#             continue

#         values = line.split(",")

#         if len(values) == EXPECTED_VALUES:
#             data_line = line
#             break
#         else:
#             print(f"⚠️ Sai số lượng: {len(values)} values (expected {EXPECTED_VALUES})")

#     # ===== HIỂN THỊ DATA =====
#     print("\nData received:")
#     print(data_line[:100] + " ...")

#     # ===== NHẬP LABEL =====
#     label = input("Enter label: ")

#     # ===== XÁC NHẬN =====
#     confirm = input("Save? (y/n): ").lower()

#     if confirm == 'y':
#         with open(FILE_NAME, "a") as f:
#             f.write(data_line + "," + label + "\n")

#         print("Done ✅")
#     else:
#         print("Canceled ❌")
        


# đọc số lượng từng label
import pandas as pd
df = pd.read_csv("data_final_VN_AL.csv")

# ==== Config ====
label_col = "label"
label_counts = df[label_col].value_counts()
print("Số sample mỗi label ban đầu:\n", label_counts)






# show giá trị của từng sensor để kiểm tra
# import serial
# import numpy as np

# # ===== CONFIG =====
# PORT = 'COM5'
# BAUD = 115200
# FEATURES = 17

# ser = serial.Serial(PORT, BAUD, timeout=1)
# ser.reset_input_buffer()

# print("Connected ✅\n")

# while True:
#     line = ser.readline().decode('utf-8', errors='ignore').strip()

#     if not line:
#         continue

#     parts = line.split(",")

#     if len(parts) != FEATURES:
#         continue

#     try:
#         values = list(map(float, parts))
#     except:
#         continue

#     # ===== SPLIT FEATURE =====
#     flex = values[:5]
#     acc1 = values[5:8]
#     acc2 = values[8:11]
#     gyro1 = values[11:14]
#     gyro2 = values[14:17]

#     # ===== PRINT ĐẸP =====
#     print("------ FRAME ------")
#     print(f"FLEX  : {[int(f) for f in flex]}")
#     print(f"ACC1  : {[round(x,2) for x in acc1]}")
#     print(f"ACC2  : {[round(x,2) for x in acc2]}")
#     print(f"GYRO1 : {[round(x,3) for x in gyro1]}")
#     print(f"GYRO2 : {[round(x,3) for x in gyro2]}")