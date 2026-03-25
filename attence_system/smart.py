import streamlit as st
from deepface import DeepFace
import cv2
import os
import json
from datetime import datetime
import pandas as pd

# -----------------------------
# Setup
# -----------------------------
if not os.path.exists("faces"):
    os.makedirs("faces")

if not os.path.exists("attendance.json"):
    with open("attendance.json", "w") as f:
        json.dump({}, f)

# -----------------------------
# Functions
# -----------------------------

def save_attendance(name):
    with open("attendance.json", "r") as f:
        data = json.load(f)

    today = datetime.now().strftime("%Y-%m-%d")
    time_now = datetime.now().strftime("%H:%M:%S")

    if today not in data:
        data[today] = {}

    # avoid duplicate entry
    if name not in data[today]:
        data[today][name] = time_now

    with open("attendance.json", "w") as f:
        json.dump(data, f, indent=4)


def match_face(frame):
    temp_path = "temp.jpg"
    cv2.imwrite(temp_path, frame)

    for file in os.listdir("faces"):
        known_img = os.path.join("faces", file)

        try:
            result = DeepFace.verify(temp_path, known_img)

            if result["verified"]:
                return file.split(".")[0]
        except:
            continue

    return None


# -----------------------------
# UI
# -----------------------------

st.title("📸 Smart Attendance System (Camera)")

menu = st.sidebar.selectbox("Menu", ["Register Face", "Mark Attendance", "View Report"])

# -----------------------------
# Register
# -----------------------------
if menu == "Register Face":
    name = st.text_input("Enter Name")
    img_file = st.file_uploader("Upload Face", type=["jpg", "png"])

    if st.button("Save"):
        if name and img_file:
            with open(f"faces/{name}.jpg", "wb") as f:
                f.write(img_file.read())
            st.success("Face Registered!")

# -----------------------------
# CAMERA ATTENDANCE
# -----------------------------
elif menu == "Mark Attendance":
    st.header("📸 Camera Attendance")

    img_file = st.camera_input("Take a photo")

    if img_file is not None:
        # Save captured image
        with open("captured.jpg", "wb") as f:
            f.write(img_file.getbuffer())

        st.image("captured.jpg", caption="Captured Image")

        # Match face
        name = None
        for file in os.listdir("faces"):
            known_img = os.path.join("faces", file)

            try:
                result = DeepFace.verify("captured.jpg", known_img, enforce_detection=False)

                if result["verified"]:
                    name = file.split(".")[0]
                    break
            except:
                continue

        if name:
            save_attendance(name)
            st.success(f"✅ {name} marked Present")
        else:
            st.error("❌ Face not recognized")

# -----------------------------
# REPORT
# -----------------------------
elif menu == "View Report":
    with open("attendance.json", "r") as f:
        data = json.load(f)

    records = []
    for date, names in data.items():
        for name, time in names.items():
            records.append([date, name, time])

    df = pd.DataFrame(records, columns=["Date", "Name", "Time"])

    st.dataframe(df)