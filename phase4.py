# -*- coding: utf-8 -*-
# Phase 4: Live camera recognition of handwritten Arabic-Indic numbers
# المرحلة الرابعة: التعرف المباشر على الأرقام العربية المكتوبة بخط اليد من الكاميرا
#
# Before running:  python phase2.py   (makes models/cnn.pt)   and optionally   python phase3.py
# Run:             python phase4.py
#
# Keys | الأزرار:
#   SPACE = capture the current frame and show the detailed result | التقاط الصورة
#   M     = switch between the Custom CNN and MobileNetV2          | تبديل النموذج
#   Q     = quit                                                   | خروج
#
# How to use:
#   1) write the number BIG with a dark pen on white paper (each digit about 2-3 cm tall),
#      leave a clear gap between the digits
#   2) hold the paper so the number is inside the green rectangle, with good light
#   3) do NOT use a mirrored camera view (the digits would be mirrored)

import os
import time
import json
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as f
from torchvision import models

from segmentation import segment, crop_digits   # SAME segmentation as phase 2 and phase 3

try:
    from PIL import Image, ImageDraw, ImageFont   # only used to draw the Arabic digits on the video
    pil_ok = True
except ImportError:
    pil_ok = False

# ---------------- settings | الإعدادات ----------------
# 0 = the laptop webcam, 1 or 2 = a second camera / a phone used as a webcam (DroidCam, Iriun)
# or the video address of a phone app, example: "http://192.168.1.5:8080/video"
# or the path of a video file, example: "demo.mp4"
CAMERA_SOURCE = 0
USE_ROI = True          # True = read only the green rectangle (faster and cleaner)
PROCESS_EVERY = 3       # recognize one frame out of every 3 frames (keeps the video smooth)
SMOOTH_FRAMES = 7       # the shown number = the most common result of the last 7 recognitions
MIN_VOTES = 3           # ... and it must appear at least 3 times
MIN_CONFIDENCE = 0.60   # a digit under this confidence is shown as "?"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CNN_FILE = os.path.join(BASE_DIR, "models", "cnn.pt")
TL_FILE = os.path.join(BASE_DIR, "models", "tl.pt")
REPORT_DIR = os.path.join(BASE_DIR, "reports")
CAPTURE_DIR = os.path.join(BASE_DIR, "captures")
os.makedirs(CAPTURE_DIR, exist_ok=True)

ARABIC = "٠١٢٣٤٥٦٧٨٩"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

# a font that has the Arabic-Indic digits | خط يدعم الأرقام العربية
FONT_FILE = ""
for path in ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/tahoma.ttf", "C:/Windows/Fonts/segoeui.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
    if os.path.exists(path) and FONT_FILE == "":
        FONT_FILE = path


# ---------------- the models (same classes as phase 2 and phase 3) ----------------
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)

        self.pool = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear(64 * 4 * 4, 128)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = self.pool(x)
        x = torch.relu(self.conv2(x))
        x = self.pool(x)
        x = torch.relu(self.conv3(x))
        x = self.pool(x)

        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class TLModel(nn.Module):
    def __init__(self, size):
        super().__init__()
        base = models.mobilenet_v2()
        base.classifier[1] = nn.Linear(base.last_channel, 10)
        self.base = base
        self.size = size
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = x.repeat(1, 3, 1, 1)
        x = f.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        return self.base(x)


# ---------------- load the trained models | تحميل النماذج ----------------
model_names = []
model_list = []

if os.path.exists(CNN_FILE):
    cnn_model = CNN().to(device)
    cnn_model.load_state_dict(torch.load(CNN_FILE, map_location=device))
    cnn_model.eval()
    model_names.append("Custom CNN")
    model_list.append(cnn_model)

if os.path.exists(TL_FILE):
    tl_size = 96
    history_path = os.path.join(REPORT_DIR, "tl_history.json")
    if os.path.exists(history_path):
        file = open(history_path)
        tl_size = json.load(file)["tl_size"]
        file.close()
    tl_model = TLModel(tl_size).to(device)
    tl_model.load_state_dict(torch.load(TL_FILE, map_location=device))
    tl_model.eval()
    model_names.append("MobileNetV2")
    model_list.append(tl_model)

if len(model_list) == 0:
    print("No trained model found in the models folder. Run phase2.py first.")
    raise SystemExit
current = 0
print("models loaded:", model_names)


# ---------------- recognition functions | دوال التعرف ----------------
def predict_digits(model, digits):
    # classify all the digit crops of one frame in one batch
    batch = torch.from_numpy(np.array(digits)).float() / 255
    batch = batch.unsqueeze(1).to(device)
    model.eval()
    with torch.no_grad():
        outputs = model(batch)
        probs = torch.softmax(outputs, dim=1)
        confs, predicted = torch.max(probs, 1)
    numbers = []
    confidences = []
    for i in range(len(digits)):
        numbers.append(int(predicted[i].item()))
        confidences.append(float(confs[i].item()))
    return numbers, confidences


def pad_width(image, width):
    # make an image wider with white space (to stack images with different widths)
    h, w = image.shape[:2]
    if w >= width:
        return image
    canvas = np.full((h, width, 3), 255, dtype=np.uint8)
    canvas[0:h, 0:w] = image
    return canvas


def make_result_image(binary, boxes, digits, numbers, confidences):
    # top: the processed image with the detected boxes, bottom: each digit crop with its prediction
    top = cv2.cvtColor(255 - binary, cv2.COLOR_GRAY2BGR)
    for i in range(len(boxes)):
        x, y, w, h = boxes[i]
        cv2.rectangle(top, (x, y), (x + w, y + h), (0, 160, 0), 2)
        cv2.putText(top, str(i + 1), (x, max(15, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 0, 0), 2)
    scale = 800 / top.shape[1]
    top = cv2.resize(top, (800, max(1, int(top.shape[0] * scale))))

    cell = 80
    count = len(digits)
    strip = np.full((cell + 30, max(800, count * cell), 3), 255, dtype=np.uint8)
    for i in range(count):
        crop = cv2.resize(digits[i], (cell, cell), interpolation=cv2.INTER_NEAREST)
        crop = cv2.cvtColor(255 - crop, cv2.COLOR_GRAY2BGR)
        strip[0:cell, i * cell:(i + 1) * cell] = crop
        label = str(numbers[i]) + "  " + str(int(confidences[i] * 100)) + "%"
        if confidences[i] < MIN_CONFIDENCE:
            color = (0, 0, 220)
        else:
            color = (0, 140, 0)
        cv2.putText(strip, label, (i * cell + 5, cell + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    width = max(top.shape[1], strip.shape[1])
    return np.vstack([pad_width(top, width), pad_width(strip, width)])


def no_digits_image():
    image = np.full((120, 800, 3), 255, dtype=np.uint8)
    cv2.putText(image, "no digits found", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 200), 2)
    return image


def get_roi(frame):
    # the green rectangle: where the number must be | المستطيل الأخضر
    h, w = frame.shape[:2]
    if USE_ROI == True:
        return int(w * 0.08), int(h * 0.30), int(w * 0.92), int(h * 0.70)
    return 0, 0, w, h


def process_frame(frame, model):
    # frame -> gray -> (ROI) -> segmentation -> digit crops -> model -> number
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    x1, y1, x2, y2 = get_roi(frame)
    part = gray[y1:y2, x1:x2]

    binary, boxes, typical = segment(part)
    if len(boxes) == 0:
        return "", no_digits_image(), [], []

    digits = crop_digits(binary, boxes, typical)
    numbers, confidences = predict_digits(model, digits)

    text = ""
    for i in range(len(numbers)):
        if confidences[i] >= MIN_CONFIDENCE:
            text += str(numbers[i])
        else:
            text += "?"
    return text, make_result_image(binary, boxes, digits, numbers, confidences), numbers, confidences


def most_common(items):
    # smoothing: the result that appears most in the last recognitions
    counts = {}
    for t in items:
        if t != "":
            if t in counts:
                counts[t] += 1
            else:
                counts[t] = 1
    best = ""
    best_count = 0
    for t in counts:
        if counts[t] > best_count:
            best = t
            best_count = counts[t]
    if best_count >= MIN_VOTES:
        return best
    return ""


def to_arabic(text):
    result = ""
    for c in text:
        if c.isdigit():
            result += ARABIC[int(c)]
        else:
            result += c
    return result


def draw_arabic(frame, text, position, size, color):
    # cv2.putText cannot draw Arabic digits, so we use PIL when a font is available
    if pil_ok == False or FONT_FILE == "":
        return frame
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(FONT_FILE, size)
    draw.text(position, text, font=font, fill=(color[2], color[1], color[0]))
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def open_camera():
    if isinstance(CAMERA_SOURCE, int) and os.name == "nt":
        cap = cv2.VideoCapture(CAMERA_SOURCE, cv2.CAP_DSHOW)    # faster on Windows
    else:
        cap = cv2.VideoCapture(CAMERA_SOURCE)
    return cap


# ---------------- the live camera loop | الحلقة الرئيسية ----------------
cap = open_camera()
if cap.isOpened() == False:
    print("Cannot open the camera:", CAMERA_SOURCE)
    print("Try CAMERA_SOURCE = 1 or 2, or close other programs that use the camera.")
    raise SystemExit

frame_count = 0
recent = []                # the last recognitions (for smoothing)
shown_text = ""
result_image = no_digits_image()
process_ms = 0
capture_count = 0

while True:
    ok, frame = cap.read()
    if ok == False:
        print("Cannot read a frame (camera stopped or the video ended).")
        break
    frame_count += 1

    # recognize one frame out of every PROCESS_EVERY frames
    if frame_count % PROCESS_EVERY == 0:
        start = time.time()
        text, result_image, numbers, confidences = process_frame(frame, model_list[current])
        process_ms = (time.time() - start) * 1000
        recent.append(text)
        if len(recent) > SMOOTH_FRAMES:
            recent.pop(0)
        shown_text = most_common(recent)

    # draw the live window
    display = frame.copy()
    x1, y1, x2, y2 = get_roi(frame)
    cv2.rectangle(display, (x1, y1), (x2, y2), (0, 200, 0), 2)
    if shown_text != "":
        cv2.putText(display, "Number: " + shown_text, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        display = draw_arabic(display, to_arabic(shown_text), (10, 45), 44, (0, 0, 255))
    else:
        cv2.putText(display, "Show a number inside the green box", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    info = model_names[current] + " | " + str(int(process_ms)) + " ms | SPACE capture  M model  Q quit"
    cv2.putText(display, info, (10, display.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    cv2.imshow("Camera", display)
    cv2.imshow("Processed digits", result_image)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

    if key == ord("m"):
        current = current + 1
        if current >= len(model_list):
            current = 0
        recent = []
        shown_text = ""
        print("model:", model_names[current])

    if key == ord(" "):
        # capture: process this exact frame, save it, and show the detailed result
        capture_count += 1
        text, detail_image, numbers, confidences = process_frame(frame, model_list[current])
        photo_path = os.path.join(CAPTURE_DIR, "capture_" + str(capture_count) + ".jpg")
        result_path = os.path.join(CAPTURE_DIR, "result_" + str(capture_count) + ".png")
        cv2.imwrite(photo_path, frame)
        cv2.imwrite(result_path, detail_image)
        print("Captured number:", text, "(" + to_arabic(text) + ")  model:", model_names[current])
        print("   saved:", photo_path)
        cv2.imshow("Captured result", detail_image)

cap.release()
cv2.destroyAllWindows()
print("Done.")
