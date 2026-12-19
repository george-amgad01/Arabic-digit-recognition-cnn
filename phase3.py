# -*- coding: utf-8 -*-
# Phase 3: Transfer Learning (MobileNetV2) + comparison with the Custom CNN
# المرحلة الثالثة: نقل التعلم (MobileNetV2) + مقارنة مع نموذج CNN
#
# Before running:  python main.py preprocess   and   python phase2.py  (it makes models/cnn.pt)
# Run:             python phase3.py

import os
import time
import json
import copy
import glob
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as f
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
import matplotlib.pyplot as plt

from segmentation import read_image, segment, crop_digits   # SAME segmentation for both models
from main import adbase_info, read_gray, tight_crop, OUT    # to build test numbers from the test digits

# ---------------- settings | الإعدادات ----------------
TRAIN_MODEL = False        # True = train MobileNetV2 now, False = load models/tl.pt
USE_PRETRAINED = True     # True = ImageNet weights (needs internet the first time)
EPOCHS_HEAD = 3           # stage 1: train only the new last layer
EPOCHS_FINE = 7           # stage 2: train the last blocks too
LR_HEAD = 0.001
LR_FINE = 0.0003
BATCH_SIZE = 128
N_NUMBERS = 200           # how many full numbers to build from the test digits
PHOTOS_FOLDER = "photos"  # (optional) your real photos, named like 01012345678.jpg

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "data", "processed.npz")
CNN_FILE = os.path.join(BASE_DIR, "models", "cnn.pt")
TL_FILE = os.path.join(BASE_DIR, "models", "tl.pt")
REPORT_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(os.path.join(BASE_DIR, "models"), exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

# MobileNetV2 was made for 224x224 images. Without a GPU we use 96 (faster).
# حجم الإدخال: 224 مع كرت الشاشة، و96 بدونه (أسرع)
if torch.cuda.is_available():
    TL_SIZE = 224
else:
    TL_SIZE = 96
print("MobileNetV2 input size:", TL_SIZE)

# ---------------- load the data (same as phase 2) | تحميل البيانات ----------------
data = np.load(DATA_FILE)
x_train = data["X_train"]
y_train = data["y_train"]
x_valid = data["X_valid"]
y_valid = data["y_valid"]
x_test = data["X_test"]
y_test = data["y_test"]
print("train:", x_train.shape, "valid:", x_valid.shape, "test:", x_test.shape)


class DigitDataset(Dataset):      # same class as phase2.py
    def __init__(self, images, labels, augment):
        self.images = images
        self.labels = labels
        self.augment = augment
        # small move / turn / zoom only, NO flip (٧ and ٨ look like mirrors)
        self.move = transforms.RandomAffine(degrees=10, translate=(0.08, 0.08), scale=(0.9, 1.1), shear=8)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        image = torch.from_numpy(self.images[i]).float() / 255
        image = image.unsqueeze(0)
        if self.augment == True:
            image = self.move(image)
        return image, int(self.labels[i])


train_loader = DataLoader(DigitDataset(x_train, y_train, True), batch_size=BATCH_SIZE, shuffle=True)
valid_loader = DataLoader(DigitDataset(x_valid, y_valid, False), batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(DigitDataset(x_test, y_test, False), batch_size=BATCH_SIZE, shuffle=False)


class CNN(nn.Module):             # same class as phase2.py (needed to load models/cnn.pt)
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


# ---------------- the Transfer Learning model | نموذج نقل التعلم ----------------
class TLModel(nn.Module):
    def __init__(self, size, pretrained):
        super().__init__()
        # 1) choose the pre-trained model: MobileNetV2 trained on ImageNet
        if pretrained == True:
            try:
                base = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
            except AttributeError:
                base = models.mobilenet_v2(pretrained=True)    # old torchvision
        else:
            base = models.mobilenet_v2()

        # 2) change the last layer: 1000 ImageNet classes -> 10 digits
        base.classifier[1] = nn.Linear(base.last_channel, 10)

        self.base = base
        self.size = size
        # ImageNet normalization numbers | أرقام التطبيع الخاصة بـ ImageNet
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        # 3) prepare the input: our digit is 1 x 32 x 32, MobileNetV2 needs 3 x size x size
        x = x.repeat(1, 3, 1, 1)                                   # gray -> 3 channels
        x = f.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std                             # ImageNet normalization
        return self.base(x)


criterion = nn.CrossEntropyLoss()

# ---------------- train (fine-tune) MobileNetV2 | التدريب ----------------
tl_model = TLModel(TL_SIZE, USE_PRETRAINED).to(device)

train_losses = []
train_accs = []
valid_losses = []
valid_accs = []
best_valid_loss = 100000


def train_stage(model, stage_name, epochs, lr, frozen_until):
    # frozen_until = how many blocks of model.base.features stay frozen (not trained)
    global best_valid_loss

    # the optimizer only gets the layers that are allowed to learn
    params = []
    for p in model.parameters():
        if p.requires_grad == True:
            params.append(p)
    optimizer = optim.Adam(params, lr=lr)

    for e in range(epochs):
        model.train()
        for i in range(frozen_until):
            model.base.features[i].eval()     # keep frozen blocks in eval mode (BatchNorm)

        running_loss = 0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_loss = running_loss / len(train_loader)
        train_acc = correct / total * 100

        # check on the validation set | التحقق
        model.eval()
        valid_loss_sum = 0
        valid_correct = 0
        valid_total = 0

        with torch.no_grad():
            for images, labels in valid_loader:
                images = images.to(device)
                labels = labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                valid_loss_sum += loss.item()
                _, predicted = torch.max(outputs, 1)
                valid_total += labels.size(0)
                valid_correct += (predicted == labels).sum().item()

        valid_loss = valid_loss_sum / len(valid_loader)
        valid_acc = valid_correct / valid_total * 100

        train_losses.append(train_loss)
        train_accs.append(train_acc)
        valid_losses.append(valid_loss)
        valid_accs.append(valid_acc)

        print(f"{stage_name} Epoch [{e + 1}/{epochs}] - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
              f"Valid Loss: {valid_loss:.4f}, Valid Acc: {valid_acc:.2f}%")

        # keep the best model (lowest validation loss)
        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            torch.save(model.state_dict(), TL_FILE)
            print("   best model saved")


if TRAIN_MODEL == True:
    start_time = time.time()
    n_blocks = len(tl_model.base.features)

    # Stage 1: freeze ALL pre-trained blocks, train only the new last layer
    for p in tl_model.base.features.parameters():
        p.requires_grad = False
    train_stage(tl_model, "Stage 1 (new layer only)", EPOCHS_HEAD, LR_HEAD, n_blocks)

    # Stage 2: also train the last blocks of the pre-trained model (small learning rate)
    first_block = 10
    for i in range(first_block, n_blocks):
        for p in tl_model.base.features[i].parameters():
            p.requires_grad = True
    train_stage(tl_model, "Stage 2 (last blocks too)", EPOCHS_FINE, LR_FINE, first_block)

    train_time = time.time() - start_time
    print(f"Training time: {train_time:.0f} seconds")

    history = {"train_loss": train_losses, "train_acc": train_accs,
               "valid_loss": valid_losses, "valid_acc": valid_accs,
               "train_time_s": train_time, "tl_size": TL_SIZE, "head_epochs": EPOCHS_HEAD}
    history_file = open(os.path.join(REPORT_DIR, "tl_history.json"), "w")
    json.dump(history, history_file)
    history_file.close()

# =====================================================================
# Part 2: load both models and test them on the SAME test data
# تحميل النموذجين واختبارهما على نفس بيانات الاختبار
# =====================================================================
if os.path.exists(CNN_FILE) == False:
    print("models/cnn.pt not found. Run phase2.py first.")
    raise SystemExit

cnn_model = CNN().to(device)
cnn_model.load_state_dict(torch.load(CNN_FILE, map_location=device))
cnn_model.eval()

# the MobileNetV2 size must be the one used in training
tl_size_used = TL_SIZE
if os.path.exists(os.path.join(REPORT_DIR, "tl_history.json")):
    file = open(os.path.join(REPORT_DIR, "tl_history.json"))
    tl_history = json.load(file)
    file.close()
    tl_size_used = tl_history["tl_size"]
tl_model = TLModel(tl_size_used, False).to(device)
tl_model.load_state_dict(torch.load(TL_FILE, map_location=device))
tl_model.eval()

model_names = ["Custom CNN", "MobileNetV2"]
model_list = [cnn_model, tl_model]


def test_model(model, loader):
    # returns: loss, accuracy %, confusion matrix (rows = real digit, columns = predicted)
    model.eval()
    loss_sum = 0
    correct = 0
    total = 0
    matrix = np.zeros((10, 10), dtype=int)
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss_sum += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            for i in range(labels.size(0)):
                matrix[labels[i].item()][predicted[i].item()] += 1
    return loss_sum / len(loader), correct / total * 100, matrix


# results[model name][metric name] = value
results = {}
matrices = {}
for name in model_names:
    results[name] = {}

# your own held-out digits (if you added own images in main.py) | صورك المحجوزة للاختبار
own_loader = None
if "own_test" in data.files:
    own_mask = data["own_test"]
    if own_mask.sum() > 0:
        own_loader = DataLoader(DigitDataset(x_test[own_mask], y_test[own_mask], False), batch_size=BATCH_SIZE)

for i in range(2):
    name = model_names[i]
    model = model_list[i]

    loss, acc, matrix = test_model(model, test_loader)
    results[name]["Test loss"] = loss
    results[name]["Test accuracy % (all test digits)"] = acc
    matrices[name] = matrix
    print(f"{name}: test loss {loss:.4f}, test accuracy {acc:.2f}%")

    if own_loader != None:
        loss, acc, matrix = test_model(model, own_loader)
        results[name]["Accuracy % (your own digits)"] = acc

    # most frequent mistakes: (count, real digit, predicted digit)
    mistakes = []
    for r in range(10):
        for c in range(10):
            if r != c and matrices[name][r][c] > 0:
                mistakes.append((int(matrices[name][r][c]), r, c))
    mistakes = sorted(mistakes, reverse=True)
    print("   most frequent mistakes (count, real -> predicted):", mistakes[:5])

    # model size and number of parameters
    size_file = CNN_FILE
    if i == 1:
        size_file = TL_FILE
    results[name]["Model size (MB)"] = os.path.getsize(size_file) / 1000000
    n_params = 0
    for p in model.parameters():
        n_params += p.numel()
    results[name]["Parameters"] = n_params

# training time and curves from the saved history files
histories = {}
for name, file_name in [("Custom CNN", "cnn_history.json"), ("MobileNetV2", "tl_history.json")]:
    path = os.path.join(REPORT_DIR, file_name)
    if os.path.exists(path):
        file = open(path)
        histories[name] = json.load(file)
        file.close()
        results[name]["Training time (s)"] = histories[name]["train_time_s"]
        results[name]["Epochs"] = len(histories[name]["train_loss"])


# ---------------- inference time | زمن التنبؤ ----------------
def time_one_digit(model, dev, runs=100):
    # average time (milliseconds) to classify ONE digit image
    model = copy.deepcopy(model).to(dev)
    model.eval()
    x = torch.rand(1, 1, 32, 32).to(dev)
    with torch.no_grad():
        for i in range(10):
            model(x)                       # warm up
        if dev.type == "cuda":
            torch.cuda.synchronize()
        start = time.time()
        for i in range(runs):
            model(x)
        if dev.type == "cuda":
            torch.cuda.synchronize()
    return (time.time() - start) / runs * 1000


for i in range(2):
    name = model_names[i]
    results[name]["Time per digit CPU (ms)"] = time_one_digit(model_list[i], torch.device("cpu"))
    if torch.cuda.is_available():
        results[name]["Time per digit GPU (ms)"] = time_one_digit(model_list[i], torch.device("cuda"))


# =====================================================================
# Part 3: full numbers (same segmentation for both models)
# الأرقام الكاملة (نفس التقطيع للنموذجين)
# =====================================================================
def read_digits(model, digits):
    # classify all the digit crops of one number and join them
    if len(digits) == 0:
        return ""
    batch = torch.from_numpy(np.array(digits)).float() / 255
    batch = batch.unsqueeze(1).to(device)
    model.eval()
    with torch.no_grad():
        outputs = model(batch)
        _, predicted = torch.max(outputs, 1)
    text = ""
    for p in predicted.cpu().numpy():
        text += str(int(p))
    return text


# build full numbers from the ORIGINAL-size test digits (dataset/test/<digit>/*.bmp)
bg_light, ref_h = adbase_info()
test_files = []
for d in range(10):
    test_files.append(sorted(glob.glob(os.path.join(str(OUT), "test", str(d), "*.bmp"))))

rng = np.random.default_rng(123)


def stitch(crops, rng):
    # put the digits side by side on a paper (dark digits on light background)
    max_h = 0
    total_w = 0
    for c in crops:
        if c.shape[0] > max_h:
            max_h = c.shape[0]
        total_w += c.shape[1]
    gaps = []                 # the gap between digits depends on the TALLEST digit
    for c in crops:
        gaps.append(int(rng.uniform(0.25, 0.6) * max_h))
    pad = int(0.4 * max_h)
    canvas = np.zeros((max_h + 2 * pad, total_w + sum(gaps) + 2 * pad), dtype=np.uint8)
    x = pad
    for i in range(len(crops)):
        h, w = crops[i].shape
        y = pad + (max_h - h) // 2 + int(rng.uniform(-0.06, 0.06) * max_h)
        canvas[y:y + h, x:x + w] = np.maximum(canvas[y:y + h, x:x + w], crops[i])
        x = x + w + gaps[i]
    return 255 - canvas


base_numbers = []        # list of (true number text, paper image)
for n in range(N_NUMBERS):
    length = int(rng.integers(6, 12))
    text = ""
    crops = []
    for k in range(length):
        d = int(rng.integers(0, 10))
        path = test_files[d][int(rng.integers(0, len(test_files[d])))]
        gray = read_gray(path)
        ink = np.zeros(gray.shape, dtype=np.uint8)
        if bg_light == True:
            ink[gray < 128] = 255
        else:
            ink[gray >= 128] = 255
        crops.append(tight_crop(ink))
        text += str(d)
    base_numbers.append((text, stitch(crops, rng)))
print("built", len(base_numbers), "test numbers from the test digits")


def tilt_image(img, angle):
    h, w = img.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    new_w = int(h * abs(M[0, 1]) + w * abs(M[0, 0]))
    new_h = int(h * abs(M[0, 0]) + w * abs(M[0, 1]))
    M[0, 2] += new_w / 2 - w / 2
    M[1, 2] += new_h / 2 - h / 2
    return cv2.warpAffine(img, M, (new_w, new_h), borderValue=255)


def apply_condition(img, name, rng):
    if name == "clean":
        return img
    if name == "tilt -8":
        return tilt_image(img, -8)
    if name == "tilt +8":
        return tilt_image(img, 8)
    if name == "blur":
        return cv2.GaussianBlur(img, (0, 0), 2.0)
    if name == "noise":
        noisy = img.astype(np.float32) + rng.normal(0, 25, img.shape)
        return np.clip(noisy, 0, 255).astype(np.uint8)
    if name == "shadow":
        h, w = img.shape
        shade = np.linspace(0.55, 1.0, w).reshape(1, w)
        return (img.astype(np.float32) * shade).astype(np.uint8)
    return img


conditions = ["clean", "tilt -8", "tilt +8", "blur", "noise", "shadow"]
number_acc = {"Custom CNN": [], "MobileNetV2": []}     # one value per condition
seg_rate = []

print("\nFull number accuracy (the whole number must be 100% correct):")
for cond in conditions:
    ok_cnn = 0
    ok_tl = 0
    seg_ok = 0
    for text, img in base_numbers:
        test_img = apply_condition(img, cond, rng)
        binary, boxes, typical = segment(test_img)       # same crops for both models
        digits = crop_digits(binary, boxes, typical)
        if len(boxes) == len(text):
            seg_ok += 1
        if read_digits(cnn_model, digits) == text:
            ok_cnn += 1
        if read_digits(tl_model, digits) == text:
            ok_tl += 1
    n = len(base_numbers)
    number_acc["Custom CNN"].append(ok_cnn / n * 100)
    number_acc["MobileNetV2"].append(ok_tl / n * 100)
    seg_rate.append(seg_ok / n * 100)
    print(f"  {cond:8s} Custom CNN {ok_cnn / n * 100:6.1f}% | MobileNetV2 {ok_tl / n * 100:6.1f}% | "
          f"digits found correctly {seg_ok / n * 100:6.1f}%")

for name in model_names:
    results[name]["Number accuracy % (clean)"] = number_acc[name][0]
    total = 0
    for v in number_acc[name]:
        total += v
    results[name]["Number accuracy % (average of all conditions)"] = total / len(conditions)

# time to read one full number: segmentation + crops + classification
for i in range(2):
    start = time.time()
    count = 0
    for text, img in base_numbers[:40]:
        binary, boxes, typical = segment(img)
        digits = crop_digits(binary, boxes, typical)
        read_digits(model_list[i], digits)
        count += 1
    if device.type == "cuda":
        torch.cuda.synchronize()
    results[model_names[i]]["Time per full number (ms, " + device.type + ")"] = (time.time() - start) / count * 1000

# your real photos (optional) | صورك الحقيقية
if os.path.isdir(os.path.join(BASE_DIR, PHOTOS_FOLDER)):
    photo_files = sorted(glob.glob(os.path.join(BASE_DIR, PHOTOS_FOLDER, "*.jpg")) +
                         glob.glob(os.path.join(BASE_DIR, PHOTOS_FOLDER, "*.png")))
    photo_ok = {"Custom CNN": 0, "MobileNetV2": 0}
    photo_total = 0
    print("\nYour real photos:")
    for path in photo_files:
        true_text = os.path.basename(path).split("_")[0].split(".")[0]
        if true_text.isdigit() == False:
            continue
        binary, boxes, typical = segment(read_image(path))
        digits = crop_digits(binary, boxes, typical)
        pred_cnn = read_digits(cnn_model, digits)
        pred_tl = read_digits(tl_model, digits)
        photo_total += 1
        if pred_cnn == true_text:
            photo_ok["Custom CNN"] += 1
        if pred_tl == true_text:
            photo_ok["MobileNetV2"] += 1
        print(f"  real {true_text} | CNN {pred_cnn} | MobileNetV2 {pred_tl}")
    if photo_total > 0:
        for name in model_names:
            results[name][f"Number accuracy % (your {photo_total} real photos)"] = photo_ok[name] / photo_total * 100

# =====================================================================
# Part 4: the comparison report | تقرير المقارنة
# =====================================================================
lines = []
lines.append("COMPARISON REPORT: Custom CNN vs MobileNetV2 (transfer learning)")
lines.append("")
lines.append(f"{'Metric':55s} {'Custom CNN':>14s} {'MobileNetV2':>14s}")
lines.append("-" * 85)
metric_names = []
for name in model_names:
    for m in results[name]:
        if m not in metric_names:
            metric_names.append(m)
for m in metric_names:
    values = []
    for name in model_names:
        if m in results[name]:
            v = results[name][m]
            if m == "Parameters" or m == "Epochs":
                values.append(f"{int(v):,}")
            else:
                values.append(f"{v:.3f}")
        else:
            values.append("-")
    lines.append(f"{m:55s} {values[0]:>14s} {values[1]:>14s}")

lines.append("")
lines.append("Who is better in each metric:")


def better(metric, higher_is_better):
    if metric not in results["Custom CNN"] or metric not in results["MobileNetV2"]:
        return
    a = results["Custom CNN"][metric]
    b = results["MobileNetV2"][metric]
    if a == b:
        winner = "equal"
    elif (a > b) == higher_is_better:
        winner = "Custom CNN"
    else:
        winner = "MobileNetV2"
    lines.append(f"  {metric}: {winner}")


better("Test accuracy % (all test digits)", True)
better("Accuracy % (your own digits)", True)
better("Test loss", False)
better("Number accuracy % (clean)", True)
better("Number accuracy % (average of all conditions)", True)
better("Training time (s)", False)
better("Model size (MB)", False)
better("Time per digit CPU (ms)", False)
better("Time per full number (ms, " + device.type + ")", False)

lines.append("")
lines.append("Number accuracy for each condition (%):")
for k in range(len(conditions)):
    lines.append(f"  {conditions[k]:8s} Custom CNN {number_acc['Custom CNN'][k]:6.1f} | "
                 f"MobileNetV2 {number_acc['MobileNetV2'][k]:6.1f} | digits found correctly {seg_rate[k]:6.1f}")

report_text = "\n".join(lines)
print("\n" + report_text)
report_file = open(os.path.join(REPORT_DIR, "comparison.txt"), "w", encoding="utf-8")
report_file.write(report_text)
report_file.close()

# ---------------- charts | الرسوم ----------------
plt.figure(figsize=(15, 4))

plt.subplot(1, 3, 1)
for name in model_names:
    if name in histories:
        plt.plot(histories[name]["train_loss"], "--", label=name + " train")
        plt.plot(histories[name]["valid_loss"], label=name + " valid")
plt.title("Loss during training")
plt.xlabel("epoch")
plt.legend()

plt.subplot(1, 3, 2)
for name in model_names:
    if name in histories:
        plt.plot(histories[name]["valid_acc"], label=name)
plt.title("Validation accuracy %")
plt.xlabel("epoch")
plt.legend()

plt.subplot(1, 3, 3)
positions = np.arange(len(conditions))
plt.bar(positions - 0.2, number_acc["Custom CNN"], 0.4, label="Custom CNN")
plt.bar(positions + 0.2, number_acc["MobileNetV2"], 0.4, label="MobileNetV2")
plt.xticks(positions, conditions, rotation=30)
plt.title("Full number accuracy %")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "comparison_charts.png"))
plt.show()

plt.figure(figsize=(12, 3.5))
small_metrics = ["Training time (s)", "Model size (MB)", "Time per digit CPU (ms)"]
for k in range(3):
    plt.subplot(1, 3, k + 1)
    values = []
    for name in model_names:
        if small_metrics[k] in results[name]:
            values.append(results[name][small_metrics[k]])
        else:
            values.append(0)
    plt.bar(model_names, values, color=["tab:blue", "tab:orange"])
    plt.title(small_metrics[k])
plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "comparison_cost.png"))
plt.show()

# confusion matrices of both models | مصفوفة الأخطاء
plt.figure(figsize=(11, 5))
for i in range(2):
    plt.subplot(1, 2, i + 1)
    plt.imshow(matrices[model_names[i]], cmap="Blues")
    plt.title(model_names[i] + " (rows = real, columns = predicted)")
    plt.xticks(range(10))
    plt.yticks(range(10))
    for r in range(10):
        for c in range(10):
            plt.text(c, r, matrices[model_names[i]][r][c], ha="center", va="center", fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "comparison_confusion.png"))
plt.show()
print("Saved: reports/comparison.txt and the charts in the reports folder")