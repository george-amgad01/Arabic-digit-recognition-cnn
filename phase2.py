# -*- coding: utf-8 -*-
# Phase 2: Custom CNN + OpenCV digit detection + full number pipeline
# المرحلة الثانية: نموذج CNN من الصفر + تقطيع الأرقام + قراءة الرقم كامل
#
# Before running:  python main.py preprocess   (it makes data/processed.npz)
# Run:             python phase2.py

import os
import time
import json
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import matplotlib.pyplot as plt

from segmentation import read_image, segment, crop_digits   # OpenCV digit detection | تقطيع الأرقام

# ---------------- settings | الإعدادات ----------------
TRAIN_MODEL = True    # True = train the CNN now, False = load models/cnn.pt
IMAGE_PATH = ""       # photo of a handwritten number, example "photos/num1.jpg" ("" = skip)
EPOCHS = 15
BATCH_SIZE = 128
LEARNING_RATE = 0.001

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "data", "processed.npz")
MODEL_FILE = os.path.join(BASE_DIR, "models", "cnn.pt")
REPORT_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(os.path.join(BASE_DIR, "models"), exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

ARABIC = "٠١٢٣٤٥٦٧٨٩"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

# ---------------- load the data | تحميل البيانات ----------------
data = np.load(DATA_FILE)
x_train = data["X_train"]
y_train = data["y_train"]
x_valid = data["X_valid"]
y_valid = data["y_valid"]
x_test = data["X_test"]
y_test = data["y_test"]

print("train:", x_train.shape, "valid:", x_valid.shape, "test:", x_test.shape)
print("one image shape:", x_train[0].shape, "label:", y_train[0])


class DigitDataset(Dataset):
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


# ---------------- the Custom CNN | النموذج ----------------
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
        x = self.pool(x)               # 32 -> 16
        x = torch.relu(self.conv2(x))
        x = self.pool(x)               # 16 -> 8
        x = torch.relu(self.conv3(x))
        x = self.pool(x)               # 8 -> 4

        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


model = CNN().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# ---------------- train | التدريب ----------------
if TRAIN_MODEL == True:
    train_losses = []
    train_accs = []
    valid_losses = []
    valid_accs = []
    best_valid_loss = 100000
    start_time = time.time()

    for e in range(EPOCHS):
        model.train()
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

        print(f"Epoch [{e + 1}/{EPOCHS}] - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
              f"Valid Loss: {valid_loss:.4f}, Valid Acc: {valid_acc:.2f}%")

        # keep the best model (lowest validation loss)
        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            torch.save(model.state_dict(), MODEL_FILE)
            print("   best model saved")

    train_time = time.time() - start_time
    print(f"Training time: {train_time:.0f} seconds")

    # save the numbers for the comparison in phase 3 | حفظ النتائج للمرحلة الثالثة
    history = {"train_loss": train_losses, "train_acc": train_accs,
               "valid_loss": valid_losses, "valid_acc": valid_accs, "train_time_s": train_time}
    history_file = open(os.path.join(REPORT_DIR, "cnn_history.json"), "w")
    json.dump(history, history_file)
    history_file.close()

    # loss and accuracy curves | منحنيات الخطأ والدقة
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label="train")
    plt.plot(valid_losses, label="valid")
    plt.title("Loss")
    plt.xlabel("epoch")
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label="train")
    plt.plot(valid_accs, label="valid")
    plt.title("Accuracy %")
    plt.xlabel("epoch")
    plt.legend()
    plt.savefig(os.path.join(REPORT_DIR, "cnn_curves.png"))
    plt.show()

# load the best saved model | تحميل أفضل نموذج
model.load_state_dict(torch.load(MODEL_FILE, map_location=device))
model.eval()
print("model size:", round(os.path.getsize(MODEL_FILE) / 1000000, 2), "MB")

# ---------------- test (only once, at the end) | الاختبار ----------------
correct = 0
total = 0
matrix = np.zeros((10, 10), dtype=int)   # rows = real digit, columns = predicted digit

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        for i in range(labels.size(0)):
            matrix[labels[i].item()][predicted[i].item()] += 1

accuracy = correct / total * 100
print(f"Test Accuracy: {accuracy:.2f}% ({correct}/{total})")

print("Confusion matrix (rows = real, columns = predicted):")
for i in range(10):
    print(i, matrix[i])

# show 10 test images with the prediction | عرض أمثلة
test_images, test_labels = next(iter(test_loader))
with torch.no_grad():
    preds = torch.max(model(test_images.to(device)), 1)[1].cpu()

plt.figure(figsize=(15, 3))
for i in range(10):
    plt.subplot(1, 10, i + 1)
    plt.imshow(test_images[i].squeeze(), cmap="gray")
    color = "green" if preds[i] == test_labels[i] else "red"
    plt.title(f"Actual: {test_labels[i].item()}\nPred: {preds[i].item()}", color=color, fontsize=9)
    plt.axis("off")
plt.show()


# =====================================================================
# Part 2: read a full number from a photo | قراءة الرقم كامل من صورة
# (the OpenCV digit detection is in segmentation.py)
# =====================================================================
def predict_digits(digits):
    numbers = []
    confidences = []
    model.eval()
    with torch.no_grad():
        for d in digits:
            image = torch.from_numpy(d).float() / 255
            image = image.unsqueeze(0).unsqueeze(0).to(device)
            output = model(image)
            probs = torch.softmax(output, dim=1)
            conf, pred = torch.max(probs, 1)
            numbers.append(pred.item())
            confidences.append(conf.item())
    return numbers, confidences


def read_number(path):
    gray = read_image(path)
    binary, boxes, typical = segment(gray)
    if len(boxes) == 0:
        print("no digits found")
        return ""

    digits = crop_digits(binary, boxes, typical)
    numbers, confidences = predict_digits(digits)

    # join the digits in the reading order
    final = ""
    final_arabic = ""
    for n in numbers:
        final += str(n)
        final_arabic += ARABIC[n]

    # draw the result: boxes, crops and predictions
    boxed = cv2.cvtColor(255 - binary, cv2.COLOR_GRAY2RGB)
    for i in range(len(boxes)):
        x, y, w, h = boxes[i]
        cv2.rectangle(boxed, (x, y), (x + w, y + h), (0, 160, 0), 2)
        cv2.putText(boxed, str(i + 1), (x, max(15, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 0, 0), 2)

    plt.figure(figsize=(14, 6))
    plt.subplot(2, 1, 1)
    plt.imshow(boxed)
    plt.title("Detected digits: " + final_arabic + "  (" + final + ")")
    plt.axis("off")
    for i in range(len(digits)):
        plt.subplot(2, len(digits), len(digits) + i + 1)
        plt.imshow(digits[i], cmap="gray")
        if confidences[i] < 0.8:
            color = "red"
        else:
            color = "green"
        plt.title(f"{ARABIC[numbers[i]]} {confidences[i] * 100:.0f}%", color=color, fontsize=9)
        plt.axis("off")
    plt.savefig(os.path.join(REPORT_DIR, "phase2_result.png"))
    plt.show()

    return final


# ---------------- run the full pipeline on a photo | تشغيل على صورة ----------------
if IMAGE_PATH != "":
    result = read_number(IMAGE_PATH)
    print("Predicted number:", result)
else:
    print("Set IMAGE_PATH at the top to read a photo of a handwritten number.")