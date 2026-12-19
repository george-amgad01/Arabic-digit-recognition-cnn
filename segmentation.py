# -*- coding: utf-8 -*-
# Segmentation: find the digits of a handwritten number in a photo with OpenCV
# تقطيع الأرقام: إيجاد كل رقم في صورة الرقم المكتوب بخط اليد
#
# Used by phase2.py and phase3.py, so BOTH models get exactly the same
# image processing and the same digit crops (fair comparison).
# يستخدمه phase2.py و phase3.py حتى يأخذ النموذجان نفس المعالجة ونفس الأرقام المقطوعة.

import os
import glob
import numpy as np
import cv2

from main import prep_digit   # the SAME resize used on the training images | نفس تجهيز صور التدريب
from main import adbase_info, read_gray, tight_crop, OUT   # to measure the pen width of the training digits


def read_image(path):
    # imdecode works with Arabic / long Windows paths
    file_data = np.fromfile(path, dtype=np.uint8)
    gray = cv2.imdecode(file_data, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        print("cannot read the image:", path)
    return gray


def make_binary(gray):
    # dark pen on light paper  ->  white digit on black background
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    h, w = blur.shape

    # remove the shadow: divide the image by its background (median of a big window)
    s = max(1, min(h, w) // 150)
    small = cv2.resize(blur, (max(1, w // s), max(1, h // s)))
    k = min(small.shape) // 3      # window = one third of the photo
    if k % 2 == 0:
        k = k + 1                  # medianBlur needs an odd size
    if k < 5:
        k = 5
    background = cv2.medianBlur(small, k)
    background = cv2.resize(background, (w, h))
    ratio = blur.astype(np.float32) / np.maximum(background.astype(np.float32), 1)
    ratio = (np.clip(ratio, 0, 1) * 255).astype(np.uint8)

    # Otsu threshold. The limit (235) keeps blank paper from giving noise, but it is high
    # enough to keep a thin or faint pen (ink only 10-20% darker than the paper).
    # الحد 235 يسمح بقلم رفيع أو باهت
    thr, _ = cv2.threshold(ratio, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if thr > 235:
        thr = 235
    binary = np.zeros(ratio.shape, dtype=np.uint8)
    binary[ratio <= thr] = 255
    return binary


def box_area(b):
    return b[2] * b[3]


def typical_height(boxes):
    # typical digit height = median height of the tall boxes (the small dot of 0 is not counted)
    max_h = 0
    for b in boxes:
        if b[3] > max_h:
            max_h = b[3]
    tall = []
    for b in boxes:
        if b[3] >= 0.4 * max_h:
            tall.append(b[3])
    return float(np.median(tall))


def join_close_boxes(boxes, gap):
    # a thin pen breaks one digit into several pieces: join the pieces that are close to each other
    # (digits are separated by bigger gaps) | ضم أجزاء الرقم الواحد المتقاربة
    changed = True
    while changed == True:
        changed = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a = boxes[i]
                b = boxes[j]
                gap_x = max(a[0], b[0]) - min(a[0] + a[2], b[0] + b[2])
                gap_y = max(a[1], b[1]) - min(a[1] + a[3], b[1] + b[3])
                if gap_x <= gap and gap_y <= gap:
                    x1 = min(a[0], b[0])
                    y1 = min(a[1], b[1])
                    x2 = max(a[0] + a[2], b[0] + b[2])
                    y2 = max(a[1] + a[3], b[1] + b[3])
                    boxes[i] = [x1, y1, x2 - x1, y2 - y1]
                    boxes.pop(j)
                    changed = True
                    break
            if changed == True:
                break
    return boxes


def find_boxes(binary):
    img_h, img_w = binary.shape
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        # ignore the tiny specks of noise
        if max(w, h) >= 0.02 * min(img_h, img_w):
            boxes.append([x, y, w, h])

    if len(boxes) == 0:
        return [], 0
    if len(boxes) > 80:
        boxes = sorted(boxes, key=box_area, reverse=True)[:80]   # very noisy image: keep the biggest

    # 1) join the pieces of one digit, then measure the typical digit height
    typical = typical_height(boxes)
    boxes = join_close_boxes(boxes, 0.2 * typical)
    typical = typical_height(boxes)

    # nothing big enough to be a handwritten digit
    if typical < 0.06 * min(img_h, img_w):
        return [], 0

    # 2) remove noise: keep a box only if it is big enough (the dot of 0 is kept)
    kept = []
    for b in boxes:
        big_side = max(b[2], b[3])
        if big_side >= 0.12 * typical and b[2] <= 2.5 * typical:
            kept.append(b)

    # 3) sort the boxes from left to right (digits are read left to right)
    for i in range(len(kept)):
        for j in range(len(kept) - 1 - i):
            if kept[j][0] > kept[j + 1][0]:
                temp = kept[j]
                kept[j] = kept[j + 1]
                kept[j + 1] = temp

    # 4) if one digit was broken into two parts (same place from left to right), join them
    merged = []
    for b in kept:
        if len(merged) == 0:
            merged.append(b)
        else:
            p = merged[-1]
            left = max(p[0], b[0])
            right = min(p[0] + p[2], b[0] + b[2])
            overlap = right - left
            smaller = min(p[2], b[2])
            if overlap > 0.6 * smaller:
                x1 = min(p[0], b[0])
                y1 = min(p[1], b[1])
                x2 = max(p[0] + p[2], b[0] + b[2])
                y2 = max(p[1] + p[3], b[1] + b[3])
                merged[-1] = [x1, y1, x2 - x1, y2 - y1]
            else:
                merged.append(b)

    return merged, typical


def rotate_image(gray, angle):
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos = abs(M[0, 0])
    sin = abs(M[0, 1])
    new_w = int(h * sin + w * cos)
    new_h = int(h * cos + w * sin)
    M[0, 2] += new_w / 2 - w / 2
    M[1, 2] += new_h / 2 - h / 2
    return cv2.warpAffine(gray, M, (new_w, new_h), borderMode=cv2.BORDER_REPLICATE)


def segment(gray):
    # make a very big photo smaller
    h, w = gray.shape
    if max(h, w) > 1600:
        f = 1600 / max(h, w)
        gray = cv2.resize(gray, (int(w * f), int(h * f)))

    binary = make_binary(gray)
    boxes, typical = find_boxes(binary)

    # if the line of digits is tilted, rotate the photo and try again
    if len(boxes) >= 3:
        xs = []
        ys = []
        for b in boxes:
            xs.append(b[0] + b[2] / 2)
            ys.append(b[1] + b[3] / 2)
        slope = np.polyfit(xs, ys, 1)[0]
        angle = np.degrees(np.arctan(slope))
        if abs(angle) >= 1 and abs(angle) <= 20:
            gray = rotate_image(gray, angle)
            binary = make_binary(gray)
            boxes, typical = find_boxes(binary)

    return binary, boxes, typical


def stroke_width(crop):
    # estimate the pen width (in pixels) of a white digit: distance to the background
    dist = cv2.distanceTransform(crop, cv2.DIST_L2, 3)
    values = dist[dist > 0]
    if len(values) == 0:
        return 0.0
    return 2.0 * float(np.percentile(values, 90))


target_ratio = 0   # pen width / digit height of the training digits (measured once)


def get_target_ratio():
    # measure the pen width of the ADBase training digits: the model learned THIS thickness
    global target_ratio
    if target_ratio > 0:
        return target_ratio
    target_ratio = 0.12     # default if the training images are not found
    files = sorted(glob.glob(os.path.join(str(OUT), "train", "[1-9]", "*.bmp")))
    if len(files) > 0:
        bg_light, ref_h = adbase_info()
        step = max(1, len(files) // 300)
        ratios = []
        for i in range(0, len(files), step):
            gray = read_gray(files[i])
            ink = np.zeros(gray.shape, dtype=np.uint8)
            if bg_light == True:
                ink[gray < 128] = 255
            else:
                ink[gray >= 128] = 255
            crop = tight_crop(ink)
            if crop is not None and crop.shape[0] > 10:
                ratios.append(stroke_width(crop) / crop.shape[0])
        if len(ratios) > 0:
            target_ratio = float(np.median(ratios))
    print("pen width / digit height of the training digits:", round(target_ratio, 3))
    return target_ratio


def thicken(crop):
    # a thin pen (thinner than the training digits) -> make the strokes thicker
    # قلم رفيع -> تثخين الخطوط لتشبه أرقام التدريب
    h = crop.shape[0]
    width = stroke_width(crop)
    wanted = get_target_ratio() * h
    if width >= 0.8 * wanted:
        return crop
    r = int(round((wanted - width) / 2))
    if r < 1:
        return crop
    if r > 0.1 * h:
        r = max(1, int(0.1 * h))
    padded = cv2.copyMakeBorder(crop, r, r, r, r, cv2.BORDER_CONSTANT, value=0)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return tight_crop(cv2.dilate(padded, kernel))


def crop_digits(binary, boxes, typical):
    # crop each box, thicken a thin pen, then resize to 32x32 with the SAME function as the training images
    digits = []
    for b in boxes:
        x, y, w, h = b
        crop = binary[y:y + h, x:x + w]
        crop = thicken(crop)
        digits.append(prep_digit(crop, typical))
    return digits