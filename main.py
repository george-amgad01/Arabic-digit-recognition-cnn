"""
Organize ADBase into train / valid / test folders - تنظيم الصور في مجلدات فقط
================================================================================
Input  : data/raw/train  and  data/raw/test   (the extracted ADBase .bmp files)
Output : dataset/train/0..9   dataset/valid/0..9   dataset/test/0..9

- test  = the official ADBase test set (its writers never appear in training)
- valid = about 15% of the training WRITERS (whole writers, not random images,
          so one person's handwriting is never in both train and valid)
Run:  python main.py        -> split ADBase into dataset/train, valid, test
      python main.py own    -> clean YOUR images (data/own/0..9) and add them to the splits
      python main.py preprocess -> make every image the same size (32x32) -> data/processed.npz
      python main.py save_images -> write the 32x32 images as PNG files -> dataset_32/
"""
import re
import shutil
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

# ============================ CONFIG | الإعدادات ============================
ROOT = Path(__file__).resolve().parent
RAW_TRAIN = ROOT / "data" / "raw" / "train"   # ADBase training set | بيانات التدريب
RAW_TEST = ROOT / "data" / "raw" / "test"     # ADBase test set | بيانات الاختبار
OUT = ROOT / "dataset"                        # output folder | مجلد الإخراج
VAL_RATIO = 0.15                              # fraction of training writers for valid
SEED = 42
NAME_RE = re.compile(r"writer(\d+).*?digit(\d)", re.IGNORECASE)

OWN_DIR = ROOT / "data" / "own"               # your images: own/0 ... own/9 | صورك في مجلدات 0-9
OWN_SPLIT = (0.70, 0.15, 0.15)                # train / valid / test for your images
PROCESSED = ROOT / "data" / "processed.npz"    # output of preprocess | ناتج المعالجة
REPORTS = ROOT / "reports"
IMG, TARGET_H, MAX_SIDE = 32, 24, 28           # canvas size / typical digit height / max side
WRITER_RE = re.compile(r"^(w\d+)[_\- ]", re.IGNORECASE)   # file name like w3_img1.jpg -> writer w3


def scan(folder):
    """Find every .bmp and read (path, writer, digit) from its file name.
    البحث عن الصور وقراءة رقم الكاتب والرقم من اسم الملف."""
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() == ".bmp")
    if not files:
        raise SystemExit(f"No .bmp files found in {folder}")
    rows = []
    for p in files:
        m = NAME_RE.search(p.stem)
        if not m:
            raise SystemExit(f"Unexpected file name: {p.name}")
        rows.append((p, int(m.group(1)), int(m.group(2))))
    return rows


def copy_all(rows, split):
    """Copy images into dataset/<split>/<digit>/ | نسخ الصور إلى مجلدها."""
    for d in range(10):
        (OUT / split / str(d)).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda r: shutil.copy2(r[0], OUT / split / str(r[2]) / r[0].name), rows))


def main():
    print("Scanning ...", flush=True)
    train, test = scan(RAW_TRAIN), scan(RAW_TEST)

    # Validation = whole writers taken out of the training set | كتّاب كاملين للتحقق
    writers = np.sort(np.unique([r[1] for r in train]))
    rng = np.random.default_rng(SEED)
    n_val = max(1, int(round(len(writers) * VAL_RATIO)))
    val_writers = set(rng.choice(writers, size=n_val, replace=False).tolist())
    val = [r for r in train if r[1] in val_writers]
    tr = [r for r in train if r[1] not in val_writers]

    for name, rows in (("train", tr), ("valid", val), ("test", test)):
        print(f"Copying {name}: {len(rows)} images ...", flush=True)
        copy_all(rows, name)

    print("\nsplit   images  writers   per class (0-9)")
    for name, rows in (("train", tr), ("valid", val), ("test", test)):
        per = [sum(1 for r in rows if r[2] == d) for d in range(10)]
        print(f"{name:6s} {len(rows):7d} {len({r[1] for r in rows}):8d}   {per}")
    print(f"\nSaved to {OUT}")


# ======================= YOUR IMAGES | صورك =======================
def read_gray(path):
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"Cannot read image: {path}")
    return img


def write_png(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", img)[1].tofile(str(path))


def bmp_height(path):
    with open(path, "rb") as f:
        head = f.read(26)
    return abs(struct.unpack("<i", head[22:26])[0])


def adbase_info():
    """From dataset/train: is the background light, and the typical digit height (digits 1-9).
    خلفية ADBase فاتحة؟ وما ارتفاع الرقم المعتاد؟"""
    files = sorted((OUT / "train").glob("[1-9]/*.bmp"))
    if not files:
        raise SystemExit("Run 'python main.py' first (dataset/train is empty).")
    files = files[::max(1, len(files) // 2000)]
    ref_h = float(np.median([bmp_height(p) for p in files]))
    corners = []
    for p in [f for f in files if f.parent.name in "578"][:200]:
        im = read_gray(p)
        corners += [im[0, 0], im[0, -1], im[-1, 0], im[-1, -1]]
    return bool(np.median(corners) > 127), ref_h


def clean_digit(gray, bg_light):
    """grayscale -> blur -> Otsu threshold -> drop specks -> tight crop (True = ink).
    تدرّج رمادي ثم تنعيم ثم عتبة Otsu ثم حذف الشوائب ثم قص الرقم."""
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    mode = cv2.THRESH_BINARY_INV if bg_light else cv2.THRESH_BINARY
    ink = cv2.threshold(g, 0, 255, mode + cv2.THRESH_OTSU)[1]
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n < 2:
        return None
    keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= max(4, 0.03 * st[1:, cv2.CC_STAT_AREA].max())]
    ink = np.isin(lab, keep).astype(np.uint8) * 255
    pts = cv2.findNonZero(ink)
    x, y, w, h = cv2.boundingRect(pts)
    return ink[y:y + h, x:x + w]


def add_own():
    bg_light, ref_adbase = adbase_info()
    files = sorted(p for d in range(10) for p in (OWN_DIR / str(d)).glob("*")
                   if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))
    if not files:
        raise SystemExit(f"No images found in {OWN_DIR}/0 ... {OWN_DIR}/9")
    # background of YOUR images: median of the 4 corners over digits 2-9 | خلفية صورك
    corners = []
    for p in [f for f in files if f.parent.name != "0" and f.parent.name != "1"][:300]:
        im = read_gray(p)
        corners += [im[0, 0], im[0, -1], im[-1, 0], im[-1, -1]]
    own_light = bool(np.median(corners) > 127) if corners else True
    items = []                                            # (label, name, crop)
    for p in files:
        crop = clean_digit(read_gray(p), own_light)
        if crop is None:
            print(f"SKIP (no ink found): {p}")
            continue
        items.append((int(p.parent.name), p.name, crop))
    if not any(l >= 1 for l, _, _ in items):
        raise SystemExit("No usable images in folders 1-9.")
    # keep the true relative size, so the small dot of 0 stays small | الحفاظ على الحجم النسبي
    own_ref = float(np.median([c.shape[0] for l, _, c in items if l >= 1]))
    zero_h = [c.shape[0] for l, _, c in items if l == 0]
    s = ref_adbase / own_ref
    print(f"your digit height: {own_ref:.0f}px | ADBase: {ref_adbase:.0f}px | scale x{s:.2f}")
    if zero_h and np.median(zero_h) > 0.6 * own_ref:
        print("WARNING: your 0 images are NOT much smaller than the other digits. They were probably "
              "resized to a fixed size, so the real size of the dot is lost. Re-crop 0 without resizing.")
    # split: by writer if file names start with w1_, w2_ ... else random per class
    writers = {n: (WRITER_RE.match(n).group(1).lower() if WRITER_RE.match(n) else None) for _, n, _ in items}
    ids = sorted({w for w in writers.values() if w})
    rng = np.random.default_rng(SEED)
    where = {}
    if len(ids) >= 3 and all(writers.values()):
        order = list(rng.permutation(ids))
        n_te, n_va = max(1, round(len(ids) * OWN_SPLIT[2])), max(1, round(len(ids) * OWN_SPLIT[1]))
        for i, w in enumerate(order):
            where[w] = "test" if i < n_te else "valid" if i < n_te + n_va else "train"
        pick = lambda l, n: where[writers[n]]
        print(f"split by WRITER ({len(ids)} writers) - no person appears in two splits")
    else:
        for l in range(10):
            idx = rng.permutation([i for i, it in enumerate(items) if it[0] == l])
            a, b = int(len(idx) * OWN_SPLIT[0]), int(len(idx) * (OWN_SPLIT[0] + OWN_SPLIT[1]))
            for k, i in enumerate(idx):
                where[i] = "train" if k < a else "valid" if k < b else "test"
        pick = None
        print("WARNING: random split (no writer ids in file names). The same person can be in train "
              "and test, so test accuracy on your images is optimistic. Name files w3_xxx.jpg to split by writer.")
    for p in OUT.glob("*/*/own_*.png"):                  # re-run safely | إعادة التشغيل
        p.unlink()
    count = {(sp, d): 0 for sp in ("train", "valid", "test") for d in range(10)}
    for i, (l, n, crop) in enumerate(items):
        if abs(s - 1) > 0.15:
            crop = cv2.resize(crop, (max(1, round(crop.shape[1] * s)), max(1, round(crop.shape[0] * s))),
                              interpolation=cv2.INTER_AREA)
            crop = np.where(crop > 127, 255, 0).astype(np.uint8)
        ink_val, bg_val = (0, 255) if bg_light else (255, 0)   # same look as ADBase | نفس شكل ADBase
        img = np.where(crop > 0, ink_val, bg_val).astype(np.uint8)
        sp = pick(l, n) if pick else where[i]
        write_png(OUT / sp / str(l) / f"own_{l}_{count[(sp, l)]:04d}.png", img)
        count[(sp, l)] += 1
    print("\nyour images   per class (0-9)")
    for sp in ("train", "valid", "test"):
        per = [count[(sp, d)] for d in range(10)]
        print(f"{sp:6s} {sum(per):5d}   {per}")
    print(f"Saved into {OUT}/<split>/<digit>/own_*.png")


# ======================= PREPROCESS | توحيد حجم الصور =======================
def tight_crop(b):
    pts = cv2.findNonZero(b)
    if pts is None:
        return None
    x, y, w, h = cv2.boundingRect(pts)
    return b[y:y + h, x:x + w]


def prep_digit(crop, ref_h):
    """Any size -> 32x32, white digit on black. Keeps the aspect ratio and scales by the TYPICAL
    digit height (ref_h), not by each image, so the small dot of 0 stays small.
    أي حجم -> 32x32 مع الحفاظ على النسبة، والتحجيم حسب ارتفاع الرقم المعتاد."""
    h, w = crop.shape
    f = TARGET_H / max(ref_h, 1)
    nh, nw = h * f, w * f
    k = min(1.0, MAX_SIDE / max(nh, nw))
    nh, nw = max(1, int(round(nh * k))), max(1, int(round(nw * k)))
    r = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((IMG, IMG), np.uint8)
    y, x = (IMG - nh) // 2, (IMG - nw) // 2
    canvas[y:y + nh, x:x + nw] = r
    return canvas


def preprocess():
    from concurrent.futures import ThreadPoolExecutor
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    bg_light, _ = adbase_info()
    names = {"train": "train", "valid": "valid", "test": "test"}
    items = []                                         # (split, label, path)
    for sp in names:
        for d in range(10):
            items += [(sp, d, p) for p in sorted((OUT / sp / str(d)).glob("*"))
                      if p.suffix.lower() in (".bmp", ".png", ".jpg")]
    if not items:
        raise SystemExit("dataset/ is empty. Run 'python main.py' first.")

    def load(it):                                      # -> white ink on black, tight crop
        g = read_gray(it[2])
        ink = np.where(g < 128, 255, 0) if bg_light else np.where(g >= 128, 255, 0)
        return tight_crop(ink.astype(np.uint8))
    with ThreadPoolExecutor(8) as ex:
        crops = list(ex.map(load, items))
    keep = [i for i, c in enumerate(crops) if c is not None]
    items, crops = [items[i] for i in keep], [crops[i] for i in keep]
    sp = np.array([i[0] for i in items])
    y = np.array([i[1] for i in items], np.int64)
    is_own = np.array([i[2].name.startswith("own_") for i in items])   # your images | صورك
    H = np.array([c.shape[0] for c in crops])
    W = np.array([c.shape[1] for c in crops])

    print("BEFORE: raw sizes in pixels (height x width) | الأحجام الأصلية")
    print(f"  all : height min/median/max = {H.min()}/{int(np.median(H))}/{H.max()}   "
          f"width min/median/max = {W.min()}/{int(np.median(W))}/{W.max()}")
    for d in range(10):
        m = y == d
        print(f"  digit {d}: median {int(np.median(H[m]))} x {int(np.median(W[m]))}")
    ref_h = float(np.median(H[(sp == "train") & (y >= 1)]))
    print(f"typical digit height (train, digits 1-9) = {ref_h:.0f}px  ->  scaled to {TARGET_H}px "
          f"inside a {IMG}x{IMG} canvas")

    X = np.stack([prep_digit(c, ref_h) for c in crops])
    out = {}
    for name in names:
        m = sp == name
        out[f"X_{name}"], out[f"y_{name}"], out[f"own_{name}"] = X[m], y[m], is_own[m]
        print(f"  {name:6s}: {int(m.sum())} images -> array {X[m].shape}  (of which yours: {int(is_own[m].sum())})")
    np.savez(PROCESSED, **out)

    REPORTS.mkdir(exist_ok=True)                       # preview to check by eye | للمراجعة بالعين
    fig, ax = plt.subplots(10, 12, figsize=(12, 10))
    rng = np.random.default_rng(0)
    for d in range(10):
        idx = np.where(out["y_train"] == d)[0]
        idx = rng.choice(idx, min(12, len(idx)), replace=False)
        for j in range(12):
            ax[d, j].axis("off")
            if j < len(idx):
                ax[d, j].imshow(out["X_train"][idx[j]], cmap="gray", vmin=0, vmax=255)
        ax[d, 0].set_title(f"{d}", fontsize=9, loc="left")
    plt.tight_layout()
    plt.savefig(REPORTS / "preprocess_preview.png", dpi=110)
    plt.close()
    print(f"Saved {PROCESSED} and reports/preprocess_preview.png")


# ======================= SAVE 32x32 IMAGES | حفظ الصور بعد التوحيد =======================
def save_images():
    """data/processed.npz -> dataset_32/{train,valid,test}/<0-9>/*.png (all 32x32)."""
    from concurrent.futures import ThreadPoolExecutor
    z = np.load(PROCESSED)
    out, jobs = ROOT / "dataset_32", []
    if out.exists():
        shutil.rmtree(out)                             # rebuilt from processed.npz | يُعاد بناؤه
    for sp in ("train", "valid", "test"):
        X, y = z[f"X_{sp}"], z[f"y_{sp}"]
        for i in range(len(X)):
            jobs.append((out / sp / str(int(y[i])) / f"{sp}_{int(y[i])}_{i:05d}.png", X[i]))
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda j: write_png(*j), jobs))
    for sp in ("train", "valid", "test"):
        n = [len(list((out / sp / str(d)).glob("*.png"))) for d in range(10)]
        print(f"{sp:6s} {sum(n):6d}  per class {n}")
    print(f"Saved to {out}  (every image is {IMG}x{IMG}, white digit on black)")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "split"
    if stage == "split":
        main()
    elif stage == "own":
        add_own()
    elif stage == "preprocess":
        preprocess()
    elif stage == "save_images":
        save_images()
    else:
        sys.exit("Use:  python main.py | own | preprocess | save_images")