# Arabic-Indic Handwritten Number Recognition
## Step 1: data loading and inspection | الخطوة 1: تحميل البيانات وفحصها

### 1. Download (دليل التحميل)
Source: ADBase, S. Abdelazeem and E. El-Sherif, The American University in Cairo.
Page: https://datacenter.aucegypt.edu/shazeem/
- https://datacenter.aucegypt.edu/shazeem/Files/AHDBase_TrainingSet.rar
- https://datacenter.aucegypt.edu/shazeem/Files/AHDBase_TestingSet.rar

Take **AHDBase** (original sizes), not MAHDBase. MAHDBase rescales every digit
to fit a 20x20 box, which enlarges the zero dot.

### 2. Folder layout (ترتيب المجلدات)
Extract with 7-Zip or WinRAR. Subfolders are fine.

    arabic_digits/
      data/raw/train/   <- training .bmp files
      data/raw/test/    <- testing .bmp files
      config.py  dataset.py  prepare_manifest.py  inspect_data.py

### 3. Run (التشغيل)
Python 3.9+, from inside `arabic_digits`:

    pip install -r requirements.txt
    python prepare_manifest.py
    python inspect_data.py

### 4. Check (راجع النتائج)
- Counts: expected 60,000 train+val and 10,000 test.
- `reports/samples.png`: white digits on black, and each row matches its label.
- `reports/size_stats.csv`: digit 0 should be clearly smaller than the others.

### Google Colab
Upload `arabic_digits.zip` and both .rar files, then run:

    !unzip -q arabic_digits.zip
    %cd arabic_digits
    !mkdir -p data/raw/train data/raw/test
    !unrar x -inul ../AHDBase_TrainingSet.rar data/raw/train/
    !unrar x -inul ../AHDBase_TestingSet.rar data/raw/test/
    !pip install -q -r requirements.txt
    !python prepare_manifest.py
    !python inspect_data.py
