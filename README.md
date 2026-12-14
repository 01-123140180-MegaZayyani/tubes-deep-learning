# Reproduksi: mixup — Beyond Empirical Risk Minimization (PreAct ResNet-18)

Repositori ini berisi kode sumber, bobot model terlatih, dan hasil eksperimen Tugas Besar Deep Learning (IF25-40401) untuk mereproduksi metode **Mixup** (*Zhang et al., ICLR 2018*) serta membandingkannya dengan **Empirical Risk Minimization (ERM)** dan variasi hiperparameter pada dataset **CIFAR-10** menggunakan arsitektur **PreAct ResNet-18**.

## Struktur Repositori

```text
├── .gitignore
├── PAPER_TO_CODE.md                                  # Peta persamaan & metode paper ke baris kode train.py
├── README.md                                         # Dokumentasi instalasi, eksekusi, & ringkasan hasil
├── requirements.txt                                  # Daftar dependensi Python
├── train.py                                          # Skrip utama arsitektur, training, & logging
└── results/
    ├── PreActResNet18_exp3_a1_1_weights.pt          # Bobot model terlatih terbaik (Mixup alpha=1.0)
    ├── log_PreActResNet18_erm_1.csv                  # Log per-epoch Baseline ERM (alpha=0.0)
    ├── summary_PreActResNet18_erm_1.json             # Ringkasan metrik akhir Baseline ERM
    ├── log_PreActResNet18_mixup_a1_1.csv             # Log per-epoch Reproduksi Mixup (alpha=1.0)
    ├── summary_PreActResNet18_mixup_a1_1.json        # Ringkasan metrik akhir Mixup (alpha=1.0)
    ├── log_PreActResNet18_exp1_alpha02_1.csv         # Log per-epoch Eksperimen 1 (Mixup alpha=0.2)
    ├── summary_PreActResNet18_exp1_alpha02_1.json    # Ringkasan metrik akhir Eksperimen 1
    ├── log_PreActResNet18_exp2_wd5e4_1.csv           # Log per-epoch Eksperimen 2 (Weight Decay 5e-4)
    └── summary_PreActResNet18_exp2_wd5e4_1.json      # Ringkasan metrik akhir Eksperimen 2
```

## Instalasi & Cara Menjalankan

1. **Kloning repositori dan instal dependensi:**
   ```bash
   git clone [https://github.com/01-123140180-MegaZayyani/tubes-deep-learning.git](https://github.com/01-123140180-MegaZayyani/tubes-deep-learning.git)
   cd tubes-deep-learning
   pip install -r requirements.txt
   ```

2. **Jalankan Pelatihan (Reproduksi & Eksperimen Tambahan):**
   * **Baseline ERM ($\alpha = 0$, `weight_decay` $= 10^{-4}$):**
     ```bash
     python train.py --name erm --alpha 0 --decay 1e-4 --seed 1
     ```
   * **Reproduksi Utama Mixup ($\alpha = 1.0$, `weight_decay` $= 10^{-4}$):**
     ```bash
     python train.py --name mixup_a1 --alpha 1 --decay 1e-4 --seed 1
     ```
   * **Eksperimen Tambahan 1 — Mixup ($\alpha = 0.2$, `weight_decay` $= 10^{-4}$):**
     ```bash
     python train.py --name exp1_alpha02 --alpha 0.2 --decay 1e-4 --seed 1
     ```
   * **Eksperimen Tambahan 2 — Mixup ($\alpha = 1.0$, `weight_decay` $= 5 \times 10^{-4}$):**
     ```bash
     python train.py --name exp2_wd5e4 --alpha 1 --decay 5e-4 --seed 1
     ```
   *(Tambahkan flag `--resume` pada perintah yang sama untuk melanjutkan pelatihan dari checkpoint terakhir).*

3. **Verifikasi Instan Bobot Model Terlatih & Plot Kurva Pelatihan:**
   ```bash
   python evaluate.py --weights results/PreActResNet18_exp3_a1_1_weights.pt --plot
   ```
   Perintah ini mengevaluasi bobot terbaik pada test set CIFAR-10 dan menyimpan kurva ke `results/learning_curves.png`.

## Konfigurasi Eksperimen
* **Dataset:** CIFAR-10 (50.000 latih, 10.000 uji; augmentasi *RandomCrop* 32x32 padding 4 dan *RandomHorizontalFlip*)
* **Arsitektur:** PreAct ResNet-18 (`ResNet18` di `train.py`)
* **Optimizer:** SGD (`lr` awal = `0.1`, dibagi 10 setelah epoch 100 dan 150; `momentum` = `0.9`)
* **Total Epoch:** 200 (`batch-size` = `128`, `seed` = `1`)

## Ringkasan Hasil Evaluasi (Test Set CIFAR-10)

| Eksperimen | $\alpha$ | Weight Decay | Best Test Acc (%) | Final Test Acc (%) | Final Test Error (%) | Median Last 10 Acc (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ERM (Baseline)** | 0.0 | $1 \times 10^{-4}$ | 94.54 | 94.50 | 5.50 | 94.44 |
| **Eksperimen 1 (Mixup $\alpha=0.2$)** | 0.2 | $1 \times 10^{-4}$ | 95.42 | 95.41 | 4.59 | 95.28 |
| **Eksperimen 2 (Mixup + WD $5\times 10^{-4}$)** | 1.0 | $5 \times 10^{-4}$ | 95.68 | 95.59 | 4.41 | 95.58 |
| **Reproduksi Mixup ($\alpha=1.0$)** | 1.0 | $1 \times 10^{-4}$ | **95.94** | **95.76** | **4.24** | **95.79** |

Penerapan **Mixup ($\alpha = 1.0$, `weight_decay` $= 10^{-4}$)** memberikan kinerja terbaik dengan peningkatan akurasi uji tertinggi sebesar **+1,40%** (menurunkan *test error* akhir dari **5,50%** menjadi **4,24%**) dibandingkan baseline ERM, sekaligus memenuhi target reproduksi paper asli (~95,8% / error 4,2%).

## Referensi
* Zhang, H., Cisse, M., Dauphin, Y. N., & Lopez-Paz, D. (2018). *mixup: Beyond Empirical Risk Minimization*. International Conference on Learning Representations (ICLR).

### Pembaruan Eksperimen Modifikasi (Cosine Annealing LR)
* **Mixup + Cosine LR (`mixup_cosine`, $\alpha=1.0$, WD=$10^{-4}$):** Mencapai **96.26% Best Test Accuracy** (*Median 10 epoch terakhir: 96.17%*), melampaui Step Decay LR standar (95.76%) dengan kurva konvergensi yang lebih mulus di akhir pelatihan (`results/log_PreActResNet18_mixup_cosine_1.csv`).
