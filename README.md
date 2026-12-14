# Reimplementasi & Modifikasi *mixup: Beyond Empirical Risk Minimization* (CIFAR-10)

Repositori ini berisi implementasi ulang (*reimplementation*) dan studi eksperimen lanjutan dari artikel ilmiah **"mixup: Beyond Empirical Risk Minimization"** oleh Hongyi Zhang, Moustapha Cisse, Yann N. Dauphin, dan David Lopez-Paz (*ICLR 2018*, [arXiv:1710.09412](https://arxiv.org/abs/1710.09412)) menggunakan arsitektur **PreActResNet-18** pada dataset **CIFAR-10**.

Tugas Besar Mata Kuliah **Pembelajaran Mendalam (IF25-40401)** — Teknik Informatika, Institut Teknologi Sumatera (ITERA).

## Anggota Kelompok
1. **Audy Olivya Br Gurusinga** — NIM `123140025`
2. **Widya Salsalina Br Singarimbun** — NIM `123140035`
3. **Jesika Filosovi Br P-A** — NIM `123140044`
4. **Mega Zayyani** — NIM `123140180`

---

## Struktur Repositori

```text
tubes-deep-learning/
├── train.py                                      # Skrip pelatihan PreActResNet-18 (ERM, Mixup, Step LR, Cosine LR)
├── evaluate.py                                   # Skrip evaluasi bobot model dan pembuatan grafik perbandingan
├── PAPER_TO_CODE.md                              # Peta persamaan & algoritma paper ke baris kode implementasi
├── requirements.txt                              # Daftar dependensi pustaka Python / PyTorch
└── results/
    ├── PreActResNet18_exp3_a1_1_weights.pt       # Bobot terlatih model reproduksi utama Mixup (alpha=1.0, 95.76%)
    ├── learning_curves.png                       # Grafik perbandingan Test Accuracy & Test Loss (5 eksperimen)
    ├── log_PreActResNet18_erm_1.csv              # Log pelatihan Baseline ERM (alpha=0.0)
    ├── log_PreActResNet18_exp1_alpha02_1.csv     # Log pelatihan Eksperimen Tambahan 1 (alpha=0.2)
    ├── log_PreActResNet18_exp2_wd5e4_1.csv       # Log pelatihan Eksperimen Tambahan 2 (Weight Decay 5e-4)
    ├── log_PreActResNet18_mixup_a1_1.csv         # Log pelatihan Reproduksi Utama Mixup (alpha=1.0, Step LR)
    ├── log_PreActResNet18_mixup_cosine_1.csv     # Log pelatihan Eksperimen Tambahan 3 (Mixup + Cosine LR)
    └── summary_PreActResNet18_*.json             # Ringkasan metrik akhir seluruh eksperimen
```

---

## Ringkasan Hasil Eksperimen (CIFAR-10, 200 Epoch)

Seluruh model dilatih menggunakan **PreActResNet-18** dengan *optimizer* SGD (momentum 0,9, *batch size* 128, *random seed* 1) selama 200 epoch:

| No. | Eksperimen | Peran | Konfigurasi Utama | Best Test Acc | Final Test Acc | Median 10 Epoch Akhir | Test Error (Terbaik) |
| :-: | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | **Baseline ERM** (`erm_1`) | Pembanding Tanpa Mixup | $\alpha = 0.0$, WD $= 10^{-4}$, Step LR | 94,54% | 94,50% | 94,44% | 5,46% |
| 2 | **Mixup Reproduksi** (`mixup_a1_1`) | **Reproduksi Utama Paper** | $\alpha = 1.0$, WD $= 10^{-4}$, Step LR | 95,94% | 95,76% | 95,79% | 4,06% |
| 3 | **Mixup Alpha Kecil** (`exp1_alpha02_1`) | Eksperimen Tambahan 1 (Sensitivitas $\alpha$) | $\alpha = 0.2$, WD $= 10^{-4}$, Step LR | 95,42% | 95,41% | 95,28% | 4,58% |
| 4 | **Mixup WD Besar** (`exp2_wd5e4_1`) | Eksperimen Tambahan 2 (Sensitivitas WD) | $\alpha = 1.0$, WD $= 5\times10^{-4}$, Step LR | 95,68% | 95,59% | 95,58% | 4,32% |
| 5 | **Mixup + Cosine LR** (`mixup_cosine_1`) | **Eksperimen Tambahan 3 (Peningkatan Kinerja)** | $\alpha = 1.0$, WD $= 10^{-4}$, **Cosine LR** | **96,26%** | **96,07%** | **96,17%** | **3,74%** |

- **Capaian Reproduksi Paper:** Paper asli Zhang et al. (2018) melaporkan *test error* **4,2%** (~95,80% akurasi) pada PreActResNet-18 CIFAR-10. Reproduksi kami (`mixup_a1_1`) mencapai akurasi terbaik **95,94%** (*final test error* **4,24%**, *best test error* **4,06%**), melampaui target reproduksi paper.
- **Peningkatan Modifikasi:** Kombinasi Mixup ($\alpha=1.0$) dengan **Cosine Annealing LR** (`mixup_cosine_1`) meningkatkan akurasi terbaik menjadi **96,26%** (+0,32% di atas reproduksi standar dan +1,72% di atas baseline ERM).

![Kurva Pembelajaran CIFAR-10](results/learning_curves.png)

---

## Cara Menjalankan Kode (Reproduksibilitas)

### 1. Instalasi Dependensi
```bash
pip install -r requirements.txt
```

### 2. Evaluasi Bobot Model & Pembuatan Grafik
Untuk memverifikasi akurasi model reproduksi utama (`95,76%`) menggunakan file bobot yang tersimpan di repositori serta meregenerasi grafik perbandingan:
```bash
python evaluate.py --weights results/PreActResNet18_exp3_a1_1_weights.pt --plot
```

### 3. Menjalankan Ulang Pelatihan Eksperimen
```bash
# 1. Baseline ERM (tanpa Mixup)
python train.py --name erm --alpha 0.0 --decay 1e-4 --epoch 200 --seed 1

# 2. Reproduksi Utama Paper (Mixup alpha=1.0, Step Decay LR)
python train.py --name mixup_a1 --alpha 1.0 --decay 1e-4 --epoch 200 --seed 1

# 3. Eksperimen Tambahan 1 (Mixup alpha=0.2)
python train.py --name exp1_alpha02 --alpha 0.2 --decay 1e-4 --epoch 200 --seed 1

# 4. Eksperimen Tambahan 2 (Mixup alpha=1.0, Weight Decay 5e-4)
python train.py --name exp2_wd5e4 --alpha 1.0 --decay 5e-4 --epoch 200 --seed 1

# 5. Eksperimen Tambahan 3 - Kinerja Terbaik (Mixup alpha=1.0 + Cosine Annealing LR)
python train.py --name mixup_cosine --alpha 1.0 --decay 1e-4 --cosine --epoch 200 --seed 1
```
