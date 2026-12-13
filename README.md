# Reproduksi: mixup — Beyond Empirical Risk Minimization (PreAct ResNet-18)

Repositori ini berisi kode sumber dan hasil eksperimen Tugas Besar Deep Learning untuk mereproduksi metode **Mixup** (*Zhang et al., ICLR 2018*) serta membandingkannya dengan pendekatan standar **Empirical Risk Minimization (ERM)** pada dataset **CIFAR-10** menggunakan arsitektur **PreAct ResNet-18**.

## Struktur Repositori

```text
├── .gitignore
├── README.md
├── requirements.txt
├── train.py                                      # Skrip utama arsitektur, training, & logging
└── results/
    ├── log_PreActResNet18_erm_1.csv              # Log per-epoch untuk ERM
    ├── summary_PreActResNet18_erm_1.json         # Ringkasan akhir ERM
    ├── log_PreActResNet18_mixup_a1_1.csv         # Log per-epoch untuk Mixup (alpha=1.0)
    └── summary_PreActResNet18_mixup_a1_1.json    # Ringkasan akhir Mixup (alpha=1.0)
```

## Instalasi & Cara Menjalankan

1. **Instal dependensi:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Latih Baseline ERM ($\alpha = 0$):**
   ```bash
   python train.py --name erm --alpha 0 --seed 1
   ```

3. **Latih Mixup ($\alpha = 1.0$):**
   ```bash
   python train.py --name mixup_a1 --alpha 1 --seed 1
   ```

## Konfigurasi Eksperimen
* **Dataset:** CIFAR-10 (dengan augmentasi standar *RandomCrop* dan *RandomHorizontalFlip*)
* **Arsitektur:** PreAct ResNet-18
* **Optimizer:** SGD (`lr` awal = 0.1, `momentum` = 0.9, `weight_decay` = 1e-4)
* **Total Epoch:** 200 (`batch-size` = 128, `seed` = 1)

## Ringkasan Hasil Evaluasi (Test Set CIFAR-10)

| Metode | $\alpha$ | Best Test Acc (%) | Final Test Acc (%) | Final Test Error (%) | Median Last 10 Acc (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ERM (Baseline)** | 0.0 | 94.54 | 94.50 | 5.50 | 94.44 |
| **Mixup** | 1.0 | **95.94** | **95.76** | **4.24** | **95.79** |

Penerapan **Mixup ($\alpha = 1.0$)** meningkatkan akurasi terbaik pada data uji sebesar **+1,40%** (menurunkan *test error* akhir dari **5,50%** menjadi **4,24%**) dibandingkan baseline ERM.

## Referensi
* Zhang, H., Cisse, M., Dauphin, Y. N., & Lopez-Paz, D. (2018). *mixup: Beyond Empirical Risk Minimization*. International Conference on Learning Representations (ICLR).
