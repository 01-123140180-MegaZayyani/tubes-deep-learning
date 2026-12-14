# Peta Paper ke Kode (`PAPER_TO_CODE.md`)

Dokumen ini memetakan konsep matematis, arsitektur jaringan, protokol pelatihan, serta variasi eksperimen dari artikel ilmiah **"*mixup: Beyond Empirical Risk Minimization*"** (Zhang et al., ICLR 2018) ke dalam implementasi kode sumber pada `train.py`.

---

## 1. Informasi Paper Rujukan
* **Judul:** *mixup: Beyond Empirical Risk Minimization*
* **Penulis:** Hongyi Zhang, Moustapha Cisse, Yann N. Dauphin, David Lopez-Paz
* **Publikasi:** International Conference on Learning Representations (ICLR), 2018
* **Referensi Resmi:** `facebookresearch/mixup-cifar10` (Section 3.1 CIFAR-10 & CIFAR-100)

---

## 2. Pemetaan Persamaan & Metode Utama ke Kode (`train.py`)

| Komponen / Persamaan Paper | Formulasi Matematis / Spesifikasi Paper | Lokasi Implementasi (`train.py`) | Penjelasan Kode |
| :--- | :--- | :--- | :--- |
| **Interpolasi Input & Target (Persamaan 1)** | $\tilde{x} = \lambda x_i + (1 - \lambda) x_j$ <br> $\tilde{y} = \lambda y_i + (1 - \lambda) y_j$ | Fungsi `mixup_data()` <br> **Baris 200–209** | Mengacak urutan indeks batch via `torch.randperm` (baris 206), mencampur tensor gambar input `lam * x + (1 - lam) * x[index, :]` (baris 207), dan mengembalikan pasangan label `y_a, y_b` (baris 208). |
| **Distribusi Sampling $\lambda$** | $\lambda \sim \text{Beta}(\alpha, \alpha)$, dengan $\alpha \in (0, \infty)$; jika $\alpha = 0$ kembali ke ERM ($\lambda = 1$) | Fungsi `mixup_data()` <br> **Baris 202–205** | Mengambil nilai skalar $\lambda$ dari `np.random.beta(alpha, alpha)` saat `alpha > 0`, atau menetapkan `lam = 1` jika `alpha == 0`. |
| **Fungsi Objektif / Loss Mixup** | $\mathcal{L}(\tilde{x}, \tilde{y}) = \lambda \ell(f(\tilde{x}), y_i) + (1 - \lambda) \ell(f(\tilde{x}), y_j)$ | Fungsi `mixup_criterion()` <br> **Baris 212–213** & **Baris 243–245** | Menghitung kombinasi linear dari *Cross-Entropy Loss* terhadap kedua target asli `y_a` dan `y_b` menggunakan bobot `lam` dan `1 - lam`. |
| **Perhitungan Akurasi Pelatihan Mixup** | Kecocokan prediksi terhadap distribusi target campuran $\tilde{y}$ | Fungsi `train()` <br> **Baris 247–251** | Menghitung kontribusi prediksi benar secara proporsional: `lam * predicted.eq(targets_a) + (1 - lam) * predicted.eq(targets_b)`. |
| **Mode Baseline ERM** | Minimisasi risiko empiris standar tanpa interpolasi data ($\alpha = 0$) | Fungsi `train()` <br> **Baris 253–259** | Dijalankan saat `args.alpha == 0`; menghitung *Cross-Entropy Loss* langsung pada input dan target asli tanpa pencampuran. |

---

## 3. Pemetaan Arsitektur Model & Protokol Eksperimen

| Komponen Eksperimen | Spesifikasi pada Paper (Section 3.1) | Lokasi Implementasi (`train.py`) | Keterangan |
| :--- | :--- | :--- | :--- |
| **Arsitektur Jaringan** | **PreAct ResNet-18** (He et al., 2016) dengan blok *pre-activation* (`BN -> ReLU -> Conv`) | Kelas `PreActBlock` (**Baris 49–72**), `ResNet` (**Baris 75–113**), `ResNet18()` (**Baris 116–117**) | Menggunakan 4 tahap blok residual `[2, 2, 2, 2]` dengan jumlah kanal `[64, 128, 256, 512]` dan *global average pooling* `4x4`. |
| **Dataset & Augmentasi** | **CIFAR-10** (50.000 latih, 10.000 uji), *Random Crop* $32\times 32$ (*padding* 4), *Random Horizontal Flip*, normalisasi per kanal | **Baris 128–145** | Normalisasi menggunakan mean `(0.4914, 0.4822, 0.4465)` dan std `(0.2023, 0.1994, 0.2010)`. Evaluasi pada test set tanpa augmentasi. |
| **Optimizer & Regularisasi** | **SGD** dengan *initial learning rate* $0.1$, *momentum* $0.9$, *weight decay* $10^{-4}$ | **Baris 26, 33, 155–156** | Menggunakan `optim.SGD(net.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.decay)`. |
| **Jadwal Learning Rate & Epoch** | Total **200 epoch**, *batch size* **128**, *learning rate* dibagi 10 setelah epoch ke-100 dan ke-150 | Argumen **Baris 30–31** & Fungsi `set_learning_rate()` (**Baris 216–225**) | `lr = 0.1` (epoch 0–100), `lr = 0.01` (epoch 101–150), dan `lr = 0.001` (epoch 151–200). |
| **Evaluasi Test Set** | Inferensi tanpa gradasi menggunakan *Cross-Entropy Loss* standar pada data uji murni | Fungsi `test()` <br> **Baris 271–282** | Dijalankan dalam blok `with torch.no_grad():` dengan model dalam mode `net.eval()`. |

---

## 4. Pemetaan Variasi Eksperimen Kelompok

Selain reproduksi utama paper (**ERM** dan **Mixup $\alpha=1.0$**), kelompok kami menjalankan **2 eksperimen tambahan** untuk menganalisis sensitivitas hiperparameter interpolasi dan regularisasi:

1. **Baseline ERM (`erm`, $\alpha = 0.0$, `weight_decay` $= 10^{-4}$):**
   * Diatur melalui flag `--alpha 0 --decay 1e-4` (menjalankan cabang `else` pada **baris 253–259**).
   * Menghasilkan *best test accuracy* **94.54%** (*final test error* **5.50%**).
2. **Reproduksi Utama Mixup (`mixup_a1`, $\alpha = 1.0$, `weight_decay` $= 10^{-4}$):**
   * Diatur melalui flag `--alpha 1 --decay 1e-4` (distribusi $\text{Beta}(1, 1)$ ekuivalen dengan distribusi seragam $U(0, 1)$ pada **baris 203**).
   * Menghasilkan *best test accuracy* **95.94%** (*final test error* **4.24%**), melampaui capaian referensi paper pada CIFAR-10 (~95.8% / error 4.2%).
3. **Eksperimen Tambahan 1 — Variasi Intensitas Interpolasi (`exp1_alpha02`, $\alpha = 0.2$, `weight_decay` $= 10^{-4}$):**
   * Diatur melalui flag `--alpha 0.2 --decay 1e-4` (mengubah bentuk distribusi pada **baris 203** menjadi $\text{Beta}(0.2, 0.2)$ sehingga nilai $\lambda$ terkonsentrasi mendekati $0$ atau $1$).
   * Menghasilkan *best test accuracy* **95.42%** (*final test error* **4.59%**), menunjukkan bahwa interpolasi moderat tetap meningkatkan generalisasi dibanding ERM (+0.88%), namun belum sekuat $\alpha = 1.0$.
4. **Eksperimen Tambahan 2 — Variasi Regularisasi L2 (`exp2_wd5e4`, $\alpha = 1.0$, `weight_decay` $= 5 \times 10^{-4}$):**
   * Diatur melalui flag `--alpha 1 --decay 5e-4` (meningkatkan penalti L2 pada optimizer SGD di **baris 155–156** sebesar $5\times$).
   * Menghasilkan *best test accuracy* **95.68%** (*final test error* **4.41%**), menunjukkan bahwa peningkatan *weight decay* berlebih saat dipadukan dengan Mixup $\alpha = 1.0$ sedikit menekan kapasitas model dibanding `weight_decay` $10^{-4}$.

---

## 6. Pemetaan Modifikasi Eksperimen: Cosine Annealing Learning Rate

Untuk meningkatkan konvergensi dan generalisasi pada eksperimen modifikasi terbaik (`mixup_cosine`), jadwal penurunan *learning rate* bertahap (*step decay* pada epoch 100 dan 150) dari paper asli digantikan dengan jadwal *Cosine Annealing* tanpa *restart* (Loshchilov & Hutter, ICLR 2017):

$$\eta_t = \frac{1}{2} \eta_0 \left(1 + \cos\left(\frac{\pi t}{T}\right)\right)$$

di mana $\eta_0 = 0.1$ adalah *learning rate* awal, $t$ adalah indeks epoch saat ini ($0 \le t < T$), dan $T = 200$ adalah total epoch pelatihan.

* **Lokasi Implementasi:** `train.py` pada fungsi `set_learning_rate(optimizer, epoch)` (diaktifkan melalui argumen CLI `--cosine`).
* **Dampak Empiris:** Menghilangkan penurunan *learning rate* mendadak pada epoch 100 dan 150, menurunkan *test error* terbaik dari **4,24%** (Step Decay, akurasi 95,76%) menjadi **3,74%** (Cosine LR, akurasi terbaik **96,26%**).
