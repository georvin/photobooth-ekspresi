# Photobooth Interaktif Berbasis Pengenalan Ekspresi Wajah Menggunakan *Convolutional Neural Network*

**Dosen pembimbing:** Ir. Pradini Puspitaningayu, S.T.

| Nama | NIM |
|---|---|
| Rochmad Balya Imron Khan | 24051204179 |
| Alfan Mahardhika Yuda Prajakusuma | 24051204182 |
| Georvin Octianno | 24051204185 |
| Muhammad Faisal Alfiansyah | 24051204205 |

Program Studi S1 Teknik Informatika, Universitas Negeri Surabaya, 2026

## Tentang Proyek

*Photobooth* ini memberi perintah ekspresi secara berurutan, yaitu *happy*, *surprise*, lalu *angry*. Foto diambil
otomatis ketika semua wajah di depan kamera sudah menunjukkan ekspresi yang diminta. Ekspresi dikenali oleh CNN yang
dilatih dari awal dengan *dataset* FER2013 untuk lima ekspresi, yaitu *angry*, *happy*, *neutral*, *sad*, dan
*surprise*.

Sebelum model dilatih, foto kembar (foto yang sama atau hampir sama) di FER2013 dibersihkan lebih dulu. Dengan begitu,
tidak ada foto uji yang juga ada di data latih, sehingga hasil uji model bisa dipercaya.

## Isi Repository

| File atau folder | Isi |
|---|---|
| `01_kenalan_dataset.ipynb` | Memeriksa *dataset*: jumlah foto setiap ekspresi dan contoh foto |
| `01b_bersihkan_duplikat.ipynb` | Memilih 5 ekspresi, mencari dan membuang foto kembar, lalu menyimpan data bersih |
| `model_cnn.py` | Susunan model CNN, dipakai oleh notebook 02, notebook 03, dan program *photobooth* |
| `02_latih_model_a.ipynb` | Membagi data latih dan validasi, melatih model, dan memilih ekspresi perintah |
| `03_uji_model_a.ipynb` | Menguji model dengan data uji yang sudah bersih |
| `photobooth.py` | Program *photobooth* versi sederhana (jendela OpenCV) |
| `photobooth_gui.py` | Program *photobooth* dengan tampilan tombol (Tkinter) |
| `models/model_a_cnn.pth` | Model hasil pelatihan notebook 02 |
| `models/face_detection_yunet_2026may.onnx` | Model YuNet untuk mendeteksi wajah di kamera |
| `gambar_laporan/` | Gambar hasil notebook yang dipakai di laporan |
| `catatan_foto_kembar.csv` | Daftar 3.698 foto yang termasuk kelompok foto kembar, beserta status (dibuang atau disimpan) dan alasannya |
| `dataset/` | *Dataset* FER2013 versi folder gambar, berisi folder `train/` dan `test/` dengan 7 ekspresi (lihat bagian Persiapan) |
| `data_fer2013_5kelas_lengkap.npz` | Semua foto 5 ekspresi beserta nama filenya, hasil pembacaan folder `dataset` oleh notebook 01b |
| `data_fer2013_5kelas_bersih.npz` | Data bersih hasil notebook 01b, dipakai oleh notebook 02 dan 03 |

Yang **tidak** ada di repository:

| File atau folder | Alasan |
|---|---|
| `.venv/` | Folder library Python yang hanya bisa dipakai di laptop pembuatnya. Buat ulang dengan langkah Persiapan |
| `hasil_foto/` | Berisi foto hasil *photobooth* |

## Persiapan

Proyek ini dibuat di Windows dengan Python 3.13.14.

1. Pasang Python 3.13.
2. Buka PowerShell di folder proyek, lalu buat folder `.venv` dan pasang library dengan versi yang sama seperti saat
   proyek dibuat:

   ```
   python -m venv .venv
   .venv\Scripts\python.exe -m pip install --upgrade pip
   .venv\Scripts\python.exe -m pip install torch==2.15.0 torchvision==0.29.2 opencv-python==5.1.0.95 numpy==2.5.4 pillow==13.0.0 scipy==1.18.1 scikit-learn==1.9.1 matplotlib==3.11.2 ipykernel==7.4.0
   ```

   Perintah di atas memasang PyTorch versi CPU. Proyek ini dilatih dengan PyTorch versi CUDA 13.2 di GPU NVIDIA
   RTX 4060. Untuk memakai GPU NVIDIA, pasang PyTorch versi CUDA sesuai petunjuk di https://pytorch.org.

3. *Dataset* FER2013 versi folder gambar sudah tersedia di folder `dataset`, sehingga tidak perlu diunduh lagi.
   *Dataset* ini berasal dari https://www.kaggle.com/datasets/msambare/fer2013 dengan susunan berikut:

   ```
   dataset/
     train/   angry, disgust, fear, happy, neutral, sad, surprise
     test/    angry, disgust, fear, happy, neutral, sad, surprise
   ```

   Folder `train` berisi 28.709 foto dan folder `test` berisi 7.178 foto.

## Urutan Menjalankan Kode

Notebook dijalankan di VS Code atau Jupyter dengan kernel Python dari folder `.venv`. Jalankan semua sel dari atas
ke bawah.

| No | File | Membutuhkan | Menghasilkan |
|---|---|---|---|
| 1 | `01_kenalan_dataset.ipynb` | folder `dataset` | 2 gambar di `gambar_laporan` |
| 2 | `01b_bersihkan_duplikat.ipynb` | folder `dataset` | `data_fer2013_5kelas_bersih.npz` dan `catatan_foto_kembar.csv` |
| 3 | `model_cnn.py` | tidak dijalankan sendiri | dipakai otomatis oleh file nomor 4 sampai 7 |
| 4 | `02_latih_model_a.ipynb` | hasil nomor 2 | `models/model_a_cnn.pth` |
| 5 | `03_uji_model_a.ipynb` | hasil nomor 2 dan 4 | hasil uji dan *confusion matrix* |
| 6 | `photobooth.py` | hasil nomor 4 | foto di folder `hasil_foto` |
| 7 | `photobooth_gui.py` | hasil nomor 4 | foto di folder `hasil_foto` |

Catatan:

1. Notebook 01 hanya membuat gambar untuk laporan. Notebook 01b tidak membutuhkan hasil notebook 01.
2. Saat pertama dijalankan, notebook 01b membaca semua foto selama sekitar 10 menit. Setelah itu, data dibaca dari
   file `.npz` dalam beberapa detik.
3. Pelatihan di notebook 02 memakan waktu sekitar 47 menit dengan GPU RTX 4060, dan jauh lebih lama tanpa GPU.
   Menjalankan ulang notebook 02 akan menimpa file `models/model_a_cnn.pth`.
4. Model hasil pelatihan sudah ada di folder `models`. Jadi, untuk mencoba *photobooth* saja, *dataset* tidak
   diperlukan dan notebook tidak perlu dijalankan. Cukup lakukan Persiapan langkah 1 dan 2, lalu jalankan:

   ```
   .venv\Scripts\python.exe photobooth_gui.py
   ```

   Versi sederhana dijalankan dengan `.venv\Scripts\python.exe photobooth.py`.

## Cara Memakai Photobooth

1. Tekan tombol **Mulai** atau tombol Enter (khusus `photobooth_gui.py`).
2. Ikuti perintah secara berurutan: *happy*, *surprise*, lalu *angry*.
3. Kotak hijau di wajah berarti ekspresi sudah sesuai dengan keyakinan di atas 50%. Kotak merah berarti belum. Jika
   ada beberapa orang, semua wajah harus hijau.
4. Tahan ekspresi. Hitung mundur 3, 2, 1 berjalan, lalu foto diambil otomatis dan disimpan di folder `hasil_foto`.

| Tombol keyboard | Fungsi |
|---|---|
| Enter | Memulai sesi foto (khusus `photobooth_gui.py`) |
| S | Melewati perintah yang sedang berjalan |
| N | Memulai sesi baru setelah sesi selesai |
| Q | Keluar dari program |

## Hasil Utama

| Hasil | Nilai |
|---|---|
| Data *train* sebelum dan sesudah pembersihan foto kembar | 24.176 menjadi 22.127 foto |
| Data uji sebelum dan sesudah pembersihan foto kembar | 6.043 menjadi 5.917 foto |
| Foto kembar yang tersisa setelah pemeriksaan ulang | 0 |
| Akurasi validasi terbaik | 69,5% (*epoch* 49) |
| Akurasi data uji | 68,8% |
| Rerata makro F1 data uji | 0,68 |
| Perintah *photobooth* | *happy*, *surprise*, *angry* |

Ekspresi *sad* tidak dipakai sebagai perintah karena 23,5% wajah *neutral* pada data validasi ditebak sebagai *sad*,
sehingga foto bisa diambil saat pengguna belum menunjukkan ekspresi sedih.
