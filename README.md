# Photobooth Interaktif Berbasis Pengenalan Ekspresi Wajah Menggunakan *Convolutional Neural Network*

**Dosen pembimbing:** Ir. Pradini Puspitaningayu, S.T.

| Nama | NIM |
|---|---|
| Rochmad Balya Imron Khan | 24051204179 |
| Alfan Mahardhika Yuda Prajakusuma | 24051204182 |
| Georvin Octianno | 24051204185 |
| Muhammad Faisal Alfiansyah | 24051204205 |

Program Studi S1 Teknik Informatika, Universitas Negeri Surabaya, 2026

**Video demo:** https://youtu.be/HZJGSNVdy8Y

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
| `FACE_EXPRESSION_RECOGNITION-KELOMPOK6-CHAPTER6.pdf` | Slide presentasi proyek |
| `Laporan_Photobooth_Ekspresi_chapter6_kelompok6.pdf` | Laporan proyek |

Yang **tidak** ada di repository:

| File atau folder | Alasan |
|---|---|
| `.venv/` | Folder library Python yang hanya bisa dipakai di laptop pembuatnya. Buat ulang dengan langkah Persiapan |
| `hasil_foto/` | Berisi foto hasil *photobooth* |

## Mengunduh Repository

1. Pasang Git dari https://git-scm.com/downloads/win. Jalankan installer, klik **Next** di setiap halaman tanpa
   mengubah pilihan, lalu klik **Install** dan **Finish**.
2. Buka PowerShell (klik **Start**, ketik `PowerShell`, lalu tekan Enter), kemudian jalankan:

   ```
   git clone https://github.com/georvin/photobooth-ekspresi
   cd photobooth-ekspresi
   ```

   Ukuran repository sekitar 180 MB karena berisi *dataset* (sekitar 35 ribu foto) dan dua file `.npz`, jadi proses
   ini butuh beberapa menit. Semua perintah berikutnya dijalankan di folder `photobooth-ekspresi`.

Tanpa Git, repository juga bisa diunduh lewat tombol **Code** → **Download ZIP** di halaman GitHub, lalu diekstrak.
Nama folder hasil ekstrak menjadi `photobooth-ekspresi-main`, jadi buka PowerShell di folder tersebut.

## Persiapan

Proyek ini dibuat di Windows dengan Python 3.13.14.

1. Pasang Python 3.13.
   - Buka https://www.python.org/downloads/windows/, cari **Python 3.13.14**, lalu klik
     **Download Windows installer (64-bit)**.
   - Saat installer terbuka, centang **Add python.exe to PATH** di bagian bawah, lalu klik **Install Now**.
   - Tutup dan buka lagi PowerShell, lalu jalankan `python --version`. Hasil yang benar: `Python 3.13.14`.
2. Buka PowerShell di folder proyek, lalu buat folder `.venv` dan pasang library dengan versi yang sama seperti saat
   proyek dibuat:

   ```
   python -m venv .venv
   .venv\Scripts\python.exe -m pip install --upgrade pip
   .venv\Scripts\python.exe -m pip install torch==2.15.0 torchvision==0.29.2 opencv-python==5.1.0.95 numpy==2.5.4 pillow==13.0.0 scipy==1.18.1 scikit-learn==1.9.1 matplotlib==3.11.2 ipykernel==7.4.0
   ```

   Perintah di atas memasang PyTorch versi CPU. Proyek ini dilatih dengan PyTorch versi CUDA 13.2 di GPU NVIDIA
   RTX 4060. Untuk memakai GPU NVIDIA, pasang PyTorch versi CUDA sesuai petunjuk di https://pytorch.org.

   Pemasangan library mengunduh sekitar 300 MB dan butuh sekitar 5 sampai 15 menit, tergantung kecepatan internet.
   Pemasangan berhasil jika baris terakhir diawali `Successfully installed`. Folder `.venv` tidak wajib diaktifkan,
   karena perintah di README ini bisa langsung memanggil `.venv\Scripts\python.exe`.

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

Langkah menjalankan notebook di VS Code:

1. Pasang ekstensi **Python** dan **Jupyter** di VS Code.
2. Buka folder proyek lewat **File** → **Open Folder**.
3. Buka file notebook, klik **Select Kernel** di kanan atas, pilih **Python Environments**, lalu pilih `.venv`
   (Python 3.13.14).
4. Klik **Run All** untuk menjalankan semua sel dari atas ke bawah.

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
   Karena file `data_fer2013_5kelas_lengkap.npz` sudah ada di repository, notebook 01b langsung membaca data dari
   file tersebut tanpa membaca ulang semua foto.
3. Pelatihan di notebook 02 memakan waktu sekitar 47 menit dengan GPU RTX 4060, dan jauh lebih lama tanpa GPU.
   Menjalankan ulang notebook 02 akan menimpa file `models/model_a_cnn.pth`.
4. Model hasil pelatihan sudah ada di folder `models`. Jadi, untuk mencoba *photobooth* saja, *dataset* tidak
   diperlukan dan notebook tidak perlu dijalankan. Cukup lakukan Persiapan langkah 1 dan 2, lalu jalankan:

   ```
   .venv\Scripts\python.exe photobooth_gui.py
   ```

   Versi sederhana dijalankan dengan `.venv\Scripts\python.exe photobooth.py`.

## Cara Memakai Photobooth

Jalankan dari folder proyek di PowerShell:

```
.\.venv\Scripts\python.exe photobooth_gui.py
```

Atau aktifkan `.venv` dulu, lalu jalankan seperti biasa:

```
.\.venv\Scripts\Activate.ps1
python photobooth_gui.py
```

Jika `Activate.ps1` ditolak dengan pesan *running scripts is disabled on this system*, pakai cara pertama yang tidak
perlu mengaktifkan `.venv`.

Dalam beberapa detik, jendela **Photobooth Ekspresi** terbuka. Gambar kamera tampil di kiri, sedangkan panel
perintah, strip foto, dan tombol ada di kanan. Jangan tutup PowerShell selama *photobooth* dipakai, karena program
ikut tertutup.

1. Tekan tombol **Mulai** atau tombol Enter (khusus `photobooth_gui.py`).
2. Ikuti perintah secara berurutan: *happy*, *surprise*, lalu *angry*.
3. Kotak hijau di wajah berarti ekspresi sudah sesuai dengan keyakinan di atas 50%. Kotak merah berarti belum. Jika
   ada beberapa orang, semua wajah harus hijau.
4. Tahan ekspresi. Hitung mundur 3, 2, 1 berjalan, lalu foto diambil otomatis dan disimpan di folder `hasil_foto`.
5. Perintah berikutnya muncul otomatis. Setelah ketiga perintah selesai, panel menampilkan **Sesi selesai!**
6. Klik **Buka folder foto** untuk melihat hasilnya di File Explorer, lalu klik **Sesi baru (N)** untuk sesi
   berikutnya atau **Keluar (Q)** untuk menutup program.

Rincian cara kerja:

- Sebelum tombol **Mulai** ditekan, wajah belum dinilai. Di atas kotak wajah tertulis ekspresi yang ditebak model
  beserta tingkat keyakinannya, misalnya `happy 87%`.
- Hitung mundur baru berjalan setelah semua kotak hijau selama setengah detik. Jika ekspresi berubah lebih dari
  setengah detik saat hitung mundur berjalan, hitungan dibatalkan dan diulang dari awal.
- Setiap sesi disimpan di folder baru `hasil_foto\sesi_YYYYMMDD_HHMMSS` (tanggal dan jam sesi), berisi
  `1_happy.jpg`, `2_surprise.jpg`, dan `3_angry.jpg`. Foto disimpan tanpa kotak dan tulisan.
- Perintah yang dilewati dengan tombol S tidak menghasilkan foto.
- Versi sederhana `photobooth.py` langsung dimulai tanpa tombol **Mulai**, dengan tombol S, N, dan Q yang sama.

Tips supaya ekspresi mudah dikenali:

- *Happy*: tersenyum lebar sampai gigi terlihat.
- *Surprise*: buka mata lebar-lebar dan buka mulut.
- *Angry*: turunkan dan kerutkan alis, tatap kamera dengan tajam, lalu rapatkan bibir. Ekspresi ini paling sulit
  dikenali model, jadi tunjukkan dengan jelas.

| Tombol keyboard | Fungsi |
|---|---|
| Enter | Memulai sesi foto (khusus `photobooth_gui.py`) |
| S | Melewati perintah yang sedang berjalan |
| N | Memulai sesi baru setelah sesi selesai |
| Q | Keluar dari program |

Tombol di layar (khusus `photobooth_gui.py`):

| Tombol | Fungsi |
|---|---|
| **Mulai** | Memulai sesi foto, sama dengan tombol Enter |
| **Lewati (S)** | Melewati perintah yang sedang berjalan, tanpa foto |
| **Sesi baru (N)** | Menyiapkan sesi baru dengan folder baru, aktif setelah sesi selesai |
| **Buka folder foto** | Membuka folder foto di File Explorer |
| **Keluar (Q)** | Mematikan kamera dan menutup program |

Tombol keyboard hanya berfungsi jika jendela *photobooth* sedang aktif. Klik jendelanya sekali jika tombol keyboard
tidak merespons.

## Kalau Ada Masalah

| Masalah | Solusi |
|---|---|
| `python` tidak dikenali, atau Microsoft Store terbuka | Pasang ulang Python 3.13.14 dan centang **Add python.exe to PATH**, lalu tutup dan buka lagi PowerShell |
| `python --version` menampilkan versi selain 3.13 | Buat `.venv` dengan `& "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe" -m venv .venv`, lalu lanjutkan Persiapan langkah 2 |
| `git` tidak dikenali | Tutup dan buka lagi PowerShell setelah memasang Git. Jika masih belum dikenali, pasang ulang Git |
| Pemasangan library gagal dengan pesan `No matching distribution found` | Folder `.venv` dibuat dengan Python selain 3.13. Hapus dengan `Remove-Item -Recurse -Force .venv`, buat ulang dengan Python 3.13, lalu ulangi Persiapan langkah 2 |
| PowerShell menampilkan pesan bahwa `.venv\Scripts\python.exe` tidak dikenali | PowerShell tidak berada di folder proyek. Jalankan `cd photobooth-ekspresi` lebih dulu |
| `ModuleNotFoundError`, misalnya `No module named 'cv2'` | Jalankan program dengan `.venv\Scripts\python.exe`, bukan dengan `python` biasa |
| Pesan **Kamera tidak bisa dibuka** | Tutup aplikasi lain yang memakai kamera (Zoom, Google Meet, Microsoft Teams, aplikasi Camera). Pastikan izin kamera aktif di **Settings > Privacy & security > Camera**, termasuk **Let desktop apps access your camera** |
| Gambar kamera hitam | Buka penutup kamera atau aktifkan kamera lewat tombol di *keyboard*, lalu jalankan ulang program |
| Panel menampilkan **Tidak ada wajah terdeteksi** | Dekatkan wajah, tambah cahaya dari arah depan, dan hadapkan wajah ke kamera |
| Kotak di wajah tetap merah | Tunjukkan ekspresi lebih jelas (lihat tips di atas) atau lewati perintah dengan tombol S |
| Baris `[ WARN:... setPreferableTarget ...]` di PowerShell | Peringatan biasa dari OpenCV, program tetap berjalan normal |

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
