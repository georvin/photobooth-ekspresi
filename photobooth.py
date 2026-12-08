"""
PHOTOBOOTH EKSPRESI
Kamera laptop -> YuNet mencari semua wajah -> model CNN menebak ekspresi setiap wajah
-> foto HANYA diambil kalau SEMUA wajah sesuai perintah.

Tombol:  Q = keluar   S = lewati perintah   N = mulai sesi baru (setelah sesi selesai)
"""
import math
import os
import time
from datetime import datetime

import cv2
import numpy as np
import torch
from model_cnn import EkspresiCNN

# ============================== PENGATURAN ==============================
FILE_YUNET = "models/face_detection_yunet_2026may.onnx"
FILE_MODEL = "models/model_a_cnn.pth"
FOLDER_HASIL = "hasil_foto"
NAMA_JENDELA = "Photobooth Ekspresi"

PERINTAH = ["happy", "surprise", "angry"]     # urutan perintah (sad tidak dipakai, lihat notebook 02 Bagian 8)
KALIMAT_PERINTAH = {
    "happy": "Make a happy face!",
    "surprise": "Make a surprised face!",
    "angry": "Make an angry face!",
}

AMBANG_YAKIN = 0.5        # model harus lebih dari 50% yakin
WAKTU_STABIL = 0.5        # detik: semua harus lolos selama ini sebelum hitung mundur dimulai
WAKTU_TOLERANSI = 0.5     # detik: gagal sekejap (kurang dari ini) tidak membatalkan hitung mundur
LAMA_HITUNG_MUNDUR = 3    # detik
LAMA_PESAN_FOTO = 1.5     # detik: lama tulisan "Foto tersimpan!" tampil

# Warna dalam urutan BGR (Biru, Hijau, Merah), aturan bawaan OpenCV
HIJAU, MERAH, PUTIH, KUNING = (0, 200, 0), (0, 0, 255), (255, 255, 255), (0, 220, 255)


# ============================== FUNGSI BANTU ==============================
def tulis(gambar, teks, posisi, ukuran=0.7, warna=PUTIH, tebal=2):
    """Tulis teks dengan garis tepi hitam, supaya terbaca di latar terang maupun gelap."""
    cv2.putText(gambar, teks, posisi, cv2.FONT_HERSHEY_SIMPLEX, ukuran, (0, 0, 0), tebal + 3, cv2.LINE_AA)
    cv2.putText(gambar, teks, posisi, cv2.FONT_HERSHEY_SIMPLEX, ukuran, warna, tebal, cv2.LINE_AA)


def tulis_tengah(gambar, teks, y, ukuran=0.8, warna=PUTIH, tebal=2):
    """Tulis teks di tengah-tengah gambar (secara mendatar)."""
    lebar_teks = cv2.getTextSize(teks, cv2.FONT_HERSHEY_SIMPLEX, ukuran, tebal)[0][0]
    tulis(gambar, teks, ((gambar.shape[1] - lebar_teks) // 2, y), ukuran, warna, tebal)


def gelapkan(gambar, x1, y1, x2, y2, kekuatan=0.55):
    """Gelapkan sebagian gambar, sebagai latar belakang tulisan."""
    bagian = gambar[y1:y2, x1:x2]
    gambar[y1:y2, x1:x2] = (bagian * (1 - kekuatan)).astype(np.uint8)


def potong_wajah(frame_abu, kotak):
    """Potong wajah berbentuk persegi (dengan sedikit ruang), lalu kecilkan ke 48x48 seperti foto FER2013."""
    x, y, w, h = kotak
    sisi = int(max(w, h) * 1.1)
    tengah_x, tengah_y = x + w // 2, y + h // 2
    x1, y1 = max(tengah_x - sisi // 2, 0), max(tengah_y - sisi // 2, 0)
    x2, y2 = min(x1 + sisi, frame_abu.shape[1]), min(y1 + sisi, frame_abu.shape[0])
    wajah = frame_abu[y1:y2, x1:x2]
    if wajah.size == 0:
        return None
    return cv2.resize(wajah, (48, 48), interpolation=cv2.INTER_AREA)


def tebak_ekspresi(frame, pencari_wajah, model, perangkat):
    """Cari semua wajah, lalu tebak ekspresinya. Hasil: daftar (kotak, peluang 5 ekspresi)."""
    tinggi, lebar = frame.shape[:2]
    pencari_wajah.setInputSize((lebar, tinggi))
    _, daftar_wajah = pencari_wajah.detect(frame)
    if daftar_wajah is None:
        return []

    frame_abu = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    daftar_kotak, daftar_potongan = [], []
    for wajah in daftar_wajah:
        kotak = wajah[:4].astype(int)
        potongan = potong_wajah(frame_abu, kotak)
        if potongan is not None:
            daftar_kotak.append(kotak)
            daftar_potongan.append(potongan)
    if not daftar_potongan:
        return []

    # Resep yang SAMA seperti saat latihan: hitam-putih, 48x48, dibagi 255
    masukan = torch.from_numpy(np.stack(daftar_potongan)).float().div(255).unsqueeze(1).to(perangkat)
    with torch.no_grad():
        peluang = torch.softmax(model(masukan), dim=1).cpu().numpy()
    return list(zip(daftar_kotak, peluang))


def buat_nama_folder_sesi():
    """Nama folder unik untuk setiap sesi, berdasarkan tanggal dan jam."""
    return os.path.join(FOLDER_HASIL, datetime.now().strftime("sesi_%Y%m%d_%H%M%S"))


# ============================== PROGRAM UTAMA ==============================
def main():
    perangkat = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Muat model ekspresi (hasil notebook 02) dan pencari wajah YuNet
    simpanan = torch.load(FILE_MODEL, map_location=perangkat)
    EKSPRESI = simpanan["ekspresi"]
    model = EkspresiCNN(jumlah_kelas=len(EKSPRESI)).to(perangkat)
    model.load_state_dict(simpanan["bobot"])
    model.eval()
    pencari_wajah = cv2.FaceDetectorYN.create(FILE_YUNET, "", (320, 320), 0.7, 0.3, 5000)

    # 2. Nyalakan kamera dan siapkan jendela (bisa diperbesar)
    kamera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not kamera.isOpened():
        raise SystemExit("Kamera tidak bisa dibuka. Pastikan kamera tidak sedang dipakai aplikasi lain (Meet, Zoom, dll).")
    cv2.namedWindow(NAMA_JENDELA, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(NAMA_JENDELA, 960, 720)

    # 3. Keadaan awal sesi
    indeks_perintah = 0                     # perintah ke berapa (0 = yang pertama)
    folder_sesi = buat_nama_folder_sesi()
    jumlah_foto_sesi = 0
    mode = "MENUNGGU"                       # MENUNGGU -> HITUNG_MUNDUR -> FOTO_TERSIMPAN -> ... -> SELESAI
    waktu_mulai_lolos = None                # sejak kapan semua wajah lolos tanpa putus
    waktu_mulai_gagal = None                # sejak kapan ada wajah yang gagal tanpa putus
    waktu_mulai_hitung = None
    waktu_foto = None

    while True:
        berhasil, frame = kamera.read()
        if not berhasil:
            print("Gagal membaca gambar dari kamera.")
            break
        frame = cv2.flip(frame, 1)          # cerminkan, supaya terasa seperti bercermin
        frame_bersih = frame.copy()         # salinan tanpa kotak dan tulisan, untuk disimpan
        tinggi, lebar = frame.shape[:2]
        sekarang = time.time()
        maju_ke_perintah_berikutnya = False

        if mode in ("MENUNGGU", "HITUNG_MUNDUR"):
            target = PERINTAH[indeks_perintah]
            hasil = tebak_ekspresi(frame, pencari_wajah, model, perangkat)

            # 4. Periksa setiap wajah: tebakan = perintah DAN keyakinan > ambang
            jumlah_belum = 0
            for kotak, peluang in hasil:
                i = int(peluang.argmax())
                lolos = EKSPRESI[i] == target and peluang[i] > AMBANG_YAKIN
                if not lolos:
                    jumlah_belum += 1
                x, y, w, h = kotak
                warna = HIJAU if lolos else MERAH
                cv2.rectangle(frame, (x, y), (x + w, y + h), warna, 3)
                tulis(frame, f"{EKSPRESI[i]} {peluang[i]:.0%}", (x, y - 10), warna=warna)
            semua_lolos = len(hasil) > 0 and jumlah_belum == 0

            # 5. Peredam kedipan: catat sejak kapan keadaan lolos / gagal bertahan
            if semua_lolos:
                waktu_mulai_gagal = None
                if waktu_mulai_lolos is None:
                    waktu_mulai_lolos = sekarang
            else:
                waktu_mulai_lolos = None
                if waktu_mulai_gagal is None:
                    waktu_mulai_gagal = sekarang

            # 6. Atur jalannya hitung mundur
            if mode == "MENUNGGU":
                if waktu_mulai_lolos is not None and sekarang - waktu_mulai_lolos >= WAKTU_STABIL:
                    mode = "HITUNG_MUNDUR"
                    waktu_mulai_hitung = sekarang
            else:  # HITUNG_MUNDUR
                if waktu_mulai_gagal is not None and sekarang - waktu_mulai_gagal >= WAKTU_TOLERANSI:
                    mode = "MENUNGGU"                      # gagal terlalu lama: hitungan diulang
                elif sekarang - waktu_mulai_hitung >= LAMA_HITUNG_MUNDUR and semua_lolos:
                    # JEPRET! Simpan gambar bersih tanpa kotak dan tulisan
                    os.makedirs(folder_sesi, exist_ok=True)
                    nama_file = os.path.join(folder_sesi, f"{indeks_perintah + 1}_{target}.jpg")
                    cv2.imwrite(nama_file, frame_bersih)
                    print("Foto tersimpan:", nama_file)
                    jumlah_foto_sesi += 1
                    mode = "FOTO_TERSIMPAN"
                    waktu_foto = sekarang

            # 7. Tampilan: perintah di atas, pesan dan angka hitung mundur di bawah
            gelapkan(frame, 0, 0, lebar, 75)
            tulis_tengah(frame, f"Foto {indeks_perintah + 1}/{len(PERINTAH)}", 25, ukuran=0.6)
            tulis_tengah(frame, KALIMAT_PERINTAH[target], 62, ukuran=1.0, warna=KUNING)

            if len(hasil) == 0:
                pesan, warna_pesan = "Tidak ada wajah terdeteksi", MERAH
            elif jumlah_belum > 0:
                pesan, warna_pesan = f"Masih ada {jumlah_belum} orang yang belum {target}!", MERAH
            elif mode == "MENUNGGU":
                pesan, warna_pesan = "Tahan ekspresinya...", HIJAU
            else:
                pesan, warna_pesan = "", HIJAU

            # Angka hitung mundur di bawah, supaya tidak menutupi wajah
            if mode == "HITUNG_MUNDUR":
                angka = max(1, math.ceil(LAMA_HITUNG_MUNDUR - (sekarang - waktu_mulai_hitung)))
                tulis_tengah(frame, str(angka), tinggi - 30, ukuran=3, warna=PUTIH, tebal=6)
                y_pesan = tinggi - 125
            else:
                y_pesan = tinggi - 50
            if pesan:
                tulis_tengah(frame, pesan, y_pesan, warna=warna_pesan)

        elif mode == "FOTO_TERSIMPAN":
            if sekarang - waktu_foto < 0.15:
                frame[:] = 255                              # efek kilat putih
            else:
                frame = frame_bersih
                tulis_tengah(frame, "Foto tersimpan!", tinggi // 2, ukuran=1.5, warna=HIJAU, tebal=3)
            if sekarang - waktu_foto >= LAMA_PESAN_FOTO:
                maju_ke_perintah_berikutnya = True

        elif mode == "SELESAI":
            gelapkan(frame, 0, 0, lebar, tinggi, kekuatan=0.6)
            tulis_tengah(frame, "Sesi selesai!", tinggi // 2 - 60, ukuran=1.5, warna=HIJAU, tebal=3)
            if jumlah_foto_sesi > 0:
                tulis_tengah(frame, f"{jumlah_foto_sesi} foto tersimpan di folder:", tinggi // 2, ukuran=0.7)
                tulis_tengah(frame, folder_sesi, tinggi // 2 + 35, ukuran=0.7, warna=KUNING)
            else:
                tulis_tengah(frame, "Tidak ada foto yang tersimpan", tinggi // 2, ukuran=0.7)
            tulis_tengah(frame, "Tekan N untuk sesi baru, Q untuk keluar", tinggi // 2 + 90, ukuran=0.7)

        if mode in ("MENUNGGU", "HITUNG_MUNDUR"):
            tulis(frame, "Q: keluar   S: lewati", (10, tinggi - 12), ukuran=0.5)
        cv2.imshow(NAMA_JENDELA, frame)

        # 8. Tombol keyboard
        tombol = cv2.waitKey(1) & 0xFF
        if tombol in (ord("q"), ord("Q")):
            break
        if tombol in (ord("s"), ord("S")) and mode in ("MENUNGGU", "HITUNG_MUNDUR"):
            print(f"Perintah '{PERINTAH[indeks_perintah]}' dilewati.")
            maju_ke_perintah_berikutnya = True
        if tombol in (ord("n"), ord("N")) and mode == "SELESAI":
            indeks_perintah, jumlah_foto_sesi = 0, 0
            folder_sesi = buat_nama_folder_sesi()
            mode = "MENUNGGU"
        if cv2.getWindowProperty(NAMA_JENDELA, cv2.WND_PROP_VISIBLE) < 1:
            break

        # 9. Pindah ke perintah berikutnya, atau selesai kalau perintahnya sudah habis
        if maju_ke_perintah_berikutnya:
            indeks_perintah += 1
            waktu_mulai_lolos, waktu_mulai_gagal = None, None
            mode = "SELESAI" if indeks_perintah >= len(PERINTAH) else "MENUNGGU"

    kamera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()