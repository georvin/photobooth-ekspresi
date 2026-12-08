"""
PHOTOBOOTH EKSPRESI - VERSI GUI
Bagian machine learning-nya SAMA PERSIS dengan photobooth.py: model, pencari wajah YuNet,
fungsi tebak_ekspresi, dan semua pengaturannya diambil langsung dari file itu.
File ini hanya mengganti tampilannya: gambar kamera di kiri, panel dan tombol di kanan,
dengan tema photobooth klasik (marun, krem, hitam).

Cara menjalankan:  python photobooth_gui.py
Tombol keyboard:  Enter = mulai   Q = keluar   S = lewati perintah   N = sesi baru
"""
import math
import os
import time
import tkinter as tk
from tkinter import messagebox

import cv2
import torch
from PIL import Image, ImageTk

import photobooth as pb               # pengaturan dan fungsi dari photobooth.py
from model_cnn import EkspresiCNN

# ============================== PENGATURAN TAMPILAN ==============================
LEBAR_KAMERA = 720                    # lebar gambar kamera di layar (piksel)
LEBAR_SLOT, TINGGI_SLOT = 80, 60      # ukuran satu foto di strip film (piksel)
HURUF = "Segoe UI"                    # huruf bawaan Windows

# Warna tema photobooth klasik
MARUN, MARUN_TERANG = "#8E1B1B", "#A82A2A"
KREM, KREM_GELAP = "#F6E7C8", "#E3CFA6"
HITAM, HITAM_TERANG = "#1A1A1A", "#3A3A3A"
EMAS = "#E8C27A"
ABU_TEKS = "#6E6250"
HIJAU_TEKS, MERAH_TEKS = "#1E7A42", "#B8342A"


def ke_gambar_tk(frame, lebar):
    """Ubah gambar OpenCV (urutan warna BGR) menjadi gambar yang bisa ditampilkan Tkinter."""
    tinggi = round(frame.shape[0] * lebar / frame.shape[1])
    cara = cv2.INTER_AREA if lebar < frame.shape[1] else cv2.INTER_LINEAR
    gambar = cv2.resize(frame, (lebar, tinggi), interpolation=cara)
    return ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(gambar, cv2.COLOR_BGR2RGB)))


def buat_tombol(induk, teks, perintah, utama=False):
    """Tombol datar: marun untuk aksi utama (Mulai), hitam untuk yang lain."""
    return tk.Button(induk, text=teks, command=perintah, relief="flat", bd=0, cursor="hand2",
                     font=(HURUF, 13 if utama else 10, "bold"), pady=8 if utama else 5,
                     bg=MARUN if utama else HITAM, fg=KREM,
                     activebackground=MARUN_TERANG if utama else HITAM_TERANG, activeforeground=KREM,
                     disabledforeground=ABU_TEKS)


class AplikasiPhotobooth:
    def __init__(self, jendela, kamera):
        self.jendela = jendela
        self.kamera = kamera
        self.jadwal = None
        self.mode_terakhir = None

        # 1. Muat model ekspresi dan pencari wajah YuNet (sama seperti photobooth.py)
        self.perangkat = "cuda" if torch.cuda.is_available() else "cpu"
        simpanan = torch.load(pb.FILE_MODEL, map_location=self.perangkat)
        self.ekspresi = simpanan["ekspresi"]
        self.model = EkspresiCNN(jumlah_kelas=len(self.ekspresi)).to(self.perangkat)
        self.model.load_state_dict(simpanan["bobot"])
        self.model.eval()
        self.pencari_wajah = cv2.FaceDetectorYN.create(pb.FILE_YUNET, "", (320, 320), 0.7, 0.3, 5000)

        # 2. Susun tampilan
        jendela.title("Photobooth Ekspresi")
        jendela.configure(bg=MARUN)
        jendela.resizable(False, False)

        # Judul di atas, diapit dua garis emas
        judul = tk.Frame(jendela, bg=MARUN)
        judul.grid(row=0, column=0, columnspan=2, sticky="ew", padx=16, pady=(12, 0))
        tk.Frame(judul, bg=EMAS, height=2).pack(side="left", fill="x", expand=True)
        tk.Label(judul, text="PHOTOBOOTH EKSPRESI", font=(HURUF, 16, "bold"), fg=KREM, bg=MARUN,
                 padx=16).pack(side="left")
        tk.Frame(judul, bg=EMAS, height=2).pack(side="left", fill="x", expand=True)

        # Kiri: gambar kamera dengan bingkai krem
        bingkai = tk.Frame(jendela, bg=KREM, padx=8, pady=8)
        bingkai.grid(row=1, column=0, padx=(16, 10), pady=(10, 16))
        self.layar = tk.Label(bingkai, bg=KREM, bd=0)
        self.layar.pack()

        # Kanan: panel krem
        panel = tk.Frame(jendela, bg=KREM, padx=16, pady=14)
        panel.grid(row=1, column=1, sticky="ns", padx=(0, 16), pady=(10, 16))

        # Bagian bawah panel: tombol paling bawah, strip film di atasnya
        kotak_tombol = tk.Frame(panel, bg=KREM)
        kotak_tombol.pack(side="bottom", fill="x")
        kotak_tombol.columnconfigure(0, weight=1, uniform="tombol")
        kotak_tombol.columnconfigure(1, weight=1, uniform="tombol")
        self.tombol_mulai = buat_tombol(kotak_tombol, "Mulai", self.mulai, utama=True)
        self.tombol_lewati = buat_tombol(kotak_tombol, "Lewati (S)", self.lewati)
        self.tombol_baru = buat_tombol(kotak_tombol, "Sesi baru (N)", self.sesi_baru)
        tombol_folder = buat_tombol(kotak_tombol, "Buka folder foto", self.buka_folder)
        tombol_keluar = buat_tombol(kotak_tombol, "Keluar (Q)", self.keluar)
        self.tombol_mulai.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        self.tombol_lewati.grid(row=1, column=0, sticky="ew", padx=(0, 3), pady=(0, 6))
        self.tombol_baru.grid(row=1, column=1, sticky="ew", padx=(3, 0), pady=(0, 6))
        tombol_folder.grid(row=2, column=0, sticky="ew", padx=(0, 3))
        tombol_keluar.grid(row=2, column=1, sticky="ew", padx=(3, 0))

        jumlah = len(pb.PERINTAH)
        self.strip = tk.Canvas(panel, bg=HITAM, highlightthickness=0,
                               width=20 + jumlah * LEBAR_SLOT + (jumlah - 1) * 8, height=TINGGI_SLOT + 32)
        self.strip.pack(side="bottom", pady=(4, 14))
        tk.Label(panel, text="STRIP FOTO", font=(HURUF, 9, "bold"), fg=ABU_TEKS, bg=KREM).pack(side="bottom", anchor="w")

        # Bagian atas panel: perintah, daftar perintah, pesan, dan angka hitung mundur
        self.teks_nomor = tk.Label(panel, font=(HURUF, 10, "bold"), fg=MARUN, bg=KREM)
        self.teks_nomor.pack(anchor="w")
        self.teks_perintah = tk.Label(panel, font=(HURUF, 18, "bold"), bg=KREM, wraplength=270, justify="left")
        self.teks_perintah.pack(anchor="w")
        self.teks_daftar = []                 # satu baris untuk setiap perintah
        for _ in pb.PERINTAH:
            baris = tk.Label(panel, font=(HURUF, 11), bg=KREM)
            baris.pack(anchor="w")
            self.teks_daftar.append(baris)
        self.teks_status = tk.Label(panel, font=(HURUF, 12, "bold"), bg=KREM, wraplength=270, justify="left",
                                    height=3, anchor="nw")
        self.teks_status.pack(anchor="w", fill="x", pady=(12, 0))
        self.teks_hitung = tk.Label(panel, font=(HURUF, 36, "bold"), fg=MARUN, bg=KREM, height=1)
        self.teks_hitung.pack()

        # Tombol keyboard, dan tanda silang di pojok jendela
        jendela.bind("<Key>", self.tekan_keyboard)
        jendela.protocol("WM_DELETE_WINDOW", self.keluar)

        # 3. Siapkan sesi pertama (menunggu tombol Mulai), lalu jalankan putaran kamera
        self.sesi_baru()
        self.langkah()

    # ------------------------------ PUTARAN UTAMA ------------------------------
    def langkah(self):
        """Satu putaran: ambil gambar, periksa semua wajah, atur hitung mundur, lalu tampilkan."""
        berhasil, frame = self.kamera.read()
        if not berhasil:
            messagebox.showerror("Photobooth Ekspresi", "Gagal membaca gambar dari kamera.")
            self.keluar()
            return
        frame = cv2.flip(frame, 1)            # cerminkan, supaya terasa seperti bercermin
        frame_bersih = frame.copy()           # salinan tanpa kotak dan tulisan, untuk disimpan
        sekarang = time.time()
        status, warna_status, angka = "", HITAM, ""

        if self.mode == "SIAP":
            status = "Tekan Mulai kalau semua sudah siap."   # kamera menyala, wajah belum dinilai

        if self.mode in ("MENUNGGU", "HITUNG_MUNDUR"):
            target = pb.PERINTAH[self.indeks]
            hasil = pb.tebak_ekspresi(frame, self.pencari_wajah, self.model, self.perangkat)

            # 4. Periksa setiap wajah: tebakan = perintah DAN keyakinan > 50% (sama seperti photobooth.py)
            jumlah_belum = 0
            for kotak, peluang in hasil:
                i = int(peluang.argmax())
                lolos = self.ekspresi[i] == target and peluang[i] > pb.AMBANG_YAKIN
                if not lolos:
                    jumlah_belum += 1
                x, y, w, h = kotak
                warna = pb.HIJAU if lolos else pb.MERAH
                cv2.rectangle(frame, (x, y), (x + w, y + h), warna, 3)
                pb.tulis(frame, f"{self.ekspresi[i]} {peluang[i]:.0%}", (x, y - 10), warna=warna)
            semua_lolos = len(hasil) > 0 and jumlah_belum == 0

            # 5. Peredam kedipan: catat sejak kapan keadaan lolos / gagal bertahan
            if semua_lolos:
                self.waktu_mulai_gagal = None
                if self.waktu_mulai_lolos is None:
                    self.waktu_mulai_lolos = sekarang
            else:
                self.waktu_mulai_lolos = None
                if self.waktu_mulai_gagal is None:
                    self.waktu_mulai_gagal = sekarang

            # 6. Atur jalannya hitung mundur, lalu jepret
            if self.mode == "MENUNGGU":
                if self.waktu_mulai_lolos is not None and sekarang - self.waktu_mulai_lolos >= pb.WAKTU_STABIL:
                    self.mode = "HITUNG_MUNDUR"
                    self.waktu_mulai_hitung = sekarang
            else:  # HITUNG_MUNDUR
                if self.waktu_mulai_gagal is not None and sekarang - self.waktu_mulai_gagal >= pb.WAKTU_TOLERANSI:
                    self.mode = "MENUNGGU"                     # gagal terlalu lama: hitungan diulang
                elif sekarang - self.waktu_mulai_hitung >= pb.LAMA_HITUNG_MUNDUR and semua_lolos:
                    self.simpan_foto(frame_bersih, target)
                    self.mode = "FOTO_TERSIMPAN"
                    self.waktu_foto = sekarang

            # Pesan di panel
            if len(hasil) == 0:
                status, warna_status = "Tidak ada wajah terdeteksi", MERAH_TEKS
            elif jumlah_belum > 0:
                status, warna_status = f"Masih ada {jumlah_belum} orang yang belum {target}!", MERAH_TEKS
            elif self.mode == "MENUNGGU":
                status, warna_status = "Tahan ekspresinya...", HIJAU_TEKS
            elif self.mode == "HITUNG_MUNDUR":
                status, warna_status = "Tahan, foto diambil dalam:", HIJAU_TEKS
            if self.mode == "HITUNG_MUNDUR":
                angka = str(max(1, math.ceil(pb.LAMA_HITUNG_MUNDUR - (sekarang - self.waktu_mulai_hitung))))

        if self.mode == "FOTO_TERSIMPAN":
            if sekarang - self.waktu_foto < 0.15:
                frame[:] = 255                                 # efek kilat putih
            else:
                frame = frame_bersih
            status, warna_status = "Foto tersimpan!", HIJAU_TEKS
            if sekarang - self.waktu_foto >= pb.LAMA_PESAN_FOTO:
                self.perintah_berikutnya()

        if self.mode == "SELESAI":
            frame = frame_bersih
            if self.jumlah_foto > 0:
                status = f"{self.jumlah_foto} foto tersimpan. Tekan Buka folder foto untuk melihatnya."
            else:
                status = "Tidak ada foto yang tersimpan"
            warna_status = HITAM

        # 7. Tampilkan gambar kamera dan perbarui panel
        gambar = ke_gambar_tk(frame, LEBAR_KAMERA)
        self.layar.configure(image=gambar)
        self.layar.image = gambar                              # simpan, supaya gambarnya tidak hilang
        self.perbarui_panel(status, warna_status, angka)
        self.jadwal = self.jendela.after(1, self.langkah)

    def perbarui_panel(self, status, warna_status, angka):
        """Tulis perintah, daftar perintah, pesan, dan angka hitung mundur di panel kanan."""
        if self.mode == "SIAP":
            nomor, perintah, warna_perintah = "SESI BARU", "Siap berfoto?", HITAM
        elif self.mode == "SELESAI":
            nomor, perintah, warna_perintah = "SELESAI", "Sesi selesai!", HIJAU_TEKS
        else:
            nomor = f"FOTO {self.indeks + 1}/{len(pb.PERINTAH)}"
            perintah, warna_perintah = pb.KALIMAT_PERINTAH[pb.PERINTAH[self.indeks]], HITAM
        self.teks_nomor.configure(text=nomor)
        self.teks_perintah.configure(text=perintah, fg=warna_perintah)

        for urutan, (nama, baris) in enumerate(zip(pb.PERINTAH, self.teks_daftar)):
            hasil = self.hasil_perintah[urutan]
            if hasil:                                          # "tersimpan" atau "dilewati"
                warna = HIJAU_TEKS if hasil == "tersimpan" else ABU_TEKS
                baris.configure(text=f"{urutan + 1}. {nama}: {hasil}", fg=warna, font=(HURUF, 11))
            elif urutan == self.indeks and self.mode in ("MENUNGGU", "HITUNG_MUNDUR"):
                baris.configure(text=f"{urutan + 1}. {nama}: sekarang", fg=HITAM, font=(HURUF, 11, "bold"))
            else:
                baris.configure(text=f"{urutan + 1}. {nama}", fg=ABU_TEKS, font=(HURUF, 11))

        self.teks_status.configure(text=status, fg=warna_status)
        self.teks_hitung.configure(text=angka)

        if self.mode != self.mode_terakhir:                    # tombol cukup diatur ulang kalau keadaannya berubah
            self.mode_terakhir = self.mode
            self.atur_tombol(self.tombol_mulai, self.mode == "SIAP", MARUN)
            self.atur_tombol(self.tombol_lewati, self.mode in ("MENUNGGU", "HITUNG_MUNDUR"), HITAM)
            self.atur_tombol(self.tombol_baru, self.mode == "SELESAI", HITAM)

    def atur_tombol(self, tombol, aktif, warna):
        """Aktifkan atau matikan tombol. Tombol yang mati diberi warna pudar."""
        tombol.configure(state="normal" if aktif else "disabled", bg=warna if aktif else KREM_GELAP)

    def gambar_strip(self):
        """Gambar ulang strip film: lubang di tepi atas dan bawah, lalu satu kotak untuk setiap perintah."""
        kanvas = self.strip
        kanvas.delete("all")
        lebar, tinggi = int(kanvas["width"]), int(kanvas["height"])
        for x in range(8, lebar - 8, 14):
            kanvas.create_rectangle(x, 4, x + 7, 9, fill=KREM_GELAP, outline="")
            kanvas.create_rectangle(x, tinggi - 9, x + 7, tinggi - 4, fill=KREM_GELAP, outline="")
        for urutan, nama in enumerate(pb.PERINTAH):
            x, y = 10 + urutan * (LEBAR_SLOT + 8), 16
            tengah_x, tengah_y = x + LEBAR_SLOT // 2, y + TINGGI_SLOT // 2
            if self.foto_strip[urutan] is not None:
                kanvas.create_image(tengah_x, tengah_y, image=self.foto_strip[urutan])
            else:
                kanvas.create_rectangle(x, y, x + LEBAR_SLOT, y + TINGGI_SLOT, fill="#2E2E2E", outline="#555555")
                teks = "dilewati" if self.hasil_perintah[urutan] == "dilewati" else nama
                kanvas.create_text(tengah_x, tengah_y, text=teks, fill="#A8A8A8", font=(HURUF, 9))

    # ------------------------------ AKSI ------------------------------
    def simpan_foto(self, frame_bersih, target):
        """Simpan gambar bersih tanpa kotak dan tulisan, lalu pasang versi kecilnya di strip film."""
        os.makedirs(self.folder_sesi, exist_ok=True)
        nama_file = os.path.join(self.folder_sesi, f"{self.indeks + 1}_{target}.jpg")
        cv2.imwrite(nama_file, frame_bersih)
        print("Foto tersimpan:", nama_file)
        self.jumlah_foto += 1
        self.hasil_perintah[self.indeks] = "tersimpan"
        self.foto_strip[self.indeks] = ke_gambar_tk(frame_bersih, LEBAR_SLOT)
        self.gambar_strip()

    def perintah_berikutnya(self):
        """Pindah ke perintah berikutnya, atau selesai kalau perintahnya sudah habis."""
        self.indeks += 1
        self.waktu_mulai_lolos, self.waktu_mulai_gagal = None, None
        self.mode = "SELESAI" if self.indeks >= len(pb.PERINTAH) else "MENUNGGU"

    def sesi_baru(self):
        """Siapkan sesi baru dengan folder baru, lalu tunggu tombol Mulai."""
        self.indeks = 0
        self.hasil_perintah = [""] * len(pb.PERINTAH)       # "tersimpan" atau "dilewati"
        self.foto_strip = [None] * len(pb.PERINTAH)         # foto kecil untuk strip film
        self.folder_sesi = pb.buat_nama_folder_sesi()
        self.jumlah_foto = 0
        self.mode = "SIAP"                    # SIAP -> MENUNGGU -> HITUNG_MUNDUR -> FOTO_TERSIMPAN -> ... -> SELESAI
        self.waktu_mulai_lolos = None
        self.waktu_mulai_gagal = None
        self.waktu_mulai_hitung = None
        self.waktu_foto = None
        self.gambar_strip()

    def mulai(self):
        """Mulai menilai wajah, dari perintah pertama."""
        if self.mode == "SIAP":
            self.mode = "MENUNGGU"
            self.waktu_mulai_lolos, self.waktu_mulai_gagal = None, None

    def lewati(self):
        """Lewati perintah yang sedang berjalan."""
        if self.mode in ("MENUNGGU", "HITUNG_MUNDUR"):
            print(f"Perintah '{pb.PERINTAH[self.indeks]}' dilewati.")
            self.hasil_perintah[self.indeks] = "dilewati"
            self.gambar_strip()
            self.perintah_berikutnya()

    def buka_folder(self):
        """Buka folder foto sesi ini di File Explorer."""
        folder = self.folder_sesi if os.path.isdir(self.folder_sesi) else pb.FOLDER_HASIL
        os.makedirs(folder, exist_ok=True)
        if hasattr(os, "startfile"):           # os.startfile hanya ada di Windows
            os.startfile(os.path.abspath(folder))

    def tekan_keyboard(self, kejadian):
        huruf = kejadian.char.lower()
        if kejadian.keysym == "Return":
            self.mulai()
        elif huruf == "q":
            self.keluar()
        elif huruf == "s":
            self.lewati()
        elif huruf == "n" and self.mode == "SELESAI":
            self.sesi_baru()

    def keluar(self):
        """Hentikan putaran kamera, matikan kamera, lalu tutup jendela."""
        if self.jadwal is not None:
            self.jendela.after_cancel(self.jadwal)
        self.kamera.release()
        self.jendela.destroy()


def main():
    jendela = tk.Tk()
    kamera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not kamera.isOpened():
        jendela.withdraw()
        messagebox.showerror("Photobooth Ekspresi",
                             "Kamera tidak bisa dibuka. Pastikan kamera tidak sedang dipakai aplikasi lain (Meet, Zoom, dll).")
        return
    AplikasiPhotobooth(jendela, kamera)
    jendela.mainloop()


if __name__ == "__main__":
    main()
