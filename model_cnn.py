"""
Arsitektur CNN untuk mengenali 5 ekspresi wajah dari foto 48x48 hitam-putih.
File ini dipakai oleh notebook latihan DAN oleh program photobooth,
supaya keduanya memakai "otak" dengan susunan yang persis sama.
"""

import torch.nn as nn


def blok_konvolusi(saluran_masuk, saluran_keluar):
    """Satu blok: 2x (konvolusi -> normalisasi -> ReLU), lalu ukuran gambar diperkecil setengahnya."""
    return nn.Sequential(
        nn.Conv2d(saluran_masuk, saluran_keluar, kernel_size=3, padding=1),
        nn.BatchNorm2d(saluran_keluar),
        nn.ReLU(),
        nn.Conv2d(saluran_keluar, saluran_keluar, kernel_size=3, padding=1),
        nn.BatchNorm2d(saluran_keluar),
        nn.ReLU(),
        nn.MaxPool2d(2),       # perkecil ukuran gambar setengahnya
        nn.Dropout(0.25),      # matikan 25% sinyal secara acak saat belajar
    )


class EkspresiCNN(nn.Module):
    def __init__(self, jumlah_kelas=5):
        super().__init__()
        # Bagian "mata": mencari pola di foto, dari yang sederhana ke yang rumit
        self.fitur = nn.Sequential(
            blok_konvolusi(1, 32),     # 48x48 -> 24x24 : pola sederhana (garis, tepi)
            blok_konvolusi(32, 64),    # 24x24 -> 12x12 : pola menengah (sudut mata, lengkung bibir)
            blok_konvolusi(64, 128),   # 12x12 -> 6x6   : pola rumit (bentuk mata dan mulut)
        )
        # Bagian "pengambil keputusan": menggabungkan semua pola menjadi tebakan ekspresi
        self.penentu = nn.Sequential(
            nn.Flatten(),                   # 128 x 6 x 6 = 4608 angka dijejer menjadi satu baris
            nn.Linear(128 * 6 * 6, 256),
            nn.ReLU(),
            nn.Dropout(0.5),                # matikan 50% sinyal secara acak saat belajar
            nn.Linear(256, jumlah_kelas),   # keluaran: 1 skor untuk setiap ekspresi
        )

    def forward(self, x):
        return self.penentu(self.fitur(x))