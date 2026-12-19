# -*- coding: utf-8 -*-
"""
Jalankan ke-25 program (main.py di setiap folder) secara berurutan.
- Grafik tiap program tersimpan di <folder>/grafik/
- Teks keluaran tiap program disalin ke <folder>/output_program.txt
Grafik tidak ditampilkan di layar (backend Agg) agar proses tidak berhenti.

Cara menjalankan:  python run_all.py
                   python run_all.py 05 12     (hanya folder yang diawali 05 dan 12)
"""
import os
import subprocess
import sys
import time

AKAR = os.path.dirname(os.path.abspath(__file__))


def daftar_folder(filter_awalan):
    folder = sorted(f for f in os.listdir(AKAR)
                    if os.path.isdir(os.path.join(AKAR, f)) and f[:2].isdigit()
                    and os.path.isfile(os.path.join(AKAR, f, "main.py")))
    if filter_awalan:
        folder = [f for f in folder if any(f.startswith(a) for a in filter_awalan)]
    return folder


def main():
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
    total_mulai = time.perf_counter()
    gagal = []
    for f in daftar_folder(sys.argv[1:]):
        lokasi = os.path.join(AKAR, f)
        mulai = time.perf_counter()
        hasil = subprocess.run([sys.executable, "main.py"], cwd=lokasi, env=env,
                               capture_output=True, text=True, encoding="utf-8")
        with open(os.path.join(lokasi, "output_program.txt"), "w", encoding="utf-8") as fh:
            fh.write(hasil.stdout)
        lama = time.perf_counter() - mulai
        status = "OK   " if hasil.returncode == 0 else "GAGAL"
        print(f"{status} {f:34s} {lama:6.1f} detik")
        if hasil.returncode != 0:
            gagal.append(f)
            print(hasil.stderr[-2000:])
    print(f"\nSelesai dalam {time.perf_counter() - total_mulai:.1f} detik"
          + (f"; gagal: {gagal}" if gagal else "; semua program berhasil."))
    sys.exit(1 if gagal else 0)


if __name__ == "__main__":
    main()
