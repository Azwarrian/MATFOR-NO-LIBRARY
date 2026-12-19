# -*- coding: utf-8 -*-
"""
=====================================================================
 UAS MATEMATIKA INFORMATIKA II
 13. MATRIX CHAIN MULTIPLICATION (pemrograman dinamis)
---------------------------------------------------------------------
 Jurnal : Thota, S., Bikku, T., & Rakshitha T. (2025). Hybrid optimization
          technique for matrix chain multiplication using Strassen's
          algorithm. F1000Research, 14:341 (versi 2).
 Link   : https://f1000research.com/articles/14-341
 DOI    : https://doi.org/10.12688/f1000research.162848.2
---------------------------------------------------------------------
 Masalah: rantai A1 A2 ... An, Ai berukuran p[i-1] x p[i].
   Hasil kali tidak bergantung urutan kurung, tetapi JUMLAH perkalian skalar
   sangat bergantung urutan kurung.
   Biaya mengalikan (a x b)(b x c) = a x b x c perkalian skalar.
 Rumus pemrograman dinamis:
   m[i,i] = 0
   m[i,j] = min_{i <= k < j} ( m[i,k] + m[k+1,j] + p[i-1] x p[k] x p[j] )
   s[i,j] = k yang memberi minimum (tempat kurung dipisah)
   Kompleksitas O(n^3), sedangkan jumlah urutan kurung = bilangan Catalan
   C(n-1) yang tumbuh eksponensial.
---------------------------------------------------------------------
 BAGIAN A - contoh jurnal p = [10, 30, 5, 60, 20] (angka SAMA dengan perhitungan_manual.md)
 BAGIAN B - waktu nyata, rantai acak, DP vs brute force + grafik
 Cara menjalankan : python main.py      (butuh matplotlib saja, TANPA numpy)
=====================================================================
"""
import math
import os
import random
import sys
import time
from functools import lru_cache
from operator import mul

import matplotlib
import matplotlib.pyplot as plt

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

FOLDER = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(FOLDER, "grafik")
os.makedirs(OUT, exist_ok=True)
WARNA = ["#257de0", "#f47230", "#00b894", "#f2a600",
         "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
ABU = "#c2c2c2"
plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 150, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": "#c2c2c2", "axes.linewidth": 0.8, "axes.labelcolor": "#191919",
    "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": "#666666", "ytick.color": "#666666",
    "legend.frameon": False, "lines.linewidth": 2,
    "axes.prop_cycle": plt.cycler(color=WARNA), "axes.axisbelow": True,
})
P_JURNAL = [10, 30, 5, 60, 20]


def simpan(fig, nama, catatan=None):
    if catatan:
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        y = (bb.y0 - 0.15) / fig.get_figheight()
        fig.text(0.01, y, catatan, fontsize=8, color="#666666", ha="left", va="top")
    fig.savefig(os.path.join(OUT, nama), bbox_inches="tight")
    print(f"   [grafik tersimpan] grafik/{nama}")


def garis(judul):
    print("\n" + "=" * 70)
    print(judul)
    print("=" * 70)


def kali_matriks(A, B):
    """Perkalian matriks biasa (A: a x b, B: b x c) dengan Python murni."""
    Bt = list(zip(*B))
    return [[sum(map(mul, baris, kolom)) for kolom in Bt] for baris in A]


def median(daftar):
    s = sorted(daftar)
    t = len(s) // 2
    return s[t] if len(s) % 2 else (s[t - 1] + s[t]) / 2


# ------------------------------------------------------------------
# Algoritma
# ------------------------------------------------------------------
def matrix_chain_order(p, catat=False):
    """Pemrograman dinamis bottom-up. Indeks 1..n seperti di buku/jurnal."""
    n = len(p) - 1
    m = [[0] * (n + 1) for _ in range(n + 1)]
    s = [[0] * (n + 1) for _ in range(n + 1)]
    langkah = []
    for L in range(2, n + 1):                     # panjang rantai
        for i in range(1, n - L + 2):
            j = i + L - 1
            m[i][j] = sys.maxsize                 # "tak hingga"
            for k in range(i, j):
                q = m[i][k] + m[k + 1][j] + p[i - 1] * p[k] * p[j]
                if catat:
                    langkah.append((i, j, k, m[i][k], m[k + 1][j], p[i - 1], p[k], p[j], q))
                if q < m[i][j]:
                    m[i][j] = q
                    s[i][j] = k
    return m, s, langkah


def tulis_kurung(s, i, j):
    if i == j:
        return f"A{i}"
    k = s[i][j]
    return "(" + tulis_kurung(s, i, k) + " x " + tulis_kurung(s, k + 1, j) + ")"


def semua_urutan(p, i, j):
    """Semua cara memberi kurung A_i..A_j: list (teks, biaya, pohon)."""
    if i == j:
        return [(f"A{i}", 0, i)]
    hasil = []
    for k in range(i, j):
        for tk, bk, pk in semua_urutan(p, i, k):
            for tn, bn, pn in semua_urutan(p, k + 1, j):
                hasil.append((f"({tk} x {tn})", bk + bn + p[i - 1] * p[k] * p[j], (pk, pn)))
    return hasil


def kalikan_pohon(pohon, mats, hitung):
    """Kalikan matriks sesuai pohon kurung sambil menghitung perkalian skalar."""
    if isinstance(pohon, int):
        return mats[pohon - 1]
    A = kalikan_pohon(pohon[0], mats, hitung)
    B = kalikan_pohon(pohon[1], mats, hitung)
    hitung[0] += len(A) * len(A[0]) * len(B[0])
    return kali_matriks(A, B)


def catalan(n):
    c = 1
    for i in range(n):
        c = c * 2 * (2 * i + 1) // (i + 2)
    return c


def biaya_ekstrem(p):
    """Biaya minimum dan maksimum (DP)."""
    n = len(p) - 1

    @lru_cache(maxsize=None)
    def f(i, j):
        if i == j:
            return 0, 0
        lo, hi = None, None
        for k in range(i, j):
            a, b = f(i, k), f(k + 1, j)
            c = p[i - 1] * p[k] * p[j]
            lo = a[0] + b[0] + c if lo is None else min(lo, a[0] + b[0] + c)
            hi = a[1] + b[1] + c if hi is None else max(hi, a[1] + b[1] + c)
        return lo, hi
    return f(1, n)


def biaya_kiri_ke_kanan(p):
    total, baris = 0, p[0]
    for k in range(1, len(p) - 1):
        total += baris * p[k] * p[k + 1]
    return total


# ------------------------------------------------------------------
# BAGIAN A
# ------------------------------------------------------------------
def bagian_a():
    garis("BAGIAN A - CONTOH JURNAL p = [10, 30, 5, 60, 20] (cocokkan dengan perhitungan_manual.md)")
    p = P_JURNAL
    n = len(p) - 1
    for i in range(1, n + 1):
        print(f"   A{i}: {p[i-1]} x {p[i]}")
    m, s, langkah = matrix_chain_order(p, catat=True)
    print("\nLangkah pemrograman dinamis:")
    akhir = None
    for (i, j, k, mik, mkj, a, b, c, q) in langkah:
        if (i, j) != akhir:
            print(f"   m[{i},{j}]:")
            akhir = (i, j)
        print(f"      k = {k}: m[{i},{k}] + m[{k+1},{j}] + p{i-1} x p{k} x p{j} = {mik} + {mkj} + "
              f"{a} x {b} x {c} = {q}")
    print("\nTabel m (biaya minimum):")
    for i in range(1, n + 1):
        print("   " + " ".join(f"{m[i][j]:7d}" if j >= i else "      -" for j in range(1, n + 1)))
    print("Tabel s (posisi pemisah k):")
    for i in range(1, n + 1):
        print("   " + " ".join(f"{s[i][j]:3d}" if j > i else "  -" for j in range(1, n + 1)))
    optimal = tulis_kurung(s, 1, n)
    print(f"\nBiaya minimum m[1,{n}] = {m[1][n]}, urutan optimal = {optimal}")

    print("\nCek brute force: semua urutan kurung (bilangan Catalan C3 = 5):")
    semua = semua_urutan(p, 1, n)
    rng = random.Random(0)
    mats = [[[rng.randint(-3, 3) for _ in range(p[i + 1])] for _ in range(p[i])] for i in range(n)]
    acuan = None
    for teks, biaya, pohon in semua:
        hitung = [0]
        H = kalikan_pohon(pohon, mats, hitung)
        acuan = H if acuan is None else acuan
        sama = H == acuan
        print(f"   {teks:32s} biaya rumus = {biaya:6d} | dihitung saat mengalikan = {hitung[0]:6d} | "
              f"hasil sama = {sama}")
    return m, s, semua


# ------------------------------------------------------------------
# BAGIAN B
# ------------------------------------------------------------------
def gambar_pohon(ax, s, p, i, j, x, y, lebar, dy=1.0):
    if i == j:
        ax.text(x, y, f"A{i}\n{p[i-1]}×{p[i]}", ha="center", va="center", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.35", fc="#e8f1fc", ec=WARNA[0]))
        return
    k = s[i][j]
    biaya = p[i - 1] * p[k] * p[j]
    ax.text(x, y, f"×\n{p[i-1]}×{p[j]}\n+{biaya}", ha="center", va="center", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.35", fc="#fff1e8", ec=WARNA[1]))
    for (a, b, xx) in [(i, k, x - lebar), (k + 1, j, x + lebar)]:
        ax.plot([x, xx], [y - 0.22, y - dy + 0.22], color="#999999", lw=1)
        gambar_pohon(ax, s, p, a, b, xx, y - dy, lebar / 2, dy)


def bagian_b(m, s, semua):
    garis("BAGIAN B - STUDI KASUS: URUTAN KURUNG & WAKTU KOMPUTASI")
    p = P_JURNAL
    n = len(p) - 1

    # ---- waktu nyata pada matriks besar (ukuran disesuaikan untuk Python murni) ----
    p_besar = [10, 500, 10, 500, 10]
    rng = random.Random(1)
    mats = [[[rng.gauss(0, 1) for _ in range(p_besar[i + 1])] for _ in range(p_besar[i])] for i in range(4)]
    urutan_besar = semua_urutan(p_besar, 1, 4)
    waktu = []
    for teks, biaya, pohon in urutan_besar:
        terbaik = 1e9
        for _ in range(3):
            t0 = time.perf_counter()
            kalikan_pohon(pohon, mats, [0])
            terbaik = min(terbaik, time.perf_counter() - t0)
        waktu.append(terbaik * 1000)
        print(f"   p = {p_besar}: {teks:32s} biaya {biaya:>12,d}  waktu {terbaik*1000:8.2f} ms")

    # ---- rantai acak: berapa penghematan DP ----
    rng = random.Random(2)
    n_list = list(range(3, 13))
    rasio_kiri, rasio_terburuk = [], []
    for nn in n_list:
        rk, rt = [], []
        for _ in range(200):
            pp = [rng.randint(5, 100) for _ in range(nn + 1)]
            lo, hi = biaya_ekstrem(tuple(pp))
            rk.append(biaya_kiri_ke_kanan(pp) / lo)
            rt.append(hi / lo)
        rasio_kiri.append(median(rk))
        rasio_terburuk.append(median(rt))
        print(f"   n = {nn:2d}: median (kiri-ke-kanan / optimal) = {median(rk):5.2f} x, "
              f"median (terburuk / optimal) = {median(rt):8.1f} x, jumlah urutan = {catalan(nn-1):,d}")

    # ---------------- Grafik 1: tabel DP ----------------
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    nan = float("nan")
    M = [[m[i][j] if j >= i else nan for j in range(1, n + 1)] for i in range(1, n + 1)]
    S = [[s[i][j] if j > i else nan for j in range(1, n + 1)] for i in range(1, n + 1)]
    maks_M = max(v for b in M for v in b if not math.isnan(v))
    ax[0].imshow(M, cmap="Blues", vmin=0, vmax=maks_M * 1.2)
    ax[1].imshow(S, cmap="Blues", vmin=0, vmax=5)
    for a, (T, jd) in enumerate([(M, "Tabel m[i,j] = biaya minimum A_i..A_j"),
                                 (S, "Tabel s[i,j] = posisi pemisah k")]):
        for i in range(n):
            for j in range(n):
                if not math.isnan(T[i][j]):
                    ax[a].text(j, i, f"{int(T[i][j])}", ha="center", va="center", fontsize=11,
                               fontweight="bold" if (i, j) == (0, n - 1) else "normal",
                               color="#191919")
        ax[a].set_xticks(range(n), [f"j={j}" for j in range(1, n + 1)])
        ax[a].set_yticks(range(n), [f"i={i}" for i in range(1, n + 1)])
        ax[a].grid(False)
        ax[a].set_title(jd)
    fig.suptitle(f"Pemrograman dinamis untuk p = {p}: m[1,4] = {m[1][n]}, "
                 f"urutan optimal {tulis_kurung(s, 1, n)}", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    simpan(fig, "mcm_01_tabel_dp.png")
    plt.close(fig)

    # ---------------- Grafik 2: lima urutan ----------------
    fig, ax = plt.subplots(figsize=(10, 4.4))
    teks = [t.replace(" x ", "") for t, _, _ in semua]
    biaya = [b for _, b, _ in semua]
    warna = [WARNA[0] if b == min(biaya) else ABU for b in biaya]
    ax.barh(range(len(biaya)), biaya, color=warna, height=0.6)
    for y, b in enumerate(biaya):
        ax.text(b + 500, y, f"{b:,d}".replace(",", "."), va="center", fontsize=9)
    ax.set_yticks(range(len(biaya)), teks)
    ax.invert_yaxis()
    ax.set_xlabel("jumlah perkalian skalar")
    ax.set_xlim(0, max(biaya) * 1.15)
    ax.set_title("Hasil kali sama, tetapi biaya urutan kurung berbeda sampai 6 kali (biru = optimal)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    simpan(fig, "mcm_02_lima_urutan_kurung.png")
    plt.close(fig)

    # ---------------- Grafik 3: pohon urutan optimal ----------------
    fig, ax = plt.subplots(figsize=(8, 4.4))
    gambar_pohon(ax, s, p, 1, n, 0, 0, 2.0, dy=1.3)
    ax.set_xlim(-3.6, 3.6)
    ax.set_ylim(-2.9, 0.6)
    ax.axis("off")
    ax.set_title(f"Pohon urutan optimal: total = 1500 + 6000 + 1000 = {m[1][n]} perkalian skalar")
    fig.tight_layout()
    simpan(fig, "mcm_03_pohon_urutan_optimal.png")
    plt.close(fig)

    # ---------------- Grafik 4: biaya vs waktu nyata ----------------
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    teks_b = [t.replace(" x ", "") for t, _, _ in urutan_besar]
    biaya_b = [float(b) for _, b, _ in urutan_besar]
    w_opt = min(range(len(biaya_b)), key=biaya_b.__getitem__)
    warna_b = [WARNA[0] if i == w_opt else ABU for i in range(len(biaya_b))]
    ax[0].barh(range(5), [b / 1e6 for b in biaya_b], color=warna_b, height=0.6)
    ax[1].barh(range(5), waktu, color=warna_b, height=0.6)
    for y in range(5):
        ax[0].text(biaya_b[y] / 1e6 + max(biaya_b) / 1e6 * 0.02, y, f"{biaya_b[y]/1e6:.2f} juta",
                   va="center", fontsize=9)
        ax[1].text(waktu[y] + max(waktu) * 0.02, y, f"{waktu[y]:.1f} ms", va="center", fontsize=9)
    for a in ax:
        a.set_yticks(range(5), teks_b)
        a.invert_yaxis()
        a.grid(axis="y", visible=False)
    ax[1].set_yticklabels([])
    ax[0].set_xlabel("perkalian skalar (juta)")
    ax[1].set_xlabel("waktu di komputer ini (ms, Python murni)")
    ax[0].set_xlim(0, max(biaya_b) / 1e6 * 1.25)
    ax[1].set_xlim(0, max(waktu) * 1.25)
    ax[0].set_title(f"p = {p_besar}: biaya teoretis")
    ax[1].set_title("Waktu nyata mengikuti biaya")
    fig.tight_layout()
    simpan(fig, "mcm_04_biaya_vs_waktu_nyata.png",
           "Catatan: matriks berisi bilangan acak; waktu bergantung pada komputer yang menjalankan.")
    plt.close(fig)

    # ---------------- Grafik 5: DP vs brute force & penghematan ----------------
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    nn = list(range(2, 21))
    ax[0].plot(nn, [catalan(k - 1) for k in nn], marker="o", ms=4, color=WARNA[1],
               label="brute force: jumlah urutan = Catalan C(n−1)")
    ax[0].plot(nn, [(k ** 3 - k) / 6 for k in nn], marker="o", ms=4, color=WARNA[0],
               label="DP: ±(n³ − n)/6 langkah")
    ax[0].set_yscale("log")
    ax[0].set_xticks(range(2, 21, 2))
    ax[0].set_xlabel("jumlah matriks n")
    ax[0].set_ylabel("banyak langkah (skala log)")
    ax[0].legend(fontsize=8)
    ax[0].set_title("Brute force meledak eksponensial, DP polinomial")
    ax[1].plot(n_list, rasio_kiri, marker="o", color=WARNA[2], label="kiri-ke-kanan / optimal")
    ax[1].plot(n_list, rasio_terburuk, marker="o", color=WARNA[3], label="urutan terburuk / optimal")
    ax[1].set_yscale("log")
    ax[1].set_yticks([1, 2, 5, 10, 20, 50, 100])
    ax[1].set_yticklabels(["1", "2", "5", "10", "20", "50", "100"])
    ax[1].minorticks_off()
    ax[1].set_xlabel("jumlah matriks n")
    ax[1].set_ylabel("berapa kali lebih mahal (median)")
    ax[1].legend(fontsize=8)
    ax[1].set_title("Rantai acak (ukuran 5–100): DP menghemat banyak")
    fig.tight_layout()
    simpan(fig, "mcm_05_dp_vs_bruteforce.png",
           "Catatan: 200 rantai matriks berukuran acak (data SIMULASI) untuk setiap n.")
    plt.close(fig)

    print("\nKesimpulan: urutan kurung tidak mengubah hasil kali, tetapi mengubah jumlah perkalian")
    print("skalar dan waktu komputasi. Pemrograman dinamis menemukan urutan termurah dalam O(n^3).")


def main():
    m, s, semua = bagian_a()
    bagian_b(m, s, semua)


if __name__ == "__main__":
    main()
    if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template"):
        plt.show()
