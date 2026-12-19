# -*- coding: utf-8 -*-
"""
=====================================================================
 UAS MATEMATIKA INFORMATIKA II
 21. STRASSEN  (perkalian matriks dengan 7 perkalian, bukan 8)
---------------------------------------------------------------------
 Jurnal : Fawzi, A., Balog, M., Huang, A., Hubert, T., Romera-Paredes, B.,
          Barekatain, M., ... & Kohli, P. (2022). Discovering faster matrix
          multiplication algorithms with reinforcement learning. Nature, 610,
          47-53.
 DOI    : https://doi.org/10.1038/s41586-022-05172-4
 Versi terbuka (PMC): https://pmc.ncbi.nlm.nih.gov/articles/PMC9534758/
---------------------------------------------------------------------
 Rumus Strassen (blok 2x2):
   M1 = (A11 + A22)(B11 + B22)      C11 = M1 + M4 - M5 + M7
   M2 = (A21 + A22) B11             C12 = M3 + M5
   M3 = A11 (B12 - B22)             C21 = M2 + M4
   M4 = A22 (B21 - B11)             C22 = M1 - M2 + M3 + M6
   M5 = (A11 + A12) B22
   M6 = (A21 - A11)(B11 + B12)
   M7 = (A12 - A22)(B21 + B22)
   Rekursif: T(n) = 7 T(n/2) + O(n^2) -> O(n^log2(7)) = O(n^2.807)
   Perkalian biasa: 8 perkalian blok -> O(n^3)
 Jurnal (AlphaTensor) memandang algoritma perkalian matriks sebagai dekomposisi
 tensor: Strassen = dekomposisi rank 7 dari tensor perkalian 2x2.
---------------------------------------------------------------------
 BAGIAN A - contoh 2x2 (angka SAMA dengan perhitungan_manual.md)
 BAGIAN B - jumlah perkalian, tensor, waktu rekursif + grafik
 Cara menjalankan : python main.py      (butuh matplotlib saja, TANPA numpy)
=====================================================================
"""
import math
import os
import random
import sys
import time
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
A_MANUAL = [[1, 3], [7, 5]]
B_MANUAL = [[6, 8], [4, 2]]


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


# ------------------------------------------------------------------
# Operasi matriks dasar (Python murni, matriks = list baris)
# ------------------------------------------------------------------
def tambah(A, B):
    return [[a + b for a, b in zip(ra, rb)] for ra, rb in zip(A, B)]


def kurang(A, B):
    return [[a - b for a, b in zip(ra, rb)] for ra, rb in zip(A, B)]


def kali_biasa(A, B):
    """Perkalian matriks cara biasa: C_ij = SUM_k A_ik B_kj."""
    Bt = list(zip(*B))
    return [[sum(map(mul, baris, kolom)) for kolom in Bt] for baris in A]


def pecah(A):
    """Bagi matriks n x n menjadi 4 blok (n/2 x n/2): A11, A12, A21, A22."""
    h = len(A) // 2
    return ([b[:h] for b in A[:h]], [b[h:] for b in A[:h]],
            [b[:h] for b in A[h:]], [b[h:] for b in A[h:]])


def gabung(C11, C12, C21, C22):
    return [a + b for a, b in zip(C11, C12)] + [a + b for a, b in zip(C21, C22)]


def acak(rng, n):
    return [[rng.gauss(0, 1) for _ in range(n)] for _ in range(n)]


def strassen_2x2(A, B):
    a11, a12, a21, a22 = A[0][0], A[0][1], A[1][0], A[1][1]
    b11, b12, b21, b22 = B[0][0], B[0][1], B[1][0], B[1][1]
    M = [(a11 + a22) * (b11 + b22), (a21 + a22) * b11, a11 * (b12 - b22), a22 * (b21 - b11),
         (a11 + a12) * b22, (a21 - a11) * (b11 + b12), (a12 - a22) * (b21 + b22)]
    C = [[M[0] + M[3] - M[4] + M[6], M[2] + M[4]],
         [M[1] + M[3], M[0] - M[1] + M[2] + M[5]]]
    return M, C


def strassen(A, B, batas=64):
    """Strassen rekursif (n pangkat 2); di bawah 'batas' pakai perkalian biasa."""
    n = len(A)
    if n <= batas:
        return kali_biasa(A, B)
    A11, A12, A21, A22 = pecah(A)
    B11, B12, B21, B22 = pecah(B)
    M1 = strassen(tambah(A11, A22), tambah(B11, B22), batas)
    M2 = strassen(tambah(A21, A22), B11, batas)
    M3 = strassen(A11, kurang(B12, B22), batas)
    M4 = strassen(A22, kurang(B21, B11), batas)
    M5 = strassen(tambah(A11, A12), B22, batas)
    M6 = strassen(kurang(A21, A11), tambah(B11, B12), batas)
    M7 = strassen(kurang(A12, A22), tambah(B21, B22), batas)
    C11 = tambah(kurang(tambah(M1, M4), M5), M7)
    C12 = tambah(M3, M5)
    C21 = tambah(M2, M4)
    C22 = tambah(tambah(kurang(M1, M2), M3), M6)
    return gabung(C11, C12, C21, C22)


def blok_biasa(A, B, batas=64):
    """Perkalian blok rekursif biasa: 8 perkalian blok (pembanding yang adil)."""
    n = len(A)
    if n <= batas:
        return kali_biasa(A, B)
    A11, A12, A21, A22 = pecah(A)
    B11, B12, B21, B22 = pecah(B)
    C11 = tambah(blok_biasa(A11, B11, batas), blok_biasa(A12, B21, batas))
    C12 = tambah(blok_biasa(A11, B12, batas), blok_biasa(A12, B22, batas))
    C21 = tambah(blok_biasa(A21, B11, batas), blok_biasa(A22, B21, batas))
    C22 = tambah(blok_biasa(A21, B12, batas), blok_biasa(A22, B22, batas))
    return gabung(C11, C12, C21, C22)


def jumlah_kali(n, batas):
    """Banyak perkalian skalar: Strassen rekursif sampai ukuran <= batas, lalu n^3."""
    if n <= batas:
        return n ** 3
    return 7 * jumlah_kali(n // 2, batas)


# Faktor dekomposisi tensor Strassen: vektor u (dari A), v (dari B), w (ke C), urutan (11, 12, 21, 22)
# (disimpan 4 baris x 7 kolom: kolom r = faktor untuk M_r)
def _transpos(daftar):
    return [list(k) for k in zip(*daftar)]


U = _transpos([[1, 0, 0, 1], [0, 0, 1, 1], [1, 0, 0, 0], [0, 0, 0, 1], [1, 1, 0, 0], [-1, 0, 1, 0], [0, 1, 0, -1]])
V = _transpos([[1, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, -1], [-1, 0, 1, 0], [0, 0, 0, 1], [1, 1, 0, 0], [0, 0, 1, 1]])
W = _transpos([[1, 0, 0, 1], [0, 0, 1, -1], [0, 1, 0, 1], [1, 0, 1, 0], [-1, 1, 0, 0], [0, 0, 0, 1], [1, 0, 0, 0]])


def tensor_perkalian_2x2():
    """T[a][b][c] = 1 jika A_a x B_b ikut menyusun C_c (indeks 0..3 = 11, 12, 21, 22)."""
    T = [[[0] * 4 for _ in range(4)] for _ in range(4)]
    for i in range(2):
        for j in range(2):
            for k in range(2):
                T[2 * i + k][2 * k + j][2 * i + j] = 1
    return T


def rekonstruksi_tensor(U, V, W):
    """SUM_r u_r (x) v_r (x) w_r  ->  tensor 4x4x4."""
    R = len(U[0])
    return [[[sum(U[a][r] * V[b][r] * W[c][r] for r in range(R)) for c in range(4)] for b in range(4)]
            for a in range(4)]


# ------------------------------------------------------------------
# BAGIAN A
# ------------------------------------------------------------------
def bagian_a():
    garis("BAGIAN A - STRASSEN 2x2 (cocokkan dengan perhitungan_manual.md)")
    A, B = A_MANUAL, B_MANUAL
    print(f"A = {A},  B = {B}")
    M, C = strassen_2x2(A, B)
    rinci = ["(1 + 5)(6 + 2) = 6 x 8", "(7 + 5) x 6 = 12 x 6", "1 x (8 - 2) = 1 x 6", "5 x (4 - 6) = 5 x (-2)",
             "(1 + 3) x 2 = 4 x 2", "(7 - 1)(6 + 8) = 6 x 14", "(3 - 5)(4 + 2) = (-2) x 6"]
    for i, (m, r) in enumerate(zip(M, rinci), 1):
        print(f"   M{i} = {r} = {m}")
    print(f"   C11 = M1 + M4 - M5 + M7 = {M[0]} + ({M[3]}) - {M[4]} + ({M[6]}) = {C[0][0]}")
    print(f"   C12 = M3 + M5 = {M[2]} + {M[4]} = {C[0][1]}")
    print(f"   C21 = M2 + M4 = {M[1]} + ({M[3]}) = {C[1][0]}")
    print(f"   C22 = M1 - M2 + M3 + M6 = {M[0]} - {M[1]} + {M[2]} + {M[5]} = {C[1][1]}")
    D = kali_biasa(A, B)
    print(f"   Cek cara biasa (8 perkalian): {D} -> sama: {C == D}")
    print("   Banyak perkalian: Strassen 7, cara biasa 8 (penjumlahan/pengurangan: Strassen 18, biasa 4)")
    return M, C


# ------------------------------------------------------------------
# BAGIAN B
# ------------------------------------------------------------------
def bagian_b(M_manual, C_manual):
    garis("BAGIAN B - STUDI KASUS: MENGAPA 7 PERKALIAN PENTING (+ PANDANGAN TENSOR JURNAL)")
    T = tensor_perkalian_2x2()
    rekon = rekonstruksi_tensor(U, V, W)
    jumlah_satu = sum(v for bidang in T for baris in bidang for v in baris)
    print(f"Tensor perkalian 2x2: ukuran (4, 4, 4), berisi {jumlah_satu} angka 1 (= 8 perkalian cara biasa)")
    print(f"Dekomposisi Strassen rank 7: jumlah u_r x v_r x w_r (r = 1..7) sama dengan tensor: "
          f"{rekon == T}")

    rng = random.Random(21)
    for n in (64, 256):
        A = acak(rng, n)
        B = acak(rng, n)
        S, Bi = strassen(A, B, 8), kali_biasa(A, B)
        err = max(abs(s - b) for rs, rb in zip(S, Bi) for s, b in zip(rs, rb))
        print(f"   n = {n}: selisih maksimum Strassen vs perkalian biasa = {err:.2e} (galat pembulatan)")

    ns = [2 ** k for k in range(1, 13)]
    biasa = [n ** 3 for n in ns]
    stras = [jumlah_kali(n, 1) for n in ns]
    hibrid = [jumlah_kali(n, 64) for n in ns]
    for n, b, s in zip(ns, biasa, stras):
        if n in (2, 4, 64, 1024, 4096):
            print(f"   n = {n:5d}: biasa {b:>15,d} | Strassen penuh {s:>15,d} | hemat {(1 - s / b) * 100:5.1f}%")

    waktu = []
    ukuran = [64, 128, 256]                 # ukuran disesuaikan agar Python murni tetap cepat
    for n in ukuran:
        A = acak(rng, n)
        B = acak(rng, n)
        t = []
        for f in (blok_biasa, strassen):
            terbaik = 1e9
            for _ in range(3):
                t0 = time.perf_counter()
                f(A, B, 32)
                terbaik = min(terbaik, time.perf_counter() - t0)
            t.append(terbaik)
        waktu.append(t)
        print(f"   waktu n = {n:4d} (batas rekursi 32): blok biasa {t[0]*1000:8.1f} ms | Strassen {t[1]*1000:8.1f} ms "
              f"| rasio {t[1]/t[0]:.2f}")

    # ---------------- Grafik 1: contoh manual ----------------
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.8), gridspec_kw={"width_ratios": [1.6, 0.8, 0.8, 0.8]})
    warna_m = [WARNA[0] if m >= 0 else WARNA[1] for m in M_manual]
    ax[0].bar([f"M{i}" for i in range(1, 8)], M_manual, color=warna_m, width=0.6)
    for i, m in enumerate(M_manual):
        ax[0].text(i, m + (3 if m >= 0 else -8), str(m), ha="center", fontsize=9)
    ax[0].axhline(0, color="#666666", lw=0.8)
    ax[0].set_title("7 perkalian Strassen M1–M7")
    ax[0].grid(axis="x", visible=False)
    for a, (Mx, jd) in enumerate([(A_MANUAL, "A"), (B_MANUAL, "B"), (C_manual, "C = A·B")], 1):
        ax[a].imshow(Mx, cmap="Blues", vmin=0, vmax=max(80, max(max(b) for b in Mx)))
        for i in range(2):
            for j in range(2):
                ax[a].text(j, i, str(int(Mx[i][j])), ha="center", va="center", fontsize=13, fontweight="bold",
                           color="white" if Mx[i][j] > 45 else "#191919")
        ax[a].set_xticks([])
        ax[a].set_yticks([])
        ax[a].grid(False)
        ax[a].set_title(jd)
    fig.tight_layout()
    simpan(fig, "str_01_contoh_manual.png")
    plt.close(fig)

    # ---------------- Grafik 2: jumlah perkalian ----------------
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    ax[0].plot(ns, biasa, marker="o", ms=4, color=ABU, label="biasa: n³")
    ax[0].plot(ns, stras, marker="o", ms=4, color=WARNA[0], label="Strassen penuh: 7^log₂n = n^2,807")
    ax[0].plot(ns, hibrid, marker="o", ms=4, color=WARNA[2], ls="--", label="hibrida (Strassen sampai 64, lalu biasa)")
    ax[0].set_xscale("log", base=2)
    ax[0].set_yscale("log")
    ax[0].set_xlabel("ukuran matriks n")
    ax[0].set_ylabel("banyak perkalian skalar (log)")
    ax[0].legend(fontsize=8)
    ax[0].set_title("Selisihnya melebar saat n membesar")
    ax[1].plot(ns, [s / b * 100 for s, b in zip(stras, biasa)], marker="o", color=WARNA[0], label="Strassen penuh")
    ax[1].plot(ns, [s / b * 100 for s, b in zip(hibrid, biasa)], marker="o", color=WARNA[2], ls="--",
               label="hibrida batas 64")
    ax[1].set_xscale("log", base=2)
    ax[1].set_xlabel("ukuran matriks n")
    ax[1].set_ylabel("perkalian Strassen / biasa (%)")
    ax[1].set_ylim(0, 105)
    ax[1].legend(fontsize=8)
    ax[1].set_title("Setiap level rekursi menghemat 1/8 = 12,5%")
    fig.tight_layout()
    simpan(fig, "str_02_jumlah_perkalian.png")
    plt.close(fig)

    # ---------------- Grafik 3: faktor tensor ----------------
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.8), gridspec_kw={"width_ratios": [1.3, 1, 1, 1]})
    T2 = [[T[a][b][c] for b in range(4) for c in range(4)] for a in range(4)]    # 4 x 16
    ax[0].imshow(T2, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax[0].set_yticks(range(4), ["A11", "A12", "A21", "A22"])
    ax[0].set_xticks(range(0, 16, 4), ["B11", "B12", "B21", "B22"])
    ax[0].set_xlabel("blok B (tiap blok = 4 kolom C11..C22)", fontsize=8)
    ax[0].set_title("Tensor perkalian 2×2 (8 angka 1)")
    ax[0].grid(False)
    for a, (F, jd) in enumerate([(U, "U (dari A)"), (V, "V (dari B)"), (W, "W (ke C)")], 1):
        ax[a].imshow(F, cmap="RdBu", vmin=-1.6, vmax=1.6)
        for i in range(4):
            for j in range(7):
                if F[i][j] != 0:
                    ax[a].text(j, i, f"{F[i][j]:+d}", ha="center", va="center", fontsize=8,
                               color="#191919")
        ax[a].set_xticks(range(7), [f"M{j+1}" for j in range(7)], fontsize=8)
        ax[a].set_yticks(range(4), ["11", "12", "21", "22"], fontsize=8)
        ax[a].grid(False)
        ax[a].set_title(jd)
    fig.suptitle("Strassen = dekomposisi tensor rank 7: T = Σ uᵣ ⊗ vᵣ ⊗ wᵣ (AlphaTensor mencari dekomposisi seperti ini)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    simpan(fig, "str_03_dekomposisi_tensor.png")
    plt.close(fig)

    # ---------------- Grafik 4: waktu ----------------
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    x = list(range(len(ukuran)))
    ax[0].bar([v - 0.2 for v in x], [w[0] * 1000 for w in waktu], width=0.38, color=ABU,
              label="blok biasa (8 perkalian blok)")
    ax[0].bar([v + 0.2 for v in x], [w[1] * 1000 for w in waktu], width=0.38, color=WARNA[0],
              label="Strassen (7 perkalian blok)")
    ax[0].set_yscale("log")
    ax[0].set_xticks(x, [str(n) for n in ukuran])
    ax[0].set_xlabel("ukuran matriks n (batas rekursi 32)")
    ax[0].set_ylabel("waktu (ms, log)")
    ax[0].legend(fontsize=8)
    ax[0].set_title("Waktu nyata di komputer ini")
    ax[0].grid(axis="x", visible=False)
    ax[1].plot(ukuran, [w[1] / w[0] for w in waktu], marker="o", color=WARNA[0], label="waktu Strassen / blok biasa")
    level = [math.log2(n / 32) for n in ukuran]
    ax[1].plot(ukuran, [(7 / 8) ** l for l in level], marker="o", ls="--", color=WARNA[1],
               label="teori, hanya menghitung perkalian: (7/8)^level")
    ax[1].axhline(1, color="#666666", lw=0.8)
    ax[1].set_xscale("log", base=2)
    ax[1].set_xticks(ukuran, [str(n) for n in ukuran])
    ax[1].minorticks_off()
    ax[1].set_xlabel("ukuran matriks n")
    ax[1].set_ylabel("rasio waktu")
    ax[1].legend(fontsize=8)
    ax[1].set_title("Rasio waktu turun saat n membesar\n(penjumlahan ekstra membuat Strassen baru unggul di n besar)")
    fig.tight_layout()
    simpan(fig, "str_04_waktu_rekursif.png",
           "Catatan: matriks acak; waktu bergantung komputer. Kedua cara memakai perkalian biasa (Python murni) "
           "untuk blok kecil (≤ 32).")
    plt.close(fig)

    # ---------------- Grafik 5: hasil jurnal ----------------
    fig, ax = plt.subplots(figsize=(9, 4))
    lbl = ["cara biasa\n4×4×4 = 64", "Strassen 2 level\n7 × 7 = 49", "AlphaTensor\n(aritmetika mod 2)"]
    val = [64, 49, 47]
    ax.bar(range(3), val, color=[ABU, WARNA[0], WARNA[2]], width=0.55)
    for i, v in enumerate(val):
        ax.text(i, v + 1, str(v), ha="center", fontsize=11, fontweight="bold")
    ax.set_xticks(range(3), lbl)
    ax.set_ylabel("perkalian skalar untuk matriks 4×4")
    ax.set_ylim(0, 75)
    ax.set_title("Jurnal: AI menemukan algoritma 4×4 dengan 47 perkalian (lebih baik dari Strassen 49)")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    simpan(fig, "str_05_hasil_alphatensor.png", "Sumber angka 47: Fawzi dkk. (2022), Nature 610:47-53.")
    plt.close(fig)

    print("\nKesimpulan: Strassen mengganti 8 perkalian blok dengan 7, sehingga kompleksitas turun dari")
    print("O(n^3) ke O(n^2.807). Jurnal memakai pandangan dekomposisi tensor untuk mencari algoritma serupa")
    print("yang lebih hemat lagi (misalnya 47 perkalian untuk matriks 4x4 dalam aritmetika modulo 2).")


def main():
    M, C = bagian_a()
    bagian_b(M, C)


if __name__ == "__main__":
    main()
    if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template"):
        plt.show()
