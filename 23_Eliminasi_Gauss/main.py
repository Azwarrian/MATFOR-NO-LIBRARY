# -*- coding: utf-8 -*-
"""
=====================================================================
 UAS MATEMATIKA INFORMATIKA II
 23. ELIMINASI GAUSS  (dengan substitusi balik)
---------------------------------------------------------------------
 Jurnal : Yusuf, M., Yudistira, A. D., Lukito, S., Rifai, A., & Pangestu, R.
          (2024). Pengembangan Aplikasi untuk Solusi Persamaan Linear
          Menggunakan Metode Eliminasi Gauss dengan Substitusi Terbalik.
          Jurnal Ilmiah FIFO, 16(1), 11-24.
 Link   : https://publikasi.mercubuana.ac.id/index.php/fifo/article/view/26043
 DOI    : https://doi.org/10.22441/fifo.2024.v16i1.002
---------------------------------------------------------------------
 Langkah:
   1. Tulis matriks diperbesar [A | b]
   2. Eliminasi maju: untuk kolom k, baris i > k:
        m_ik = a_ik / a_kk,   R_i <- R_i - m_ik x R_k     -> matriks segitiga atas
      (pivoting parsial: tukar baris agar |a_kk| terbesar -> lebih stabil)
   3. Substitusi balik:
        x_n = b_n / a_nn,   x_i = (b_i - SUM_{j>i} a_ij x_j) / a_ii
   Banyak operasi ~ (2/3) n^3  -> O(n^3)
---------------------------------------------------------------------
 BAGIAN A - sistem 3 persamaan (angka SAMA dengan perhitungan_manual.md)
 BAGIAN B - geometri, pivoting, kompleksitas, aplikasi interpolasi + grafik
 Cara menjalankan : python main.py      (butuh matplotlib saja, TANPA numpy)
=====================================================================
"""
import os
import sys
import time
import random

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
A_MANUAL = [[2.0, 1.0, 3.0], [1.0, 2.0, 1.0], [3.0, 1.0, 2.0]]
B_MANUAL = [19.0, 12.0, 17.0]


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
# Fungsi bantu (pengganti numpy, Python murni)
# ------------------------------------------------------------------
def format_larik(v):
    """Tulis vektor seperti [19. 12. 17.] (digit seperlunya, titik desimal sejajar)."""
    teks = []
    for x in v:
        s = repr(float(x))
        if "e" in s or len(s.split(".")[1]) > 8:
            s = f"{x:.8f}".rstrip("0")
        if s.endswith(".0"):
            s = s[:-1]
        teks.append(s.split("."))
    kiri = max(len(a) for a, _ in teks)
    kanan = max(len(b) for _, b in teks)
    return "[" + " ".join(a.rjust(kiri) + "." + b.ljust(kanan) for a, b in teks) + "]"


def kali_matriks_vektor(A, x):
    return [sum(a * b for a, b in zip(baris, x)) for baris in A]


def det_kofaktor_3x3(A):
    """Determinan 3x3 dengan ekspansi kofaktor baris pertama (pembanding)."""
    (a, b, c), (d, e, f), (g, h, i) = A
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def linspace(a, b, n):
    h = (b - a) / (n - 1)
    return [a + i * h for i in range(n - 1)] + [float(b)]


def polyval(koef, x):
    """Nilai polinomial SUM koef[j] x^j dengan skema Horner."""
    hasil = 0.0
    for c in reversed(koef):
        hasil = hasil * x + c
    return hasil


def gauss(A, b, pivot=True, catat=False):
    """Eliminasi Gauss + substitusi balik. Mengembalikan x, tahapan matriks, jumlah operasi."""
    M = [list(map(float, A[i])) + [float(b[i])] for i in range(len(A))]
    n = len(M)
    simpan_tahap = n <= 10                       # tahapan hanya disimpan untuk sistem kecil (ditampilkan)
    tahap = [[baris[:] for baris in M]] if simpan_tahap else []
    ops = 0
    for k in range(n - 1):
        if pivot:
            p = max(range(k, n), key=lambda r: abs(M[r][k]))
            if p != k:
                M[k], M[p] = M[p], M[k]
                if catat:
                    print(f"   tukar baris {k+1} dan {p+1} (pivot terbesar)")
        for i in range(k + 1, n):
            m = M[i][k] / M[k][k]
            lama = M[i][:] if catat else None
            M[i] = M[i][:k] + [a - m * c for a, c in zip(M[i][k:], M[k][k:])]
            ops += 1 + 2 * (n + 1 - k)
            if catat:
                print(f"   R{i+1} <- R{i+1} - ({m:.6f}) x R{k+1}: "
                      f"[{', '.join(f'{v:.6f}' for v in lama)}] -> [{', '.join(f'{v:.6f}' for v in M[i])}]")
        if simpan_tahap:
            tahap.append([baris[:] for baris in M])
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = M[i][n] - sum(M[i][j] * x[j] for j in range(i + 1, n))
        x[i] = s / M[i][i]
        ops += 2 * (n - i - 1) + 2
    return x, tahap, ops


def gauss_jordan(A, b):
    """Pembanding: eliminasi Gauss-Jordan (nol di atas DAN di bawah diagonal), tanpa substitusi balik."""
    M = [list(map(float, A[i])) + [float(b[i])] for i in range(len(A))]
    n = len(M)
    for k in range(n):
        p = max(range(k, n), key=lambda r: abs(M[r][k]))
        M[k], M[p] = M[p], M[k]
        piv = M[k][k]
        M[k] = [v / piv for v in M[k]]
        for i in range(n):
            if i != k:
                m = M[i][k]
                M[i] = [a - m * c for a, c in zip(M[i], M[k])]
    return [M[i][n] for i in range(n)]


# ------------------------------------------------------------------
# BAGIAN A
# ------------------------------------------------------------------
def bagian_a():
    garis("BAGIAN A - SISTEM 3 PERSAMAAN (cocokkan dengan perhitungan_manual.md)")
    print("   2x +  y + 3z = 19")
    print("    x + 2y +  z = 12")
    print("   3x +  y + 2z = 17")
    print("Eliminasi maju (tanpa tukar baris, seperti hitungan manual):")
    x, tahap, ops = gauss(A_MANUAL, B_MANUAL, pivot=False, catat=True)
    U = tahap[-1]
    print("Matriks segitiga atas [U | c]:")
    for baris in U:
        print("   " + "  ".join(f"{v:10.6f}" for v in baris))
    print("Substitusi balik:")
    z = U[2][3] / U[2][2]
    print(f"   z = {U[2][3]:.6f} / {U[2][2]:.6f} = {z:.6f}")
    y = (U[1][3] - U[1][2] * z) / U[1][1]
    print(f"   y = ({U[1][3]:.6f} - ({U[1][2]:.6f}) x {z:.6f}) / {U[1][1]:.6f} = {y:.6f}")
    xx = (U[0][3] - U[0][1] * y - U[0][2] * z) / U[0][0]
    print(f"   x = ({U[0][3]:.6f} - {U[0][1]:.6f} x {y:.6f} - {U[0][2]:.6f} x {z:.6f}) / {U[0][0]:.6f} = {xx:.6f}")
    print(f"Solusi: x = {x[0]:.4f}, y = {x[1]:.4f}, z = {x[2]:.4f}")
    print(f"Cek A x solusi = {format_larik(kali_matriks_vektor(A_MANUAL, x))} (= b = {format_larik(B_MANUAL)})")
    print(f"Determinan = hasil kali diagonal U = {U[0][0]:.4f} x {U[1][1]:.4f} x {U[2][2]:.6f} = "
          f"{U[0][0]*U[1][1]*U[2][2]:.4f} (cek ekspansi kofaktor: {det_kofaktor_3x3(A_MANUAL):.4f})")
    xp, _, _ = gauss(A_MANUAL, B_MANUAL, pivot=True)
    print(f"Dengan pivoting parsial hasilnya sama: {format_larik([round(v, 6) for v in xp])}")
    return x, tahap


# ------------------------------------------------------------------
# BAGIAN B
# ------------------------------------------------------------------
def bagian_b(x_manual, tahap):
    garis("BAGIAN B - STUDI KASUS: APLIKASI PENYELESAIAN SISTEM PERSAMAAN LINEAR")
    # 1. pivoting
    eps_list = [10.0 ** v for v in linspace(-2, -18, 33)]
    err_tanpa, err_pivot = [], []
    for e in eps_list:
        A = [[e, 1.0], [1.0, 1.0]]
        b = [1.0 + e, 2.0]                           # solusi eksak x = 1, y = 1
        x1, _, _ = gauss(A, b, pivot=False)
        x2, _, _ = gauss(A, b, pivot=True)
        err_tanpa.append(max(abs(v - 1) for v in x1))
        err_pivot.append(max(abs(v - 1) for v in x2))
    for e, a1, a2 in zip(eps_list[::8], err_tanpa[::8], err_pivot[::8]):
        print(f"   pivot kecil e = {e:.0e}: galat tanpa pivoting {a1:.2e} | dengan pivoting {a2:.2e}")

    # 2. kompleksitas
    rng = random.Random(23)
    ukuran = [10, 20, 40, 80, 160, 320]
    hasil_waktu = []
    for n in ukuran:
        A = [[rng.gauss(0, 1) + (n if i == j else 0) for j in range(n)] for i in range(n)]
        b = [rng.gauss(0, 1) for _ in range(n)]
        t0 = time.perf_counter()
        x, _, ops = gauss(A, b, pivot=True)
        t1 = time.perf_counter() - t0
        t0 = time.perf_counter()
        xj = gauss_jordan(A, b)
        t2 = time.perf_counter() - t0
        beda = max(abs(a - c) for a, c in zip(x, xj))
        hasil_waktu.append((n, ops, t1, t2, beda))
        print(f"   n = {n:3d}: operasi {ops:>10,d} (2/3 n^3 = {2*n**3/3:>12,.0f}) | waktu program {t1*1000:8.2f} ms | "
              f"Gauss-Jordan {t2*1000:8.2f} ms | selisih solusi {beda:.1e}")

    # 3. aplikasi: interpolasi polinomial suhu
    jam = [6.0, 9.0, 12.0, 15.0, 18.0]
    suhu = [24.0, 28.5, 32.0, 31.0, 27.0]
    t = [(j - 12.0) / 6.0 for j in jam]                            # skala agar sistem stabil
    V = [[ti ** p for p in range(5)] for ti in t]                  # matriks Vandermonde
    koef, _, _ = gauss(V, suhu, pivot=True)
    print("   Interpolasi suhu (simulasi) jam 6, 9, 12, 15, 18 -> polinomial derajat 4, t = (jam - 12)/6:")
    print("   T(t) = " + " + ".join(f"{c:.4f} t^{i}" for i, c in enumerate(koef)))
    jam_10 = (10.5 - 12) / 6
    print(f"   perkiraan suhu jam 10.30 = {polyval(koef, jam_10):.2f} derajat C")

    # ---------------- Grafik 1: langkah eliminasi ----------------
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.6))
    judul = ["Awal [A | b]", "Setelah eliminasi kolom 1", "Setelah kolom 2 (segitiga atas)"]
    for a, (M, jd) in enumerate(zip(tahap, judul)):
        nol = [[abs(v) <= 1e-8 for v in baris] for baris in M]
        warna = [[0.5 if j == 3 else (0.0 if nol[i][j] else 1.0) for j in range(4)] for i in range(3)]
        ax[a].imshow(warna, cmap="Blues", vmin=-0.2, vmax=1.6)
        for i in range(3):
            for j in range(4):
                v = M[i][j]
                teks = "0" if abs(v) < 1e-12 else (f"{v:.0f}" if abs(v - round(v)) < 1e-9 else f"{v:.4f}")
                ax[a].text(j, i, teks, ha="center", va="center", fontsize=10,
                           color="#191919" if nol[i][j] or j == 3 else "white", fontweight="bold")
        ax[a].axvline(2.5, color="#191919", lw=1.2)
        ax[a].set_xticks(range(4), ["x", "y", "z", "b"])
        ax[a].set_yticks(range(3), ["R1", "R2", "R3"])
        ax[a].grid(False)
        ax[a].set_title(jd, fontsize=10)
    fig.suptitle("Eliminasi maju membuat nol di bawah diagonal, lalu substitusi balik → x = 2, y = 3, z = 4",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    simpan(fig, "gauss_01_langkah_eliminasi.png")
    plt.close(fig)

    # ---------------- Grafik 2: geometri 3 bidang ----------------
    fig = plt.figure(figsize=(8, 6.4))
    ax = fig.add_subplot(111, projection="3d")
    g = linspace(0, 6, 12)
    X = [[gx for gx in g] for _ in g]
    Y = [[gy] * len(g) for gy in g]
    for (a, b_, c), d, w, nm in zip(A_MANUAL, B_MANUAL, [WARNA[0], WARNA[1], WARNA[2]],
                                    ["2x + y + 3z = 19", "x + 2y + z = 12", "3x + y + 2z = 17"]):
        titik = [(xv, yv, (d - a * xv - b_ * yv) / c) for bx, by in zip(X, Y) for xv, yv in zip(bx, by)]
        titik = [t for t in titik if -2 < t[2] < 10]                 # bagian bidang yang ditampilkan
        ax.plot_trisurf([t[0] for t in titik], [t[1] for t in titik], [t[2] for t in titik],
                        color=w, alpha=0.35, linewidth=0)
        ax.plot([], [], color=w, lw=6, alpha=0.6, label=nm)
    ax.scatter([x_manual[0]], [x_manual[1]], [x_manual[2]], color="#191919", s=60, depthshade=False)
    ax.text(x_manual[0] + 0.3, x_manual[1], x_manual[2] + 0.6, "(2, 3, 4)", fontsize=11, fontweight="bold")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.view_init(elev=18, azim=-125)
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("Solusi = titik potong tiga bidang")
    fig.tight_layout()
    simpan(fig, "gauss_02_tiga_bidang.png")
    plt.close(fig)

    # ---------------- Grafik 3: pivoting ----------------
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.plot(eps_list, [max(v, 1e-17) for v in err_tanpa], marker="o", ms=4, color=WARNA[1], label="tanpa pivoting")
    ax.plot(eps_list, [max(v, 1e-17) for v in err_pivot], marker="o", ms=4, color=WARNA[0], label="pivoting parsial")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("nilai pivot ε pada sistem [[ε, 1], [1, 1]]·x = [1+ε, 2]  (solusi eksak x = y = 1)")
    ax.set_ylabel("galat solusi (log)")
    ax.legend(fontsize=9)
    ax.set_title("Pivot sangat kecil membuat eliminasi tanpa tukar baris salah total; pivoting mengatasinya")
    fig.tight_layout()
    simpan(fig, "gauss_03_pentingnya_pivoting.png")
    plt.close(fig)

    # ---------------- Grafik 4: kompleksitas ----------------
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    n_arr = [h[0] for h in hasil_waktu]
    ax[0].plot(n_arr, [h[1] for h in hasil_waktu], marker="o", color=WARNA[0], label="operasi dihitung program")
    ax[0].plot(n_arr, [2 * n ** 3 / 3 for n in n_arr], ls="--", color=WARNA[1], label="(2/3) n³")
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xticks(ukuran, [str(n) for n in ukuran])
    ax[0].minorticks_off()
    ax[0].set_xlabel("banyak persamaan n")
    ax[0].set_ylabel("banyak operasi aritmetika")
    ax[0].legend(fontsize=8)
    ax[0].set_title("Eliminasi Gauss = O(n³)")
    ax[1].plot(n_arr, [h[2] * 1000 for h in hasil_waktu], marker="o", color=WARNA[0],
               label="eliminasi Gauss + substitusi balik (program ini)")
    ax[1].plot(n_arr, [h[3] * 1000 for h in hasil_waktu], marker="o", color=ABU,
               label="Gauss-Jordan (pembanding, Python murni)")
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xticks(ukuran, [str(n) for n in ukuran])
    ax[1].minorticks_off()
    ax[1].set_xlabel("banyak persamaan n")
    ax[1].set_ylabel("waktu (ms)")
    ax[1].legend(fontsize=8)
    ax[1].set_title("Waktu nyata (solusi keduanya sama)")
    fig.tight_layout()
    simpan(fig, "gauss_04_kompleksitas.png",
           "Catatan: matriks acak (SIMULASI); waktu bergantung pada komputer yang menjalankan.")
    plt.close(fig)

    # ---------------- Grafik 5: aplikasi interpolasi ----------------
    fig, ax = plt.subplots(figsize=(10, 4.4))
    jj = linspace(6, 18, 200)
    ax.plot(jj, [polyval(koef, (v - 12) / 6) for v in jj], color=WARNA[0], label="polinomial dari eliminasi Gauss")
    ax.scatter(jam, suhu, color=WARNA[1], zorder=4, s=50, label="data pengukuran")
    ax.scatter([10.5], [polyval(koef, jam_10)], color="#191919", zorder=4, s=40)
    ax.annotate(f"jam 10.30 ≈ {polyval(koef, jam_10):.2f} °C", (10.5, polyval(koef, jam_10)),
                xytext=(10, -25), textcoords="offset points", fontsize=9)
    ax.set_xlabel("jam")
    ax.set_ylabel("suhu (°C)")
    ax.legend(fontsize=8, loc="lower center")
    ax.set_title("Aplikasi: 5 titik → sistem 5 persamaan linear → kurva melalui semua titik")
    fig.tight_layout()
    simpan(fig, "gauss_05_aplikasi_interpolasi.png", "Catatan: data suhu adalah data SIMULASI.")
    plt.close(fig)

    print("\nKesimpulan: eliminasi Gauss mengubah sistem persamaan menjadi segitiga atas, lalu substitusi balik")
    print("memberi solusinya secara sistematis; pivoting membuatnya stabil, dan cara ini dapat diotomatiskan.")


def main():
    x, tahap = bagian_a()
    bagian_b(x, tahap)


if __name__ == "__main__":
    main()
    if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template"):
        plt.show()
