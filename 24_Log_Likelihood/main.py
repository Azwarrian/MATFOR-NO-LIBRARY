# -*- coding: utf-8 -*-
"""
=====================================================================
 UAS MATEMATIKA INFORMATIKA II
 24. LOG LIKELIHOOD  (Maximum Likelihood Estimation pada regresi logistik biner)
---------------------------------------------------------------------
 Jurnal : Mukhlis, A., Ulum, D., Arifandi, M. Z., & Ummah, B. I. (2026).
          Faktor-faktor yang Berkaitan dengan Ketepatan Waktu Kehadiran
          Mahasiswa Tadris Matematika: Regresi Logistik Biner. Epsilon: Jurnal
          Matematika Murni dan Terapan, 20(2), 222-240.
 Link   : https://ppjp.ulm.ac.id/journals/index.php/epsilon/article/view/19847
 DOI    : https://doi.org/10.20527/epsilon.v20i2.19847
---------------------------------------------------------------------
 Model   : p_i = P(y_i = 1) = 1 / (1 + e^(-(b0 + b1 x_i1 + ...)))
 Log-likelihood:
     LL(b) = SUM [ y_i ln(p_i) + (1 - y_i) ln(1 - p_i) ]
 MLE = b yang memaksimumkan LL. Dicari dengan Newton-Raphson:
     skor   U = X^T (y - p)
     informasi I = X^T W X,  W = diag(p_i (1 - p_i))
     b_baru = b + I^-1 U
 Uji rasio likelihood (model keseluruhan):
     G = 2 [LL(model) - LL(hanya konstanta)] ~ chi-kuadrat(db = banyak prediktor)
 Odds ratio = e^b,  uji Wald z = b / SE(b),  SE = akar diagonal I^-1
---------------------------------------------------------------------
 BAGIAN A - 6 data, 1 prediktor (angka SAMA dengan perhitungan_manual.md)
 BAGIAN B - 35 mahasiswa, 3 prediktor (data SIMULASI mirip hasil jurnal)
 Cara menjalankan : python main.py      (butuh matplotlib saja, TANPA numpy)
=====================================================================
"""
import os
import sys
import math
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
CATATAN_SIMULASI = ("Catatan: data 35 mahasiswa adalah data SIMULASI yang dibuat mirip hasil jurnal, "
                    "bukan data kuesioner asli.")
X_MANUAL = [0.0, 1.0, 1.0, 2.0, 3.0, 4.0]
Y_MANUAL = [1.0, 1.0, 1.0, 0.0, 1.0, 0.0]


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
# Fungsi bantu aljabar linear (pengganti numpy, Python murni)
# ------------------------------------------------------------------
def format_larik(v):
    """Tulis vektor seperti [ 2.246154 -0.861538] (digit seperlunya, titik desimal sejajar)."""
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


def kali_matriks_vektor(A, v):
    return [sum(a * b for a, b in zip(baris, v)) for baris in A]


def selesaikan(A, b):
    """Selesaikan A x = b (eliminasi Gauss + pivot parsial + substitusi balik)."""
    n = len(A)
    M = [list(map(float, A[i])) + [float(b[i])] for i in range(n)]
    for k in range(n):
        p = max(range(k, n), key=lambda r: abs(M[r][k]))
        M[k], M[p] = M[p], M[k]
        for r in range(k + 1, n):
            f = M[r][k] / M[k][k]
            M[r] = [a - f * c for a, c in zip(M[r], M[k])]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (M[i][n] - sum(M[i][j] * x[j] for j in range(i + 1, n))) / M[i][i]
    return x


def invers(A):
    """Invers matriks: kolom ke-j = solusi A x = e_j."""
    n = len(A)
    kolom = [selesaikan(A, [1.0 if i == j else 0.0 for i in range(n)]) for j in range(n)]
    return [[kolom[j][i] for j in range(n)] for i in range(n)]


def linspace(a, b, n):
    h = (b - a) / (n - 1)
    return [a + i * h for i in range(n - 1)] + [float(b)]


# ------------------------------------------------------------------
# Regresi logistik & log-likelihood
# ------------------------------------------------------------------
def sigmoid(z):
    return 1 / (1 + math.exp(-z)) if z > -700 else 0.0


def log_likelihood(b, X, y):
    p = [sigmoid(z) for z in kali_matriks_vektor(X, b)]
    return sum(yi * math.log(pi) + (1 - yi) * math.log(1 - pi) for yi, pi in zip(y, p))


def matriks_informasi(X, p):
    """I = X^T W X,  W = diag(p_i (1 - p_i))."""
    k = len(X[0])
    W = [pi * (1 - pi) for pi in p]
    return [[sum(w * xi[a] * xi[c] for w, xi in zip(W, X)) for c in range(k)] for a in range(k)]


def newton_raphson(X, y, iterasi=25, catat=False):
    k = len(X[0])
    b = [0.0] * k
    jejak = [(b[:], log_likelihood(b, X, y))]
    for it in range(iterasi):
        p = [sigmoid(z) for z in kali_matriks_vektor(X, b)]
        W = [pi * (1 - pi) for pi in p]
        U = [sum((yi - pi) * xi[a] for yi, pi, xi in zip(y, p, X)) for a in range(k)]   # X^T (y - p)
        I = matriks_informasi(X, p)
        langkah = selesaikan(I, U)
        if catat and it == 0:
            print(f"   p awal = {format_larik([round(v, 4) for v in p])}, "
                  f"W = p(1-p) = {format_larik([round(v, 4) for v in W])}")
            print(f"   U = X^T (y - p) = {format_larik([round(v, 6) for v in U])}")
            det_I = I[0][0] * I[1][1] - I[0][1] * I[1][0]
            print(f"   I = X^T W X = {[[round(v, 6) for v in baris] for baris in I]}, det(I) = {det_I:.6f}")
            print(f"   langkah = I^-1 U = {format_larik([round(v, 6) for v in langkah])}")
        b = [bi + li for bi, li in zip(b, langkah)]
        jejak.append((b[:], log_likelihood(b, X, y)))
        if max(abs(v) for v in langkah) < 1e-10:
            break
    p = [sigmoid(z) for z in kali_matriks_vektor(X, b)]
    I_inv = invers(matriks_informasi(X, p))
    se = [math.sqrt(I_inv[i][i]) for i in range(k)]
    return b, se, jejak


def gamma_bawah_reg(s, x):
    """P(s, x) = gamma tak lengkap bawah teregularisasi (deret / pecahan berlanjut)."""
    if x <= 0:
        return 0.0
    if x < s + 1:
        suku = 1.0 / s
        total = suku
        k = 1
        while abs(suku) > 1e-15 * abs(total):
            suku *= x / (s + k)
            total += suku
            k += 1
        return total * math.exp(-x + s * math.log(x) - math.lgamma(s))
    bb = x + 1 - s
    c = 1e300
    d = 1 / bb
    h = d
    for i in range(1, 500):
        an = -i * (i - s)
        bb += 2
        d = an * d + bb
        d = 1 / d if d != 0 else 1e300
        c = bb + an / c
        h *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return 1 - math.exp(-x + s * math.log(x) - math.lgamma(s)) * h


def chi2_sf(x, db):
    return 1 - gamma_bawah_reg(db / 2, x / 2)


def chi2_pdf(x, db):
    k = db / 2
    return math.exp((k - 1) * math.log(x) - x / 2 - k * math.log(2) - math.lgamma(k))


def p_wald(z):
    return math.erfc(abs(z) / math.sqrt(2))


# ------------------------------------------------------------------
# BAGIAN A
# ------------------------------------------------------------------
def bagian_a():
    garis("BAGIAN A - REGRESI LOGISTIK 6 DATA (cocokkan dengan perhitungan_manual.md)")
    x, y = X_MANUAL, Y_MANUAL
    X = [[1.0, xi] for xi in x]
    print(f"x = {[int(v) for v in x]}, y = {[int(v) for v in y]}")
    b0 = [0.0, 0.0]
    ll0 = log_likelihood(b0, X, y)
    print(f"LL pada b = (0, 0): semua p = 0.5 -> LL = 6 x ln(0.5) = 6 x {math.log(0.5):.6f} = {ll0:.6f}")
    print("Iterasi Newton-Raphson ke-1 (dari b = (0, 0)):")
    b, se, jejak = newton_raphson(X, y, catat=True)
    b1, ll1 = jejak[1]
    print(f"   b(1) = {format_larik([round(v, 6) for v in b1])}, LL(b(1)) = {ll1:.6f}")
    p1 = [sigmoid(z) for z in kali_matriks_vektor(X, b1)]
    for xi, yi, pi in zip(x, y, p1):
        z = b1[0] + b1[1] * xi
        suku = yi * math.log(pi) + (1 - yi) * math.log(1 - pi)
        print(f"      x = {xi:.0f}: z = {b1[0]:.6f} + ({b1[1]:.6f}) x {xi:.0f} = {z:.6f}, p = {pi:.6f}, "
              f"y = {yi:.0f}, suku = {suku:.6f}")
    print("Iterasi selanjutnya:")
    for k, (bk, llk) in enumerate(jejak[2:], 2):
        print(f"   iterasi {k}: b = ({bk[0]:.6f}, {bk[1]:.6f}), LL = {llk:.6f}")
    llm = jejak[-1][1]
    G = 2 * (llm - ll0)
    print(f"MLE: b0 = {b[0]:.4f}, b1 = {b[1]:.4f}, SE(b1) = {se[1]:.4f}, odds ratio e^b1 = {math.exp(b[1]):.4f}")
    print(f"Uji rasio likelihood: G = 2 x ({llm:.6f} - ({ll0:.6f})) = {G:.4f}; chi2(1; 0.05) = 3.841 -> "
          f"p = {chi2_sf(G, 1):.4f} ({'signifikan' if G > 3.841 else 'tidak signifikan'})")
    return X, y, b, jejak, ll0


# ------------------------------------------------------------------
# BAGIAN B
# ------------------------------------------------------------------
NAMA_PREDIKTOR = ["Menunda persiapan (1 = ya)", "Jarak tempuh (km)", "Kendaraan pribadi (1 = ya)"]


def data_mahasiswa(n=35, seed=15181):          # seed dipilih agar hasil mirip angka jurnal
    rng = random.Random(seed)
    menunda = [1.0 if rng.random() < 0.4 else 0.0 for _ in range(n)]
    jarak = [round(rng.uniform(1, 20), 1) for _ in range(n)]
    kendaraan = [1.0 if rng.random() < 0.6 else 0.0 for _ in range(n)]
    eta = [1.4 - 1.7 * m - 0.10 * j + 1.3 * k for m, j, k in zip(menunda, jarak, kendaraan)]
    y = [1.0 if rng.random() < sigmoid(e) else 0.0 for e in eta]
    return menunda, jarak, kendaraan, y


def bagian_b(X_a, y_a, b_a, jejak_a, ll0_a):
    garis("BAGIAN B - STUDI KASUS: KETEPATAN WAKTU KEHADIRAN 35 MAHASISWA (DATA SIMULASI)")
    menunda, jarak, kendaraan, y = data_mahasiswa()
    n = len(y)
    X = [[1.0, m, j, k] for m, j, k in zip(menunda, jarak, kendaraan)]
    b, se, jejak = newton_raphson(X, y)
    ll_model = jejak[-1][1]
    pbar = sum(y) / n
    ll_null = n * (pbar * math.log(pbar) + (1 - pbar) * math.log(1 - pbar))
    G = 2 * (ll_model - ll_null)
    p_G = chi2_sf(G, 3)
    print(f"n = {n}, tepat waktu = {int(sum(y))} ({pbar*100:.1f}%)")
    print(f"Newton-Raphson konvergen dalam {len(jejak)-1} iterasi")
    print(f"LL(konstanta saja) = {ll_null:.4f}, LL(model) = {ll_model:.4f}, -2LL = {-2*ll_model:.4f}")
    print(f"Uji rasio likelihood: G = {G:.4f}, db = 3, p = {p_G:.4f}  (jurnal: p = 0,003)")
    print(f"{'Prediktor':28s} {'b':>8s} {'SE':>7s} {'Wald z':>7s} {'p':>7s} {'OR':>7s} {'IK 95% OR':>16s}")
    hasil = []
    for nama, bj, sj in zip(["Konstanta"] + NAMA_PREDIKTOR, b, se):
        z = bj / sj
        OR = math.exp(bj)
        lo, hi = math.exp(bj - 1.96 * sj), math.exp(bj + 1.96 * sj)
        hasil.append((nama, bj, sj, z, p_wald(z), OR, lo, hi))
        print(f"{nama:28s} {bj:8.4f} {sj:7.4f} {z:7.3f} {p_wald(z):7.4f} {OR:7.3f}   {lo:6.3f} - {hi:6.3f}")
    print("(jurnal: menunda persiapan p = 0,028; OR = 0,196; IK 95% 0,046 - 0,842)")
    R2_mcf = 1 - ll_model / ll_null
    prediksi = [1.0 if sigmoid(z) >= 0.5 else 0.0 for z in kali_matriks_vektor(X, b)]
    tepat = sum(1 for a, c in zip(prediksi, y) if a == c) / n
    print(f"Pseudo R^2 McFadden = {R2_mcf:.4f}; ketepatan klasifikasi = {tepat*100:.1f}%")

    # ---------------- Grafik 1: contoh manual ----------------
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    xx = linspace(-1, 5, 200)
    geser = [0, 0.03, -0.03, 0, 0, 0]
    ax[0].scatter([r[1] for r in X_a], [v + g for v, g in zip(y_a, geser)], s=60, color=WARNA[1], zorder=3,
                  label="data (y = 1 tepat waktu)")
    for k, (bk, llk) in enumerate(jejak_a[1:4], 1):
        ax[0].plot(xx, [sigmoid(bk[0] + bk[1] * v) for v in xx], color=ABU, lw=1, ls="--",
                   label="iterasi 1–3" if k == 1 else None)
    ax[0].plot(xx, [sigmoid(b_a[0] + b_a[1] * v) for v in xx], color=WARNA[0],
               label=f"MLE: p = 1/(1+e^-({b_a[0]:.3f} {b_a[1]:+.3f}x))")
    ax[0].set_xlabel("x")
    ax[0].set_ylabel("peluang y = 1")
    ax[0].set_ylim(-0.08, 1.1)
    ax[0].legend(fontsize=8, loc="lower left")
    ax[0].set_title("Kurva logistik makin pas setiap iterasi")
    g0, g1 = linspace(-1.5, 6, 160), linspace(-3, 1, 160)
    B0 = [g0[:] for _ in g1]                                   # grid (baris = b1, kolom = b0)
    B1 = [[v] * len(g0) for v in g1]
    LL = [[log_likelihood([a, c], X_a, y_a) for a in g0] for c in g1]
    lv = linspace(-14, -3.0, 12) + [-2.8, -2.65, -2.58]
    cs = ax[1].contourf(B0, B1, LL, levels=lv, cmap="Blues", extend="both")
    ax[1].contour(B0, B1, LL, levels=lv, colors="white", linewidths=0.4)
    ax[1].plot([bk[0] for bk, _ in jejak_a], [bk[1] for bk, _ in jejak_a], marker="o", color=WARNA[1], ms=5,
               lw=1.5, label="langkah Newton-Raphson")
    ax[1].scatter([b_a[0]], [b_a[1]], marker="*", s=220, color=WARNA[3], zorder=5, label="maksimum LL (MLE)")
    ax[1].set_xlabel("b0")
    ax[1].set_ylabel("b1")
    ax[1].legend(fontsize=8, loc="lower left")
    fig.colorbar(cs, ax=ax[1], label="log-likelihood")
    ax[1].set_title("Permukaan log-likelihood: MLE = puncaknya")
    ax[1].grid(False)
    fig.tight_layout()
    simpan(fig, "ll_01_contoh_manual.png")
    plt.close(fig)

    # ---------------- Grafik 2: konvergensi ----------------
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    it = list(range(len(jejak)))
    ax[0].plot(it, [llk for _, llk in jejak], marker="o", color=WARNA[0])
    ax[0].axhline(ll_null, color=ABU, lw=1, ls="--")
    ax[0].text(len(jejak) - 1, ll_null - 0.6, f"LL konstanta saja = {ll_null:.2f}", ha="right", fontsize=8,
               color="#666666")
    ax[0].set_xlabel("iterasi Newton-Raphson")
    ax[0].set_ylabel("log-likelihood")
    ax[0].set_title("LL naik lalu stabil (konvergen)")
    for j, (nm, w) in enumerate(zip(NAMA_PREDIKTOR, [WARNA[1], WARNA[2], WARNA[3]]), 1):
        ax[1].plot(it, [bk[j] for bk, _ in jejak], marker="o", color=w, label=nm)
    ax[1].axhline(0, color="#666666", lw=0.8)
    ax[1].set_xlabel("iterasi Newton-Raphson")
    ax[1].set_ylabel("koefisien b")
    ax[1].legend(fontsize=8)
    ax[1].set_title("Koefisien menuju nilai MLE")
    fig.tight_layout()
    simpan(fig, "ll_02_konvergensi_mle.png", CATATAN_SIMULASI)
    plt.close(fig)

    # ---------------- Grafik 3: uji rasio likelihood ----------------
    fig, ax = plt.subplots(figsize=(10, 4.2))
    xs = linspace(0.01, max(20, G + 3), 400)
    ax.plot(xs, [chi2_pdf(v, 3) for v in xs], color=WARNA[0], label="sebaran chi-kuadrat (db = 3)")
    ekor = [v for v in xs if v >= G]
    ax.fill_between(ekor, [chi2_pdf(v, 3) for v in ekor], color=WARNA[1], alpha=0.4, label=f"p = {p_G:.4f}")
    ax.axvline(7.815, color="#191919", lw=0.8, ls="--")
    ax.text(7.9, ax.get_ylim()[1] * 0.85, "batas kritis 5% = 7,815", fontsize=8)
    ax.axvline(G, color=WARNA[1], lw=1.5)
    ax.text(G + 0.2, ax.get_ylim()[1] * 0.5, f"G = {G:.2f}", fontsize=9, fontweight="bold")
    ax.set_xlabel("statistik G = 2 [LL(model) − LL(konstanta)]")
    ax.set_ylabel("kepadatan")
    ax.legend(fontsize=8)
    ax.set_title("Uji rasio likelihood: model dengan 3 prediktor signifikan")
    fig.tight_layout()
    simpan(fig, "ll_03_uji_rasio_likelihood.png", CATATAN_SIMULASI)
    plt.close(fig)

    # ---------------- Grafik 4: odds ratio ----------------
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for i, (nama, bj, sj, z, p, OR, lo, hi) in enumerate(hasil[1:]):
        w = WARNA[1] if p < 0.05 else ABU
        ax.plot([lo, hi], [i, i], color=w, lw=2.5)
        ax.scatter([OR], [i], color=w, s=70, zorder=3)
        ax.text(OR, i - 0.22, f"OR = {OR:.3f}, IK 95% {lo:.3f}–{hi:.3f}, p = {p:.3f}", ha="center",
                va="bottom", fontsize=8.5)
    ax.axvline(1, color="#191919", lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_yticks(range(3), NAMA_PREDIKTOR)
    ax.set_ylim(-0.6, 2.4)
    ax.invert_yaxis()
    ax.set_xlabel("odds ratio e^b dengan IK 95% (skala log; garis putus = 1 = tidak berpengaruh)")
    ax.set_xlim(0.01, 200)
    ax.set_title("Menunda persiapan menurunkan peluang tepat waktu (OR < 1, signifikan)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    simpan(fig, "ll_04_odds_ratio.png", CATATAN_SIMULASI)
    plt.close(fig)

    # ---------------- Grafik 5: peluang prediksi ----------------
    fig, ax = plt.subplots(figsize=(10, 4.4))
    jj = linspace(1, 20, 100)
    for mnd, ls in [(0, "-"), (1, "--")]:
        for kd, w in [(1, WARNA[0]), (0, WARNA[1])]:
            p = [sigmoid(b[0] + b[1] * mnd + b[2] * v + b[3] * kd) for v in jj]
            ax.plot(jj, p, color=w, ls=ls,
                    label=f"{'menunda' if mnd else 'tidak menunda'}, {'kendaraan pribadi' if kd else 'tanpa kendaraan'}")
    ax.set_xlabel("jarak tempuh ke kampus (km)")
    ax.set_ylabel("peluang tepat waktu")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    ax.set_title("Peluang tepat waktu menurut model MLE")
    fig.tight_layout()
    simpan(fig, "ll_05_peluang_prediksi.png", CATATAN_SIMULASI)
    plt.close(fig)

    print("\nKesimpulan: log-likelihood mengukur seberapa cocok parameter dengan data; nilai b yang")
    print("memaksimumkannya (MLE) dipakai jurnal untuk menaksir pengaruh tiap faktor dan menguji model.")


def main():
    X, y, b, jejak, ll0 = bagian_a()
    bagian_b(X, y, b, jejak, ll0)


if __name__ == "__main__":
    main()
    if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template"):
        plt.show()
