# -*- coding: utf-8 -*-
"""
=====================================================================
 UAS MATEMATIKA INFORMATIKA II
 25. LOG MULTIVARIATE  (log-densitas distribusi normal multivariat)
---------------------------------------------------------------------
 Jurnal : Patil, P. R., & Kale, G. (2023). Univariate and Multivariate Gaussian
          Models for Anomaly Detection in Multi Tenant Distributed Systems.
          International Journal of Advanced Computer Science and Applications
          (IJACSA), 14(3), 703-.
 Link   : https://thesai.org/Publications/ViewPaper?Volume=14&Issue=3&Code=IJACSA&SerialNo=82
 DOI    : https://doi.org/10.14569/IJACSA.2023.0140382
---------------------------------------------------------------------
 Rumus:
   Univariat (tiap fitur dianggap bebas):
     log p(x) = SUM_j [ -1/2 ln(2 pi s_j^2) - (x_j - m_j)^2 / (2 s_j^2) ]
   Multivariat (memperhitungkan korelasi lewat matriks kovarians S):
     log p(x) = -(d/2) ln(2 pi) - 1/2 ln|S| - 1/2 (x - m)^T S^-1 (x - m)
     m = rata-rata,  S = (1/m) SUM (x_i - m)(x_i - m)^T
   Data dianggap anomali jika log p(x) < log(epsilon); epsilon dipilih pada data
   validasi agar F1 terbesar.
   Mengapa log? Perkalian banyak peluang kecil -> sangat kecil (underflow);
   log mengubah perkalian menjadi penjumlahan yang aman.
---------------------------------------------------------------------
 BAGIAN A - 5 data latih 2 fitur (angka SAMA dengan perhitungan_manual.md)
 BAGIAN B - metrik VM multi-tenant (data SIMULASI): univariat vs multivariat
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
CATATAN_SIMULASI = ("Catatan: metrik VM (CPU, memori, jaringan, disk) adalah data SIMULASI, bukan dataset "
                    "jurnal.")
X_LATIH = [[2.0, 2.0], [3.0, 4.0], [4.0, 4.0], [5.0, 6.0], [6.0, 9.0]]
TITIK_UJI = {"A": [5.0, 6.0], "B": [6.0, 3.0]}
LN2PI = math.log(2 * math.pi)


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
def rata(daftar):
    return sum(daftar) / len(daftar)


def linspace(a, b, n):
    h = (b - a) / (n - 1)
    return [a + i * h for i in range(n - 1)] + [float(b)]


def kuantil(data_terurut, q):
    """Kuantil (interpolasi linear) dari data yang SUDAH diurutkan; q dalam 0..1."""
    pos = q * (len(data_terurut) - 1)
    bawah = int(math.floor(pos))
    atas = min(bawah + 1, len(data_terurut) - 1)
    return data_terurut[bawah] + (data_terurut[atas] - data_terurut[bawah]) * (pos - bawah)


def invers_dan_logdet(S):
    """Invers matriks (Gauss-Jordan, pivot parsial) sekaligus ln|det S| (dari hasil kali pivot)."""
    n = len(S)
    M = [list(map(float, S[i])) + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    logdet = 0.0
    for k in range(n):
        p = max(range(k, n), key=lambda r: abs(M[r][k]))
        M[k], M[p] = M[p], M[k]
        piv = M[k][k]
        logdet += math.log(abs(piv))
        M[k] = [v / piv for v in M[k]]
        for r in range(n):
            if r != k:
                f = M[r][k]
                M[r] = [a - f * b for a, b in zip(M[r], M[k])]
    return [baris[n:] for baris in M], logdet


def cholesky(A):
    n = len(A)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            L[i][j] = math.sqrt(A[i][i] - s) if i == j else (A[i][j] - s) / L[j][j]
    return L


class GaussUnivariat:
    def fit(self, X):
        n, d = len(X), len(X[0])
        self.m = [sum(x[j] for x in X) / n for j in range(d)]
        self.v = [sum((x[j] - self.m[j]) ** 2 for x in X) / n for j in range(d)]   # pembagi m (MLE)
        self.konst = [-0.5 * math.log(2 * math.pi * v) for v in self.v]
        return self

    def log_p_satu(self, x):
        return sum(c - (xj - mj) ** 2 / (2 * vj) for c, xj, mj, vj in zip(self.konst, x, self.m, self.v))

    def log_p(self, X):
        return [self.log_p_satu(x) for x in X]


class GaussMultivariat:
    def fit(self, X):
        n, d = len(X), len(X[0])
        self.m = [sum(x[j] for x in X) / n for j in range(d)]
        D = [[x[j] - self.m[j] for j in range(d)] for x in X]
        self.S = [[sum(r[i] * r[j] for r in D) / n for j in range(d)] for i in range(d)]
        self.S_inv, self.logdet = invers_dan_logdet(self.S)
        return self

    def mahal2_satu(self, x):
        d = [a - b for a, b in zip(x, self.m)]
        return sum(d[i] * sum(self.S_inv[i][j] * d[j] for j in range(len(d))) for i in range(len(d)))

    def log_p_satu(self, x):
        d = len(self.m)
        return -0.5 * d * LN2PI - 0.5 * self.logdet - 0.5 * self.mahal2_satu(x)

    def log_p(self, X):
        return [self.log_p_satu(x) for x in X]


def f1_terbaik(skor, label, kandidat):
    """Pilih ambang log(epsilon): prediksi anomali jika skor < ambang."""
    best = (-1, None, 0, 0)
    for t in kandidat:
        tp = fp = fn = 0
        for s, l in zip(skor, label):
            if s < t:
                if l:
                    tp += 1
                else:
                    fp += 1
            elif l:
                fn += 1
        if tp == 0:
            continue
        P = tp / (tp + fp)
        R = tp / (tp + fn)
        F = 2 * P * R / (P + R)
        if F > best[0]:
            best = (F, t, P, R)
    return best


def evaluasi(skor, label, t):
    tp = sum(1 for s, l in zip(skor, label) if s < t and l)
    fp = sum(1 for s, l in zip(skor, label) if s < t and not l)
    fn = sum(1 for s, l in zip(skor, label) if s >= t and l)
    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    return P, R, F


# ------------------------------------------------------------------
# BAGIAN A
# ------------------------------------------------------------------
def bagian_a():
    garis("BAGIAN A - 5 DATA LATIH, 2 FITUR (cocokkan dengan perhitungan_manual.md)")
    X = X_LATIH
    print("Data latih (x1, x2): " + ", ".join(f"({a:.0f}, {b:.0f})" for a, b in X))
    mv = GaussMultivariat().fit(X)
    uv = GaussUnivariat().fit(X)
    D = [[x[0] - mv.m[0], x[1] - mv.m[1]] for x in X]
    print(f"Rata-rata m = ({mv.m[0]:.0f}, {mv.m[1]:.0f})")
    print(f"Selisih x - m: " + ", ".join(f"({a:.0f}, {b:.0f})" for a, b in D))
    print(f"var(x1) = SUM d1^2 / 5 = {sum(d[0]**2 for d in D):.0f} / 5 = {mv.S[0][0]:.4f}")
    print(f"var(x2) = SUM d2^2 / 5 = {sum(d[1]**2 for d in D):.0f} / 5 = {mv.S[1][1]:.4f}")
    print(f"cov(x1, x2) = SUM d1 d2 / 5 = {sum(d[0]*d[1] for d in D):.0f} / 5 = {mv.S[0][1]:.4f}")
    det = mv.S[0][0] * mv.S[1][1] - mv.S[0][1] ** 2
    print(f"|S| = {mv.S[0][0]:.1f} x {mv.S[1][1]:.1f} - {mv.S[0][1]:.1f}^2 = {det:.4f};  ln|S| = {math.log(det):.6f}")
    print(f"S^-1 = (1/{det:.2f}) x [[{mv.S[1][1]:.1f}, {-mv.S[0][1]:.1f}], [{-mv.S[0][1]:.1f}, {mv.S[0][0]:.1f}]] = "
          f"[[{mv.S_inv[0][0]:.6f}, {mv.S_inv[0][1]:.6f}], [{mv.S_inv[1][0]:.6f}, {mv.S_inv[1][1]:.6f}]]")
    print(f"ln(2 pi) = {LN2PI:.6f}")
    hasil = {}
    for nama, x in TITIK_UJI.items():
        d = [x[0] - mv.m[0], x[1] - mv.m[1]]
        q = mv.mahal2_satu(x)
        lp = mv.log_p_satu(x)
        lpu = uv.log_p_satu(x)
        rinci_u = []
        for j in range(2):
            suku = -0.5 * math.log(2 * math.pi * uv.v[j]) - (x[j] - uv.m[j]) ** 2 / (2 * uv.v[j])
            rinci_u.append(suku)
        hasil[nama] = (q, lp, lpu, rinci_u)
        print(f"\nTitik {nama} = ({x[0]:.0f}, {x[1]:.0f}), d = x - m = ({d[0]:.0f}, {d[1]:.0f})")
        print(f"   d^T S^-1 d = {mv.S_inv[0][0]:.6f} x {d[0]**2:.0f} + 2 x ({mv.S_inv[0][1]:.6f}) x {d[0]*d[1]:.0f} + "
              f"{mv.S_inv[1][1]:.6f} x {d[1]**2:.0f} = {q:.6f}")
        print(f"   log p multivariat = -ln(2 pi) - 1/2 ln|S| - 1/2 x {q:.6f} = -{LN2PI:.6f} - ({0.5*math.log(det):.6f}) "
              f"- {0.5*q:.6f} = {lp:.6f}")
        print(f"   log p univariat = ({rinci_u[0]:.6f}) + ({rinci_u[1]:.6f}) = {lpu:.6f}")
        print(f"   p multivariat = e^{lp:.4f} = {math.exp(lp):.3e}")
    print("\nKesimpulan contoh: univariat menilai B hanya sedikit kurang wajar dari A, multivariat")
    print("menilai B sangat tidak wajar karena melawan korelasi x1-x2 (x1 tinggi tetapi x2 rendah).")
    return mv, uv, hasil


# ------------------------------------------------------------------
# BAGIAN B
# ------------------------------------------------------------------
FITUR = ["CPU (%)", "Memori (%)", "Jaringan (MB/s)", "Disk I/O (MB/s)"]
MU = [45.0, 60.0, 30.0, 20.0]
SD = [10.0, 8.0, 9.0, 6.0]
KOR = [[1.0, 0.2, 0.85, 0.5],
       [0.2, 1.0, 0.2, 0.4],
       [0.85, 0.2, 1.0, 0.3],
       [0.5, 0.4, 0.3, 1.0]]
COV = [[KOR[i][j] * SD[i] * SD[j] for j in range(4)] for i in range(4)]
L_COV = cholesky(COV)


def data_normal(rng, n):
    """n sampel x ~ N(MU, COV):  x = MU + L z,  L = Cholesky(COV), z ~ N(0, I)."""
    hasil = []
    for _ in range(n):
        z = [rng.gauss(0, 1) for _ in range(4)]
        hasil.append([MU[r] + sum(L_COV[r][c] * z[c] for c in range(r + 1)) for r in range(4)])
    return hasil


def data_anomali(rng, n):
    """Separuh 'ekstrem' (nilai sangat besar), separuh 'pola janggal' (melawan korelasi)."""
    n1 = n // 2
    eks = data_normal(rng, n1)
    kolom = [rng.randrange(4) for _ in range(n1)]
    for i, k in enumerate(kolom):
        eks[i][k] = MU[k] + SD[k] * rng.uniform(3.2, 4.5)
    n2 = n - n1
    jang = data_normal(rng, n2)
    arah = [1.0 if i % 2 == 0 else -1.0 for i in range(n2)]   # +1: CPU rendah & jaringan tinggi, -1: sebaliknya
    for i in range(n2):
        jang[i][0] = MU[0] - arah[i] * rng.uniform(0.8, 2.2) * SD[0]
    for i in range(n2):
        jang[i][2] = MU[2] + arah[i] * rng.uniform(0.8, 2.2) * SD[2]
    tipe = ["ekstrem"] * n1 + ["pola janggal"] * n2
    return eks + jang, tipe


def bagian_b(mv_a, uv_a, hasil_a):
    garis("BAGIAN B - STUDI KASUS: DETEKSI ANOMALI VM MULTI-TENANT (DATA SIMULASI)")
    rng = random.Random(25)
    latih = data_normal(rng, 3000)
    val_n = data_normal(rng, 1000)
    val_a, _ = data_anomali(rng, 60)
    uji_n = data_normal(rng, 1000)
    uji_a, tipe_uji = data_anomali(rng, 60)
    Xv = val_n + val_a
    yv = [False] * len(val_n) + [True] * len(val_a)
    Xu = uji_n + uji_a
    yu = [False] * len(uji_n) + [True] * len(uji_a)

    uv = GaussUnivariat().fit(latih)
    mv = GaussMultivariat().fit(latih)
    print("Rata-rata latih: " + ", ".join(f"{f} {m:.1f}" for f, m in zip(FITUR, mv.m)))
    print("Korelasi CPU-Jaringan dari data latih = "
          f"{mv.S[0][2] / math.sqrt(mv.S[0][0] * mv.S[2][2]):.3f}")
    hasil = {}
    for nama, model in [("Univariat", uv), ("Multivariat", mv)]:
        sv = model.log_p(Xv)
        sv_urut = sorted(sv)
        kandidat = [kuantil(sv_urut, q) for q in linspace(0.001, 0.2, 400)]
        F, t, P, R = f1_terbaik(sv, yv, kandidat)
        su = model.log_p(Xu)
        Pu, Ru, Fu = evaluasi(su, yu, t)
        su_anomali = su[len(uji_n):]
        per_tipe = {tp: rata([1.0 if s < t else 0.0 for s, ti in zip(su_anomali, tipe_uji) if ti == tp])
                    for tp in ["ekstrem", "pola janggal"]}
        fp_rate = rata([1.0 if s < t else 0.0 for s in su[:len(uji_n)]])
        hasil[nama] = dict(t=t, P=Pu, R=Ru, F=Fu, per_tipe=per_tipe, skor=su, fp=fp_rate)
        print(f"   {nama:11s}: log(epsilon) = {t:8.3f} | uji: precision {Pu*100:5.1f}%  recall {Ru*100:5.1f}%  "
              f"F1 {Fu*100:5.1f}% | deteksi ekstrem {per_tipe['ekstrem']*100:5.1f}%, "
              f"pola janggal {per_tipe['pola janggal']*100:5.1f}% | alarm palsu {fp_rate*100:.1f}%")

    # mengapa log: underflow
    rng2 = random.Random(7)
    dims = [10, 50, 100, 110, 115, 120, 125, 130, 140, 160, 200]
    nol = []
    for d in dims:
        jumlah_nol, min_log = 0, float("inf")
        for _ in range(2000):
            dens = [math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi) * 1e-2      # kepadatan fitur bersatuan kecil
                    for z in (rng2.gauss(0, 1) for _ in range(d))]
            prod = math.prod(dens)                                             # hasil kali peluang
            logs = sum(math.log(v) for v in dens)                              # jumlah log-peluang
            jumlah_nol += prod == 0.0
            min_log = min(min_log, logs)
        nol.append((d, jumlah_nol / 2000, min_log))
        print(f"   d = {d:3d} fitur: perkalian peluang = 0 (underflow) pada {jumlah_nol / 2000 * 100:5.1f}% data; "
              f"jumlah log tetap terhingga (min {min_log:.1f})")

    # ---------------- Grafik 1: contoh manual ----------------
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
    s1, s2 = linspace(0, 9, 200), linspace(-2, 12, 200)
    g1 = [s1[:] for _ in s2]
    g2 = [[v] * len(s1) for v in s2]
    for a, (model, jd) in enumerate([(uv_a, "Univariat (fitur dianggap bebas)"),
                                     (mv_a, "Multivariat (memakai kovarians)")]):
        L = [[model.log_p_satu([u, v]) for u in s1] for v in s2]
        cs = ax[a].contourf(g1, g2, L, levels=linspace(-14, -1.5, 14), cmap="Blues", extend="min")
        ax[a].contour(g1, g2, L, levels=[-4.5], colors=[WARNA[1]], linewidths=1.5)
        ax[a].scatter([x[0] for x in X_LATIH], [x[1] for x in X_LATIH], color="#191919", s=30, zorder=4,
                      label="data latih")
        for nm, x in TITIK_UJI.items():
            lp = model.log_p_satu(x)
            ax[a].scatter([x[0]], [x[1]], marker="*", s=220, color=WARNA[3] if nm == "A" else WARNA[7], zorder=5)
            ax[a].annotate(f"{nm}: log p = {lp:.2f}", (x[0], x[1]), xytext=(10, -4), textcoords="offset points",
                           fontsize=9, fontweight="bold", color="#191919")
        ax[a].set_xlabel("x1")
        ax[a].set_ylabel("x2")
        ax[a].set_title(jd)
        ax[a].grid(False)
        fig.colorbar(cs, ax=ax[a], label="log p(x)")
    ax[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Garis oranye: log p = −4,5. B dianggap wajar oleh model univariat, tetapi sangat janggal oleh multivariat",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    simpan(fig, "mv_01_contoh_manual.png")
    plt.close(fig)

    # ---------------- Grafik 2: data VM ----------------
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter([x[0] for x in uji_n], [x[2] for x in uji_n], s=8, color=ABU, label="normal")
    eks = [x for x, t in zip(uji_a, tipe_uji) if t == "ekstrem"]
    jng = [x for x, t in zip(uji_a, tipe_uji) if t != "ekstrem"]
    ax.scatter([x[0] for x in eks], [x[2] for x in eks], s=40, color=WARNA[3], marker="^", label="anomali ekstrem")
    ax.scatter([x[0] for x in jng], [x[2] for x in jng], s=40, color=WARNA[7], marker="D",
               label="anomali pola janggal")
    # kontur ambang multivariat & univariat pada irisan (memori, disk = rata-rata)
    t1, t3 = linspace(0, 100, 220), linspace(-10, 75, 220)
    c1 = [t1[:] for _ in t3]
    c3 = [[v] * len(t1) for v in t3]
    for nama, model, w, ls in [("Multivariat", mv, WARNA[0], "-"), ("Univariat", uv, WARNA[1], "--")]:
        L = [[model.log_p_satu([u, MU[1], v, MU[3]]) for u in t1] for v in t3]
        ax.contour(c1, c3, L, levels=[hasil[nama]["t"]], colors=[w], linewidths=2, linestyles=ls)
        ax.plot([], [], color=w, ls=ls, label=f"batas {nama.lower()} (memori & disk = rata-rata)")
    ax.set_xlabel(FITUR[0])
    ax.set_ylabel(FITUR[2])
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Batas multivariat berbentuk elips mengikuti korelasi CPU–jaringan")
    fig.tight_layout()
    simpan(fig, "mv_02_data_vm_dan_batas.png",
           CATATAN_SIMULASI + " Segitiga di dalam awan abu-abu: nilai ekstremnya ada di memori/disk (tidak tergambar).")
    plt.close(fig)

    # ---------------- Grafik 3: sebaran skor ----------------
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    for a, nama in enumerate(["Univariat", "Multivariat"]):
        s = hasil[nama]["skor"]
        sn, sa = s[:len(uji_n)], s[len(uji_n):]
        lo = kuantil(sorted(s), 0.005)
        bins = linspace(max(lo, -40), max(s), 50)

        def klip(daftar):
            return [max(v, bins[0]) for v in daftar]
        ax[a].hist(klip(sn), bins=bins, color=ABU, label="normal", density=True)
        ax[a].hist(klip([v for v, t in zip(sa, tipe_uji) if t == "ekstrem"]), bins=bins, color=WARNA[3], alpha=0.8,
                   label="ekstrem", density=True)
        ax[a].hist(klip([v for v, t in zip(sa, tipe_uji) if t == "pola janggal"]), bins=bins, color=WARNA[7],
                   alpha=0.7, label="pola janggal", density=True)
        ax[a].axvline(hasil[nama]["t"], color="#191919", lw=1.2, ls="--")
        ax[a].text(hasil[nama]["t"], ax[a].get_ylim()[1] * 0.9, " log ε", fontsize=9)
        ax[a].set_xlabel("log p(x)  (nilai < −40 digabung di kiri)")
        ax[a].set_ylabel("kepadatan")
        ax[a].legend(fontsize=8, loc="upper left")
        ax[a].set_title(f"{nama}: anomali = log p di kiri garis")
    fig.tight_layout()
    simpan(fig, "mv_03_sebaran_log_p.png", CATATAN_SIMULASI)
    plt.close(fig)

    # ---------------- Grafik 4: kinerja ----------------
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    metrik = ["precision", "recall", "F1"]
    for k, (nama, w) in enumerate([("Univariat", WARNA[1]), ("Multivariat", WARNA[0])]):
        vals = [hasil[nama]["P"] * 100, hasil[nama]["R"] * 100, hasil[nama]["F"] * 100]
        xs = [i + (k - 0.5) * 0.38 for i in range(3)]
        ax[0].bar(xs, vals, width=0.36, color=w, label=nama)
        for xx, v in zip(xs, vals):
            ax[0].text(xx, v + 1.5, f"{v:.1f}", ha="center", fontsize=8)
    ax[0].set_xticks(range(3), metrik)
    ax[0].set_ylim(0, 110)
    ax[0].set_ylabel("%")
    ax[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    ax[0].set_title("Kinerja pada data uji")
    ax[0].grid(axis="x", visible=False)
    tipe = ["ekstrem", "pola janggal"]
    for k, (nama, w) in enumerate([("Univariat", WARNA[1]), ("Multivariat", WARNA[0])]):
        vals = [hasil[nama]["per_tipe"][t] * 100 for t in tipe]
        xs = [i + (k - 0.5) * 0.38 for i in range(2)]
        ax[1].bar(xs, vals, width=0.36, color=w, label=nama)
        for xx, v in zip(xs, vals):
            ax[1].text(xx, v + 1.5, f"{v:.0f}%", ha="center", fontsize=9)
    ax[1].set_xticks(range(2), ["anomali ekstrem", "anomali pola janggal\n(melawan korelasi)"])
    ax[1].set_ylim(0, 115)
    ax[1].set_ylabel("anomali terdeteksi (%)")
    ax[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax[1].set_title("Multivariat menangkap pola janggal yang lolos dari univariat")
    ax[1].grid(axis="x", visible=False)
    fig.tight_layout()
    simpan(fig, "mv_04_kinerja_deteksi.png", CATATAN_SIMULASI)
    plt.close(fig)

    # ---------------- Grafik 5: kenapa log ----------------
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot([d for d, _, _ in nol], [p * 100 for _, p, _ in nol], marker="o", color=WARNA[7],
            label="hasil kali peluang = 0 (underflow)")
    ax.plot([d for d, _, _ in nol], [0] * len(nol), marker="o", color=WARNA[0], label="jumlah log-peluang (selalu terhitung)")
    ax.set_xlabel("banyak fitur d")
    ax.set_ylabel("% data yang skornya hilang")
    ax.set_ylim(-5, 105)
    ax.legend(fontsize=8, loc="center left")
    ax.set_title("Kenapa memakai log: Π p_j cepat menjadi 0 di komputer, Σ log p_j tetap aman")
    fig.tight_layout()
    simpan(fig, "mv_05_kenapa_memakai_log.png",
           "Catatan: fitur acak normal baku (SIMULASI), kepadatan dikali 0,01 seperti fitur bersatuan besar.")
    plt.close(fig)

    print("\nKesimpulan: log-densitas normal multivariat memakai kovarians, sehingga data yang")
    print("melawan pola korelasi antar metrik terdeteksi sebagai anomali; bentuk log mencegah underflow.")


def main():
    mv, uv, hasil = bagian_a()
    bagian_b(mv, uv, hasil)


if __name__ == "__main__":
    main()
    if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template"):
        plt.show()
