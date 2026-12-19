# -*- coding: utf-8 -*-
"""
=====================================================================
 UAS MATEMATIKA INFORMATIKA II
 01. FUZZY GAUSSIAN MIXTURE MODEL (FGMM)
---------------------------------------------------------------------
 Jurnal : Xu, Y., Chen, R., Li, Y., Zhang, P., Yang, J., Zhao, X., Liu, M.,
          & Wu, D. (2019). Multispectral Image Segmentation Based on a Fuzzy
          Clustering Algorithm Combined with Tsallis Entropy and a Gaussian
          Mixture Model. Remote Sensing, 11(23), 2772.
 Link   : https://www.mdpi.com/2072-4292/11/23/2772
 DOI    : https://doi.org/10.3390/rs11232772
---------------------------------------------------------------------
 Rumus inti (sesuai jurnal):
   d_ij  = -ln( w_ij * N(x_i | v_j, Sigma_j) )                (ketidakmiripan)
         = (p/2) ln(2*pi) + 1/2 ln|Sigma_j|
           + 1/2 (x_i - v_j)^T Sigma_j^-1 (x_i - v_j) - ln w_ij
   u_ij  = [1 + (q-1) d_ij]^(-1/(q-1)) / SUM_k [1 + (q-1) d_ik]^(-1/(q-1))
   v_j   = SUM_i u_ij^q x_i / SUM_i u_ij^q
   Sigma_j = SUM_i u_ij^q (x_i - v_j)(x_i - v_j)^T / SUM_i u_ij^q
   w_ij  = prior; tanpa info spasial w_j = rata-rata u_ij,
           dengan HMRF w_ij = exp(-b*U_ij) / SUM_k exp(-b*U_ik)
           (U_ij = banyak tetangga piksel i yang labelnya bukan j)
---------------------------------------------------------------------
 Isi program:
   BAGIAN A - contoh kecil 1 dimensi (angka SAMA dengan perhitungan_manual.md)
   BAGIAN B - studi kasus segmentasi citra multispektral (data simulasi)
              + grafik yang menjelaskan manfaat FGMM
 Cara menjalankan : python main.py
 Library          : matplotlib saja (TANPA numpy; semua hitungan memakai
                    Python murni: list, math, random)
=====================================================================
"""
import math
import os
import random
import sys
from itertools import permutations

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# ------------------------------------------------------------------
# Pengaturan folder output & gaya grafik
# ------------------------------------------------------------------
FOLDER = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(FOLDER, "grafik")
os.makedirs(OUT, exist_ok=True)

WARNA = ["#257de0", "#f47230", "#00b894", "#f2a600",
         "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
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
CATATAN_SIMULASI = "Catatan: data citra adalah data SIMULASI untuk ilustrasi, bukan data asli jurnal."


def simpan(fig, nama, catatan=None):
    """Simpan grafik ke folder grafik/. Catatan (bila ada) ditaruh di bawah semua elemen."""
    if catatan:
        bb = fig.get_tightbbox(fig.canvas.get_renderer())       # satuan inci
        y = (bb.y0 - 0.15) / fig.get_figheight()
        fig.text(0.01, y, catatan, fontsize=8, color="#666666", ha="left", va="top")
    path = os.path.join(OUT, nama)
    fig.savefig(path, bbox_inches="tight")
    print(f"   [grafik tersimpan] grafik/{nama}")


def garis(judul):
    print("\n" + "=" * 70)
    print(judul)
    print("=" * 70)


# ------------------------------------------------------------------
# Fungsi bantu matematika (pengganti numpy, Python murni)
# ------------------------------------------------------------------
def linspace(a, b, n):
    """n titik berjarak sama dari a sampai b (termasuk b)."""
    h = (b - a) / (n - 1)
    return [a + i * h for i in range(n - 1)] + [float(b)]


def argmax(daftar):
    """Indeks elemen terbesar (indeks pertama bila ada yang sama)."""
    return max(range(len(daftar)), key=daftar.__getitem__)


def kuantil(data, q):
    """Kuantil dengan interpolasi linear antar data terurut (q dalam 0..1)."""
    s = sorted(data)
    pos = q * (len(s) - 1)
    bawah = int(math.floor(pos))
    atas = min(bawah + 1, len(s) - 1)
    return s[bawah] + (s[atas] - s[bawah]) * (pos - bawah)


def cholesky(A):
    """Dekomposisi Cholesky A = L L^T (A simetris definit positif)."""
    n = len(A)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                L[i][j] = math.sqrt(A[i][i] - s)
            else:
                L[i][j] = (A[i][j] - s) / L[j][j]
    return L


def invers(A):
    """Invers matriks dengan eliminasi Gauss-Jordan (pivot parsial)."""
    n = len(A)
    M = [list(map(float, A[i])) + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for k in range(n):
        p = max(range(k, n), key=lambda r: abs(M[r][k]))
        M[k], M[p] = M[p], M[k]
        piv = M[k][k]
        M[k] = [m / piv for m in M[k]]
        for r in range(n):
            if r != k and M[r][k] != 0.0:
                f = M[r][k]
                M[r] = [a - f * b for a, b in zip(M[r], M[k])]
    return [baris[n:] for baris in M]


def kovarians(X):
    """Matriks kovarians sampel (pembagi n-1) dari data X (list baris)."""
    n, p = len(X), len(X[0])
    m = [sum(b[j] for b in X) / n for j in range(p)]
    return [[sum((b[i] - m[i]) * (b[j] - m[j]) for b in X) / (n - 1) for j in range(p)]
            for i in range(p)]


def sampel_normal_multivariat(rng, rata, kov):
    """Satu sampel x ~ N(rata, kov): x = rata + L z, z ~ N(0, I), L = cholesky(kov)."""
    L = cholesky(kov)
    z = [rng.gauss(0.0, 1.0) for _ in rata]
    return [rata[r] + sum(L[r][c] * z[c] for c in range(r + 1)) for r in range(len(rata))]


# ------------------------------------------------------------------
# Fungsi FGMM 1 dimensi (dipakai di Bagian A)
# ------------------------------------------------------------------
def fgmm_1d_satu_iterasi(x, v, s2, w, q):
    """Satu iterasi FGMM 1-D. Mengembalikan semua nilai antara agar bisa dicetak."""
    n, K = len(x), len(v)
    konst = 0.5 * math.log(2 * math.pi)
    kuadrat = [[(x[i] - v[j]) ** 2 / (2 * s2[j]) for j in range(K)] for i in range(n)]
    d = [[konst + 0.5 * math.log(s2[j]) + kuadrat[i][j] - math.log(w[j]) for j in range(K)]
         for i in range(n)]
    a = [[(1 + (q - 1) * d[i][j]) ** (-1.0 / (q - 1)) for j in range(K)] for i in range(n)]
    u = [[a[i][j] / sum(a[i]) for j in range(K)] for i in range(n)]
    uq = [[u[i][j] ** q for j in range(K)] for i in range(n)]
    jum_uq = [sum(uq[i][j] for i in range(n)) for j in range(K)]
    v_baru = [sum(uq[i][j] * x[i] for i in range(n)) / jum_uq[j] for j in range(K)]
    s2_baru = [sum(uq[i][j] * (x[i] - v_baru[j]) ** 2 for i in range(n)) / jum_uq[j]
               for j in range(K)]
    w_baru = [sum(u[i][j] for i in range(n)) / n for j in range(K)]
    return dict(kuadrat=kuadrat, d=d, a=a, u=u, uq=uq,
                v=v_baru, s2=s2_baru, w=w_baru)


def bagian_a():
    garis("BAGIAN A - CONTOH KECIL FGMM 1 DIMENSI (cocokkan dengan perhitungan_manual.md)")
    x = [1.0, 2.0, 3.0, 5.0, 6.0, 8.0]
    v = [2.0, 7.0]       # pusat awal klaster 1 & 2
    s2 = [2.0, 2.0]      # varians awal
    w = [0.5, 0.5]       # bobot (prior) awal
    q = 1.1              # parameter Tsallis = fuzzifier (jurnal: m = q)
    n = len(x)
    print(f"Data x = {x}")
    print(f"Awal : v = {v}, sigma^2 = {s2}, w = {w}, q = {q}")
    print(f"Konstanta 1/2*ln(2*pi) = {0.5*math.log(2*math.pi):.6f};  "
          f"1/2*ln(2) = {0.5*math.log(2):.6f};  -ln(0.5) = {-math.log(0.5):.6f}")

    h = fgmm_1d_satu_iterasi(x, v, s2, w, q)
    d, a, u, uq = h["d"], h["a"], h["u"], h["uq"]
    print("\nLangkah 1-3 (iterasi ke-1): ketidakmiripan d, a = (1+(q-1)d)^(-1/(q-1)), keanggotaan u")
    print(f"{'i':>2} {'x':>4} | {'d_i1':>9} {'d_i2':>9} | {'a_i1':>11} {'a_i2':>11} | {'u_i1':>7} {'u_i2':>7}")
    for i in range(n):
        print(f"{i+1:>2} {x[i]:>4.0f} | {d[i][0]:>9.4f} {d[i][1]:>9.4f} | "
              f"{a[i][0]:>11.6g} {a[i][1]:>11.6g} | {u[i][0]:>7.4f} {u[i][1]:>7.4f}")
    print("\nLangkah 4 (iterasi ke-1): bobot u^q lalu perbarui parameter")
    print(f"{'i':>2} {'x':>4} | {'u_i1^q':>8} {'u_i2^q':>8}")
    for i in range(n):
        print(f"{i+1:>2} {x[i]:>4.0f} | {uq[i][0]:>8.4f} {uq[i][1]:>8.4f}")
    jum_uq = [sum(uq[i][j] for i in range(n)) for j in range(2)]
    jum_uqx = [sum(uq[i][j] * x[i] for i in range(n)) for j in range(2)]
    print(f"   SUM u^q        = [{jum_uq[0]:.4f}, {jum_uq[1]:.4f}]")
    print(f"   SUM u^q * x    = [{jum_uqx[0]:.4f}, {jum_uqx[1]:.4f}]")
    print(f"   v baru         = [{h['v'][0]:.4f}, {h['v'][1]:.4f}]")
    sel = [[(x[i] - h["v"][j]) ** 2 for j in range(2)] for i in range(n)]
    print(f"{'i':>2} {'x':>4} | {'(x-v1)^2':>9} {'u^q*(x-v1)^2':>13} | {'(x-v2)^2':>9} {'u^q*(x-v2)^2':>13}")
    for i in range(n):
        print(f"{i+1:>2} {x[i]:>4.0f} | {sel[i][0]:>9.4f} {uq[i][0]*sel[i][0]:>13.4f} | "
              f"{sel[i][1]:>9.4f} {uq[i][1]*sel[i][1]:>13.4f}")
    jum_sel = [sum(uq[i][j] * sel[i][j] for i in range(n)) for j in range(2)]
    jum_u = [sum(u[i][j] for i in range(n)) for j in range(2)]
    print(f"   SUM u^q*(x-v)^2 = [{jum_sel[0]:.4f}, {jum_sel[1]:.4f}]")
    print(f"   sigma^2 baru   = [{h['s2'][0]:.4f}, {h['s2'][1]:.4f}]")
    print(f"   SUM u          = [{jum_u[0]:.4f}, {jum_u[1]:.4f}]  (dibagi n = {n})")
    print(f"   w baru         = [{h['w'][0]:.4f}, {h['w'][1]:.4f}]")

    # iterasi sampai konvergen
    v_it, s2_it, w_it = h["v"], h["s2"], h["w"]
    riwayat = [(v[:], s2[:], w[:]), (v_it, s2_it, w_it)]
    for it in range(2, 101):
        h2 = fgmm_1d_satu_iterasi(x, v_it, s2_it, w_it, q)
        geser = max(abs(baru - lama) for baru, lama in zip(h2["v"], v_it))
        v_it, s2_it, w_it = h2["v"], h2["s2"], h2["w"]
        riwayat.append((v_it, s2_it, w_it))
        if geser < 1e-6:
            break
    print(f"\nKonvergen setelah {it} iterasi:")
    print(f"   v = [{v_it[0]:.4f}, {v_it[1]:.4f}],  sigma^2 = [{s2_it[0]:.4f}, {s2_it[1]:.4f}],"
          f"  w = [{w_it[0]:.4f}, {w_it[1]:.4f}]")
    h_akhir = fgmm_1d_satu_iterasi(x, v_it, s2_it, w_it, q)
    label = [argmax(baris) + 1 for baris in h_akhir["u"]]
    print(f"   Label akhir (klaster dengan u terbesar): {label}")
    return x, riwayat, q


# ------------------------------------------------------------------
# BAGIAN B : studi kasus segmentasi citra multispektral (simulasi)
# Setiap piksel = vektor 3 band (Hijau, Merah, NIR) -> disimpan sebagai list [g, r, nir]
# ------------------------------------------------------------------
NAMA_KELAS = ["Air", "Vegetasi", "Lahan terbangun"]
CMAP_KELAS = ListedColormap([WARNA[0], WARNA[5], WARNA[1]])  # biru, hijau, oranye


def buat_citra(seed=7, H=120, W=120):
    """Citra 3 band (Hijau, Merah, NIR) dengan 3 kelas tutupan lahan + noise."""
    rng = random.Random(seed)
    gt = [[2] * W for _ in range(H)]          # 2 = lahan terbangun
    for yy in range(H):
        for xx in range(W):
            veg = (((xx - 35) ** 2 / 900 + (yy - 80) ** 2 / 500) < 1) \
                or (70 < xx < 112 and 60 < yy < 110) \
                or ((math.sin(xx / 9.0) * 8 + 30) > yy and xx < 60)
            if veg:
                gt[yy][xx] = 1
            air = abs(yy - (0.45 * xx + 40)) < 7 or ((xx - 90) ** 2 + (yy - 25) ** 2) < 18 ** 2
            if air:
                gt[yy][xx] = 0
    rata = [[30, 22, 12], [38, 30, 72], [62, 66, 55]]
    kov = [[[20, 0, 0], [0, 20, 0], [0, 0, 15]],
           [[40, 10, 30], [10, 40, 20], [30, 20, 160]],
           [[90, 70, 40], [70, 90, 40], [40, 40, 70]]]
    lab = [g for baris in gt for g in baris]
    X = [None] * (H * W)
    for k in range(3):
        for i in range(H * W):
            if lab[i] == k:
                X[i] = sampel_normal_multivariat(rng, rata[k], kov[k])
    for piksel in X:                                        # noise sensor
        for c in range(3):
            piksel[c] += rng.gauss(0, 12)
    return X, gt, H, W


def akurasi_terbaik(pred, lab, K=3):
    """Akurasi dengan pemetaan label terbaik (label klaster tidak berurutan)."""
    terbaik, peta_terbaik = -1, None
    n = len(lab)
    for p in permutations(range(K)):
        acc = sum(1 for a, b in zip(pred, lab) if p[a] == b) / n
        if acc > terbaik:
            terbaik, peta_terbaik = acc, p
    return terbaik, [peta_terbaik[a] for a in pred]


def inisialisasi(X):
    """Pusat awal = piksel yang jumlah band-nya paling dekat kuantil 15%, 50%, 85%."""
    s = [sum(piksel) for piksel in X]
    awal = []
    for qq in (0.15, 0.5, 0.85):
        qv = kuantil(s, qq)
        i = min(range(len(s)), key=lambda t: abs(s[t] - qv))
        awal.append(X[i][:])
    return awal


def log_gauss(X, v, S):
    """ln N(x | v_j, S_j) untuk semua piksel & klaster (data 3 band). Hasil list [n][K]."""
    p = 3
    kolom = []
    for k in range(len(v)):
        L = cholesky(S[k])
        P = invers(S[k])                                     # Sigma^-1
        c = -sum(math.log(L[i][i]) for i in range(p)) - 0.5 * p * math.log(2 * math.pi)
        m0, m1, m2 = v[k]
        p00, p01, p02 = P[0]
        p11, p12, p22 = P[1][1], P[1][2], P[2][2]
        hasil = []
        for g, r, nir in X:
            d0, d1, d2 = g - m0, r - m1, nir - m2
            mahal = (p00 * d0 * d0 + p11 * d1 * d1 + p22 * d2 * d2
                     + 2.0 * (p01 * d0 * d1 + p02 * d0 * d2 + p12 * d1 * d2))
            hasil.append(c - 0.5 * mahal)
        kolom.append(hasil)
    return [list(baris) for baris in zip(*kolom)]


def pusat_berbobot(X, bobot):
    """v_k = SUM_i bobot_ik * x_i / SUM_i bobot_ik (bobot: list [n][K])."""
    K = len(bobot[0])
    pusat = []
    for k in range(K):
        s0 = s1 = s2 = tot = 0.0
        for (g, r, nir), b in zip(X, bobot):
            bk = b[k]
            s0 += bk * g
            s1 += bk * r
            s2 += bk * nir
            tot += bk
        pusat.append([s0 / tot, s1 / tot, s2 / tot])
    return pusat


def kov_berbobot(X, bobot, k, m, total):
    """SUM_i b_ik (x_i - m)(x_i - m)^T / total  + 1e-3 * I  (matriks 3x3)."""
    m0, m1, m2 = m
    s00 = s01 = s02 = s11 = s12 = s22 = 0.0
    for (g, r, nir), b in zip(X, bobot):
        bk = b[k]
        d0, d1, d2 = g - m0, r - m1, nir - m2
        s00 += bk * d0 * d0
        s01 += bk * d0 * d1
        s02 += bk * d0 * d2
        s11 += bk * d1 * d1
        s12 += bk * d1 * d2
        s22 += bk * d2 * d2
    return [[s00 / total + 1e-3, s01 / total, s02 / total],
            [s01 / total, s11 / total + 1e-3, s12 / total],
            [s02 / total, s12 / total, s22 / total + 1e-3]]


def fcm(X, m=2.0, iterasi=60):
    v = inisialisasi(X)
    for _ in range(iterasi):
        u = []
        for g, r, nir in X:
            inv = [((g - a) ** 2 + (r - b) ** 2 + (nir - c) ** 2 + 1e-9) ** (-1 / (m - 1))
                   for a, b, c in v]
            t = sum(inv)
            u.append([iv / t for iv in inv])
        um = [[uu ** m for uu in baris] for baris in u]
        v = pusat_berbobot(X, um)
    return [argmax(baris) for baris in u]


def gmm_em(X, iterasi=60):
    K = 3
    v = inisialisasi(X)
    C = kovarians(X)
    S = [[[c / 3 for c in baris] for baris in C] for _ in range(K)]
    w = [1 / 3] * K
    for _ in range(iterasi):
        lp = log_gauss(X, v, S)
        log_w = [math.log(wk) for wk in w]
        r = []
        for baris in lp:
            t = [baris[k] + log_w[k] for k in range(K)]
            mx = max(t)
            e = [math.exp(a - mx) for a in t]
            s = sum(e)
            r.append([a / s for a in e])
        nk = [sum(rr[k] for rr in r) for k in range(K)]
        v = pusat_berbobot(X, r)
        S = [kov_berbobot(X, r, k, v[k], nk[k]) for k in range(K)]
        w = [a / sum(nk) for a in nk]
    return [argmax(rr) for rr in r]


def hitung_tetangga(label, H, W, K=3):
    """Banyak tetangga (8-arah, tepi citra menyambung) yang berlabel k, untuk setiap piksel."""
    cnt = [[0] * K for _ in range(H * W)]
    for y in range(H):
        for x in range(W):
            c = cnt[y * W + x]
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    c[label[((y - dy) % H) * W + (x - dx) % W]] += 1
    return cnt


def fgmm_citra(X, H, W, q=1.1, b=None, iterasi=60):
    """FGMM sesuai jurnal. b=None -> prior global, b=angka -> prior spasial HMRF."""
    n, K = len(X), 3
    v = inisialisasi(X)
    C = kovarians(X)
    S = [[[c / 3 for c in baris] for baris in C] for _ in range(K)]
    w = [[1 / 3] * K for _ in range(n)]
    riwayat_v = [[vk[:] for vk in v]]
    eks = -1 / (q - 1)
    for _ in range(iterasi):
        lg = log_gauss(X, v, S)
        u = []
        for lg_i, w_i in zip(lg, w):
            # d_ij = -ln(w_ij N_ij)  ->  a_ij = (1 + (q-1) d_ij)^(-1/(q-1))
            a = [(1 + (q - 1) * (-lg_i[k] - math.log(w_i[k]))) ** eks for k in range(K)]
            t = sum(a)
            u.append([ak / t for ak in a])                   # keanggotaan fuzzy
        uq = [[uu ** q for uu in baris] for baris in u]
        jum = [sum(baris[k] for baris in uq) for k in range(K)]
        v = pusat_berbobot(X, uq)
        S = [kov_berbobot(X, uq, k, v[k], jum[k]) for k in range(K)]
        if b is None:
            rata_u = [sum(baris[k] for baris in u) / n for k in range(K)]
            w = [rata_u] * n
        else:
            label = [argmax(baris) for baris in u]
            w = []
            for c in hitung_tetangga(label, H, W, K):
                e = [math.exp(-b * (8 - ck)) for ck in c]   # U_ij = tetangga yang labelnya berbeda
                t = sum(e)
                w.append([ek / t for ek in e])
        riwayat_v.append([vk[:] for vk in v])
    return [argmax(baris) for baris in u], u, riwayat_v


def bagian_b(x_manual, riwayat_manual, q_manual):
    garis("BAGIAN B - STUDI KASUS: SEGMENTASI CITRA MULTISPEKTRAL (DATA SIMULASI)")

    # ---------- Grafik 1: contoh manual 1-D ----------
    v0, s20, w0 = riwayat_manual[0]
    vT, s2T, wT = riwayat_manual[-1]
    xs = linspace(-2, 11, 400)

    def kurva(v, s2, w):
        return [[w[j] * math.exp(-(x - v[j]) ** 2 / (2 * s2[j])) / math.sqrt(2 * math.pi * s2[j])
                 for x in xs] for j in range(2)]

    def keanggotaan(titik, v, s2, w, q):
        """u_1(x), u_2(x) untuk setiap titik (rumus FGMM)."""
        konst = 0.5 * math.log(2 * math.pi)
        hasil = []
        for x in titik:
            d = [konst + 0.5 * math.log(s2[j]) + (x - v[j]) ** 2 / (2 * s2[j]) - math.log(w[j])
                 for j in range(2)]
            a = [(1 + (q - 1) * dj) ** (-1 / (q - 1)) for dj in d]
            hasil.append([aj / sum(a) for aj in a])
        return hasil

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for j, c in enumerate(kurva(v0, s20, w0)):
        ax[0].plot(xs, c, color=WARNA[j], ls=":", lw=1.5, label=f"awal klaster {j+1}")
    for j, c in enumerate(kurva(vT, s2T, wT)):
        ax[0].plot(xs, c, color=WARNA[j], label=f"akhir klaster {j+1} (v={vT[j]:.2f})")
    ax[0].scatter(x_manual, [0] * len(x_manual), s=60, color="#191919", zorder=5,
                  edgecolor="white", linewidth=2, label="data x")
    ax[0].set_title("Contoh manual: komponen Gaussian berbobot")
    ax[0].set_xlabel("x")
    ax[0].set_ylabel("w_j N(x | v_j, sigma_j^2)")
    ax[0].legend(fontsize=8)
    u = keanggotaan(xs, vT, s2T, wT, q_manual)
    ax[1].plot(xs, [b[0] for b in u], color=WARNA[0], label="u_1(x)")
    ax[1].plot(xs, [b[1] for b in u], color=WARNA[1], label="u_2(x)")
    ux = keanggotaan(x_manual, vT, s2T, wT, q_manual)
    ax[1].scatter(x_manual, [b[0] for b in ux], s=45, color="#191919", zorder=5, edgecolor="white",
                  linewidth=1.5, label="data x (nilai u_1)")
    ax[1].set_title(f"Derajat keanggotaan fuzzy (q = {q_manual})")
    ax[1].set_xlabel("x")
    ax[1].set_ylabel("u_j(x)")
    ax[1].legend(fontsize=8)
    simpan(fig, "fgmm_01_contoh_manual.png")

    # ---------- Grafik 2: pengaruh q terhadap kefuzzy-an ----------
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, qq in enumerate([1.01, 1.1, 1.5, 2.0]):
        uu = keanggotaan(xs, [2.0, 7.0], [2.0, 2.0], [0.5, 0.5], qq)
        ax.plot(xs, [b[0] for b in uu], color=WARNA[i], label=f"q = {qq}")
    ax.set_title("Pengaruh q: makin besar q, keanggotaan makin 'lunak' (fuzzy)")
    ax.set_xlabel("x  (pusat klaster 1 = 2, klaster 2 = 7)")
    ax.set_ylabel("u_1(x)")
    ax.legend(title="parameter Tsallis", fontsize=8)
    ax.text(-1.8, 0.08, "q mendekati 1  =  mirip GMM biasa (EM)", fontsize=8, color="#666666")
    simpan(fig, "fgmm_02_pengaruh_q.png")

    # ---------- Studi kasus citra ----------
    X, gt, H, W = buat_citra()
    lab = [g for baris in gt for g in baris]
    print(f"Citra simulasi {H}x{W} piksel, 3 band (Hijau, Merah, NIR), 3 kelas: {NAMA_KELAS}")
    hasil = {}
    pred = fcm(X)
    hasil["FCM"] = akurasi_terbaik(pred, lab)
    pred = gmm_em(X)
    hasil["GMM (EM)"] = akurasi_terbaik(pred, lab)
    pred, _, _ = fgmm_citra(X, H, W, q=1.1, b=None)
    hasil["FGMM tanpa prior spasial"] = akurasi_terbaik(pred, lab)
    pred, U, riwayat_v = fgmm_citra(X, H, W, q=1.1, b=0.6)
    hasil["FGMM + HMRF (metode jurnal)"] = akurasi_terbaik(pred, lab)
    print("\nAkurasi segmentasi (dibanding ground truth):")
    for k, (acc, _) in hasil.items():
        print(f"   {k:<30s}: {acc*100:6.2f} %")

    def jadi_2d(data):
        return [data[y * W:(y + 1) * W] for y in range(H)]

    # ---------- Grafik 3: citra & peta segmentasi ----------
    semua = [nilai for piksel in X for nilai in piksel]
    mn = min(semua)
    p995 = kuantil(semua, 0.995)
    komposit = [[[min(max((X[y * W + x][c] - mn) / (p995 - mn), 0.0), 1.0) for c in (2, 1, 0)]
                 for x in range(W)] for y in range(H)]      # false color: NIR, Merah, Hijau
    fig, ax = plt.subplots(1, 5, figsize=(17, 3.9))
    ax[0].imshow(komposit)
    ax[0].set_title("Citra (false color NIR-R-G)")
    ax[1].imshow(gt, cmap=CMAP_KELAS, vmin=0, vmax=2)
    ax[1].set_title("Ground truth")
    for i, nama in enumerate(["FCM", "GMM (EM)", "FGMM + HMRF (metode jurnal)"]):
        acc, peta = hasil[nama]
        ax[i + 2].imshow(jadi_2d(peta), cmap=CMAP_KELAS, vmin=0, vmax=2)
        ax[i + 2].set_title(f"{nama.split(' (')[0] if 'jurnal' not in nama else 'FGMM+HMRF'}\nakurasi {acc*100:.1f}%")
    for a_ in ax:
        a_.set_xticks([])
        a_.set_yticks([])
        a_.grid(False)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=CMAP_KELAS(i), label=NAMA_KELAS[i]) for i in range(3)],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    simpan(fig, "fgmm_03_hasil_segmentasi.png", CATATAN_SIMULASI)

    # ---------- Grafik 4: bar akurasi ----------
    fig, ax = plt.subplots(figsize=(8, 3.6))
    nama = list(hasil.keys())
    nilai = [hasil[k][0] * 100 for k in nama]
    warna = ["#c2c2c2", "#c2c2c2", "#c2c2c2", WARNA[0]]
    bar = ax.barh(nama, nilai, color=warna, height=0.6)
    for b_, val in zip(bar, nilai):
        ax.text(val + 0.3, b_.get_y() + b_.get_height() / 2, f"{val:.1f}%", va="center", fontsize=9)
    ax.set_xlim(40, 103)
    ax.invert_yaxis()
    ax.set_xlabel("Akurasi piksel (%)")
    ax.set_title("FGMM + prior spasial (HMRF) paling tahan noise")
    ax.grid(axis="y", visible=False)
    simpan(fig, "fgmm_04_perbandingan_akurasi.png", CATATAN_SIMULASI)

    # ---------- Grafik 5: peta keanggotaan fuzzy ----------
    # urutkan kolom U agar sesuai kelas ground truth
    pemetaan = {}
    pred_mentah = [argmax(baris) for baris in U]
    for k in range(3):
        hitung = [0, 0, 0]
        for pk, lk in zip(pred_mentah, lab):
            if pk == k:
                hitung[lk] += 1
        pemetaan[k] = argmax(hitung)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    for k in range(3):
        kelas = pemetaan[k]
        im = ax[kelas].imshow(jadi_2d([baris[k] for baris in U]), cmap="Blues", vmin=0, vmax=1)
        ax[kelas].set_title(f"Keanggotaan u: {NAMA_KELAS[kelas]}")
        ax[kelas].set_xticks([])
        ax[kelas].set_yticks([])
        ax[kelas].grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="derajat keanggotaan 0..1")
    simpan(fig, "fgmm_05_peta_keanggotaan.png", CATATAN_SIMULASI)

    # ---------- Grafik 6: konvergensi pusat klaster ----------
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    perubahan = [max(abs(a - b) for vb, vl in zip(baru, lama) for a, b in zip(vb, vl))
                 for lama, baru in zip(riwayat_v[:-1], riwayat_v[1:])]
    ax.semilogy(range(1, len(perubahan) + 1), perubahan, color=WARNA[0], marker="o", ms=3)
    ax.set_xlabel("Iterasi")
    ax.set_ylabel("perubahan maks. pusat klaster (log)")
    ax.set_title("Konvergensi FGMM + HMRF: pusat klaster cepat stabil")
    simpan(fig, "fgmm_06_konvergensi.png", CATATAN_SIMULASI)

    print("\nKesimpulan: FGMM memodelkan tiap kelas sebagai Gaussian (punya kovarians sendiri),")
    print("keanggotaan bersifat fuzzy (dikendalikan q), dan prior HMRF membuat label piksel")
    print("konsisten dengan tetangganya -> segmentasi citra yang ber-noise jauh lebih rapi.")


def main():
    x, riwayat, q = bagian_a()
    bagian_b(x, riwayat, q)


if __name__ == "__main__":
    main()
    if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template"):
        plt.show()
