# -*- coding: utf-8 -*-
"""
=====================================================================
 UAS MATEMATIKA INFORMATIKA II
 02. GAUSSIAN MIXTURE MODEL (GMM) + ALGORITMA EM
---------------------------------------------------------------------
 Jurnal : Raditya, M. H., Indwiarti, & Rohmawati, A. A. (2022).
          House Prices Segmentation Using Gaussian Mixture Model-Based
          Clustering. Jurnal RESTI (Rekayasa Sistem dan Teknologi
          Informasi), 6(5), 866-871.
 Link   : https://jurnal.iaii.or.id/index.php/RESTI/article/view/4459
 DOI    : https://doi.org/10.29207/resti.v6i5.4459
---------------------------------------------------------------------
 Rumus inti:
   p(x)   = SUM_k pi_k * N(x | mu_k, Sigma_k)
   E-step : gamma_ik = pi_k N(x_i|mu_k,Sigma_k) / SUM_j pi_j N(x_i|mu_j,Sigma_j)
   M-step : N_k = SUM_i gamma_ik ;  mu_k = SUM_i gamma_ik x_i / N_k
            Sigma_k = SUM_i gamma_ik (x_i-mu_k)(x_i-mu_k)^T / N_k ;  pi_k = N_k / n
   Log-likelihood : ln L = SUM_i ln( SUM_k pi_k N(x_i | mu_k, Sigma_k) )
---------------------------------------------------------------------
 BAGIAN A - contoh kecil 1 dimensi (angka SAMA dengan perhitungan_manual.md)
 BAGIAN B - studi kasus segmentasi harga rumah (data simulasi) + grafik
 Cara menjalankan : python main.py      (butuh matplotlib saja, TANPA numpy)
=====================================================================
"""
import math
import os
import random
import sys
from itertools import permutations

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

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
CATATAN_SIMULASI = "Catatan: data rumah adalah data SIMULASI untuk ilustrasi, bukan data asli jurnal."


def simpan(fig, nama, catatan=None):
    """Simpan grafik ke folder grafik/. Catatan (bila ada) ditaruh di bawah semua elemen."""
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
def linspace(a, b, n):
    h = (b - a) / (n - 1)
    return [a + i * h for i in range(n - 1)] + [float(b)]


def argmax(daftar):
    return max(range(len(daftar)), key=daftar.__getitem__)


def argsort(daftar):
    return sorted(range(len(daftar)), key=daftar.__getitem__)


def rata_rata_kolom(X):
    n = len(X)
    return [sum(b[j] for b in X) / n for j in range(len(X[0]))]


def kovarians(X):
    """Matriks kovarians sampel (pembagi n-1)."""
    n, p = len(X), len(X[0])
    m = rata_rata_kolom(X)
    return [[sum((b[i] - m[i]) * (b[j] - m[j]) for b in X) / (n - 1) for j in range(p)]
            for i in range(p)]


def sampel_normal_2d(rng, rata, kov):
    """x ~ N(rata, kov) untuk 2 dimensi: x = rata + L z, L = Cholesky(kov)."""
    l00 = math.sqrt(kov[0][0])
    l10 = kov[1][0] / l00
    l11 = math.sqrt(kov[1][1] - l10 * l10)
    z0, z1 = rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)
    return [rata[0] + l00 * z0, rata[1] + l10 * z0 + l11 * z1]


def eigen_simetris_2x2(S):
    """Nilai eigen (urut naik) & vektor eigen (kolom) matriks simetris 2x2."""
    a, b, c = S[0][0], S[0][1], S[1][1]
    tengah = (a + c) / 2
    r = math.sqrt(((a - c) / 2) ** 2 + b * b)
    l_kecil, l_besar = tengah - r, tengah + r
    if abs(b) > 1e-300:
        v_besar = [b, l_besar - a]
    else:
        v_besar = [1.0, 0.0] if a >= c else [0.0, 1.0]
    nv = math.hypot(*v_besar)
    v_besar = [v_besar[0] / nv, v_besar[1] / nv]
    v_kecil = [-v_besar[1], v_besar[0]]
    vec = [[v_kecil[0], v_besar[0]], [v_kecil[1], v_besar[1]]]
    return [l_kecil, l_besar], vec


# ------------------------------------------------------------------
# BAGIAN A : EM untuk GMM 1 dimensi
# ------------------------------------------------------------------
def normal_pdf(x, mu, s2):
    return math.exp(-(x - mu) ** 2 / (2 * s2)) / math.sqrt(2 * math.pi * s2)


def log_likelihood_1d(x, pi, mu, s2):
    return sum(math.log(sum(pi[k] * normal_pdf(xi, mu[k], s2[k]) for k in range(len(pi))))
               for xi in x)


def em_satu_iterasi_1d(x, pi, mu, s2):
    n, K = len(x), len(pi)
    N = [[normal_pdf(x[i], mu[k], s2[k]) for k in range(K)] for i in range(n)]     # n x K
    piN = [[N[i][k] * pi[k] for k in range(K)] for i in range(n)]
    gamma = [[piN[i][k] / sum(piN[i]) for k in range(K)] for i in range(n)]
    Nk = [sum(gamma[i][k] for i in range(n)) for k in range(K)]
    mu_baru = [sum(gamma[i][k] * x[i] for i in range(n)) / Nk[k] for k in range(K)]
    s2_baru = [sum(gamma[i][k] * (x[i] - mu_baru[k]) ** 2 for i in range(n)) / Nk[k] for k in range(K)]
    pi_baru = [Nk[k] / n for k in range(K)]
    return dict(N=N, piN=piN, gamma=gamma, Nk=Nk, mu=mu_baru, s2=s2_baru, pi=pi_baru)


def bagian_a():
    garis("BAGIAN A - CONTOH KECIL EM-GMM 1 DIMENSI (cocokkan dengan perhitungan_manual.md)")
    x = [2.0, 3.0, 4.0, 6.0, 7.0, 9.0]
    mu = [3.0, 7.0]
    s2 = [2.0, 2.0]
    pi = [0.5, 0.5]
    n = len(x)
    print(f"Data x = {x}")
    print(f"Awal : mu = {mu}, sigma^2 = {s2}, pi = {pi}")
    print(f"1/sqrt(2*pi*2) = {1/math.sqrt(4*math.pi):.6f}")
    LL0 = log_likelihood_1d(x, pi, mu, s2)

    h = em_satu_iterasi_1d(x, pi, mu, s2)
    N, piN, gamma = h["N"], h["piN"], h["gamma"]
    print("\nE-step (iterasi ke-1):")
    print(f"{'i':>2} {'x':>3} | {'N(x|3,2)':>9} {'N(x|7,2)':>9} | {'pi*N1':>8} {'pi*N2':>8} {'jumlah':>8} | "
          f"{'gamma1':>7} {'gamma2':>7}")
    for i in range(n):
        print(f"{i+1:>2} {x[i]:>3.0f} | {N[i][0]:>9.6f} {N[i][1]:>9.6f} | {piN[i][0]:>8.6f} "
              f"{piN[i][1]:>8.6f} {sum(piN[i]):>8.6f} | {gamma[i][0]:>7.4f} {gamma[i][1]:>7.4f}")
    print("\nM-step (iterasi ke-1):")
    sel = [[(x[i] - h["mu"][k]) ** 2 for k in range(2)] for i in range(n)]
    print(f"{'i':>2} {'x':>3} | {'g1*x':>7} {'g2*x':>7} | {'g1*(x-mu1)^2':>13} {'g2*(x-mu2)^2':>13}")
    for i in range(n):
        print(f"{i+1:>2} {x[i]:>3.0f} | {gamma[i][0]*x[i]:>7.4f} {gamma[i][1]*x[i]:>7.4f} | "
              f"{gamma[i][0]*sel[i][0]:>13.4f} {gamma[i][1]*sel[i][1]:>13.4f}")
    gx = [sum(gamma[i][k] * x[i] for i in range(n)) for k in range(2)]
    gsel = [sum(gamma[i][k] * sel[i][k] for i in range(n)) for k in range(2)]
    print(f"   N_k = SUM gamma          = [{h['Nk'][0]:.4f}, {h['Nk'][1]:.4f}]")
    print(f"   SUM gamma*x              = [{gx[0]:.4f}, {gx[1]:.4f}]")
    print(f"   mu baru                  = [{h['mu'][0]:.4f}, {h['mu'][1]:.4f}]")
    print(f"   SUM gamma*(x-mu_baru)^2  = [{gsel[0]:.4f}, {gsel[1]:.4f}]")
    print(f"   sigma^2 baru             = [{h['s2'][0]:.4f}, {h['s2'][1]:.4f}]")
    print(f"   pi baru                  = [{h['pi'][0]:.4f}, {h['pi'][1]:.4f}]")
    LL1 = log_likelihood_1d(x, h["pi"], h["mu"], h["s2"])
    p_lama = [sum(pi[k] * normal_pdf(xi, mu[k], s2[k]) for k in range(2)) for xi in x]
    p_baru = [sum(h["pi"][k] * normal_pdf(xi, h["mu"][k], h["s2"][k]) for k in range(2)) for xi in x]
    print("\nSuku log-likelihood per data:")
    print(f"{'i':>2} {'x':>3} | {'p(x) lama':>9} {'ln p lama':>9} | {'p(x) baru':>9} {'ln p baru':>9}")
    for i in range(n):
        print(f"{i+1:>2} {x[i]:>3.0f} | {p_lama[i]:>9.6f} {math.log(p_lama[i]):>9.4f} | "
              f"{p_baru[i]:>9.6f} {math.log(p_baru[i]):>9.4f}")
    print(f"\nLog-likelihood sebelum iterasi : ln L = {LL0:.4f}")
    print(f"Log-likelihood sesudah iterasi : ln L = {LL1:.4f}   (naik -> model makin cocok)")

    riwayat = [(pi, mu, s2, LL0), (h["pi"], h["mu"], h["s2"], LL1)]
    p_, m_, s_ = h["pi"], h["mu"], h["s2"]
    for it in range(2, 201):
        h2 = em_satu_iterasi_1d(x, p_, m_, s_)
        LL = log_likelihood_1d(x, h2["pi"], h2["mu"], h2["s2"])
        selisih = LL - riwayat[-1][3]
        p_, m_, s_ = h2["pi"], h2["mu"], h2["s2"]
        riwayat.append((p_, m_, s_, LL))
        if abs(selisih) < 1e-8:
            break
    print(f"\nKonvergen setelah {it} iterasi: mu = [{m_[0]:.4f}, {m_[1]:.4f}], "
          f"sigma^2 = [{s_[0]:.4f}, {s_[1]:.4f}], pi = [{p_[0]:.4f}, {p_[1]:.4f}], ln L = {LL:.4f}")
    return x, riwayat


# ------------------------------------------------------------------
# BAGIAN B : GMM multivariat (2 fitur) dari nol
# ------------------------------------------------------------------
def log_gauss_2d(X, mu, S):
    """ln N(x | mu, S) untuk setiap baris X (data 2 dimensi), memakai invers & determinan 2x2."""
    a, b, c = S[0][0], S[0][1], S[1][1]
    det = a * c - b * b
    i00, i01, i11 = c / det, -b / det, a / det
    konst = -0.5 * math.log(det) - math.log(2 * math.pi)       # (d/2) ln(2 pi) dengan d = 2
    m0, m1 = mu
    hasil = []
    for x0, x1 in X:
        d0, d1 = x0 - m0, x1 - m1
        hasil.append(konst - 0.5 * (i00 * d0 * d0 + 2.0 * i01 * d0 * d1 + i11 * d1 * d1))
    return hasil


def gmm_fit(X, K, seed=0, iterasi=300, tol=1e-6):
    rng = random.Random(seed)
    n = len(X)
    mu = [X[i][:] for i in rng.sample(range(n), K)]
    C = kovarians(X)
    S = [[baris[:] for baris in C] for _ in range(K)]
    pi = [1.0 / K] * K
    riwayat_LL = []
    for _ in range(iterasi):
        kolom = [[math.log(pi[k]) + v for v in log_gauss_2d(X, mu[k], S[k])] for k in range(K)]
        LL = 0.0
        gamma = []
        for lp in zip(*kolom):                                   # log-sum-exp (stabil)
            m = max(lp)
            e = [math.exp(v - m) for v in lp]
            s = sum(e)
            LL += m + math.log(s)
            gamma.append([v / s for v in e])                     # E-step
        riwayat_LL.append(LL)
        Nk = [sum(g[k] for g in gamma) for k in range(K)]        # M-step
        mu, S = [], []
        for k in range(K):
            m0 = sum(g[k] * x0 for g, (x0, _) in zip(gamma, X)) / Nk[k]
            m1 = sum(g[k] * x1 for g, (_, x1) in zip(gamma, X)) / Nk[k]
            s00 = s01 = s11 = 0.0
            for g, (x0, x1) in zip(gamma, X):
                d0, d1 = x0 - m0, x1 - m1
                s00 += g[k] * d0 * d0
                s01 += g[k] * d0 * d1
                s11 += g[k] * d1 * d1
            mu.append([m0, m1])
            S.append([[s00 / Nk[k] + 1e-6, s01 / Nk[k]], [s01 / Nk[k], s11 / Nk[k] + 1e-6]])
        pi = [Nk[k] / n for k in range(K)]
        if len(riwayat_LL) > 1 and abs(riwayat_LL[-1] - riwayat_LL[-2]) < tol:
            break
    return dict(mu=mu, S=S, pi=pi, gamma=gamma, LL=riwayat_LL)


def gmm_terbaik(X, K, n_coba=5):
    hasil = [gmm_fit(X, K, seed=s) for s in range(n_coba)]
    return max(hasil, key=lambda h: h["LL"][-1])


def kmeans(X, K, seed=0, iterasi=100):
    rng = random.Random(seed)
    c = [X[i][:] for i in rng.sample(range(len(X)), K)]
    for _ in range(iterasi):
        lab = [min(range(K), key=lambda k: (x0 - c[k][0]) ** 2 + (x1 - c[k][1]) ** 2) for x0, x1 in X]
        c_baru = []
        for k in range(K):
            anggota = [x for x, l in zip(X, lab) if l == k]
            if anggota:
                c_baru.append([sum(a[0] for a in anggota) / len(anggota),
                               sum(a[1] for a in anggota) / len(anggota)])
            else:
                c_baru.append(c[k][:])
        sama = all(abs(a - b) <= 1e-8 + 1e-5 * abs(b)
                   for cb, cl in zip(c_baru, c) for a, b in zip(cb, cl))
        if sama:
            break
        c = c_baru
    inersia = sum((x0 - c[l][0]) ** 2 + (x1 - c[l][1]) ** 2 for (x0, x1), l in zip(X, lab))
    return lab, c, inersia


def silhouette(X, lab):
    """Rata-rata koefisien silhouette s_i = (b_i - a_i) / max(a_i, b_i)."""
    kelas = sorted(set(lab))
    total = 0.0
    for i, (xi0, xi1) in enumerate(X):
        jumlah = {k: 0.0 for k in kelas}
        banyak = {k: 0 for k in kelas}
        for (xj0, xj1), lj in zip(X, lab):
            jumlah[lj] += math.sqrt((xi0 - xj0) ** 2 + (xi1 - xj1) ** 2)
            banyak[lj] += 1
        a = jumlah[lab[i]] / max(banyak[lab[i]] - 1, 1)
        b = min(jumlah[k] / banyak[k] for k in kelas if k != lab[i])
        total += (b - a) / max(a, b)
    return total / len(X)


def akurasi_label(pred, benar, K):
    return max(sum(1 for a, b in zip(pred, benar) if p[a] == b) / len(benar)
               for p in permutations(range(K)))


def buat_data_rumah(seed=3):
    """Data simulasi rumah di DKI Jakarta: x1 = log10(harga, juta Rp), x2 = luas bangunan (m2)."""
    rng = random.Random(seed)
    spek = [  # (n, mean[log10 harga, luas], kovarians)
        (260, [3.05, 75], [[0.020, 1.10], [1.10, 260]]),     # profil rendah ~ Rp1,1 M
        (190, [3.50, 150], [[0.025, 2.40], [2.40, 900]]),    # profil menengah ~ Rp3,2 M
        (100, [4.00, 330], [[0.030, 4.00], [4.00, 3600]]),   # profil tinggi ~ Rp10 M
    ]
    X, y = [], []
    for k, (n, m, S) in enumerate(spek):
        X += [sampel_normal_2d(rng, m, S) for _ in range(n)]
        y += [k] * n
    return X, y


def elips(ax, mu, S, warna, n_std=2.0):
    val, vec = eigen_simetris_2x2(S)
    sudut = math.degrees(math.atan2(vec[1][1], vec[0][1]))
    for ns, alpha in ((1, 0.9), (n_std, 0.5)):
        e = Ellipse(mu, 2 * ns * math.sqrt(val[1]), 2 * ns * math.sqrt(val[0]), angle=sudut,
                    fill=False, edgecolor=warna, linewidth=2, alpha=alpha)
        ax.add_patch(e)


def bagian_b(x_manual, riwayat):
    garis("BAGIAN B - STUDI KASUS: SEGMENTASI HARGA RUMAH (DATA SIMULASI)")

    # ---- Grafik 1: contoh manual ----
    xs = linspace(-1, 12, 400)
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4))
    for idx, (judul, gaya) in enumerate([(0, ":"), (-1, "-")]):
        pi, mu, s2, LL = riwayat[judul]
        total = [sum(pi[k] * normal_pdf(x, mu[k], s2[k]) for k in range(2)) for x in xs]
        ax[0].plot(xs, total, color="#191919" if idx else "#c2c2c2", ls=gaya, lw=2,
                   label=("campuran akhir" if idx else "campuran awal") + f" (ln L = {LL:.2f})")
        if idx:
            for k in range(2):
                ax[0].plot(xs, [pi[k] * normal_pdf(x, mu[k], s2[k]) for x in xs], color=WARNA[k], lw=1.6,
                           label=f"komponen {k+1}: mu={mu[k]:.2f}, sigma2={s2[k]:.2f}")
    ax[0].scatter(x_manual, [0] * len(x_manual), color="#191919", s=50, zorder=5,
                  edgecolor="white", linewidth=1.5)
    ax[0].set_title("Contoh manual: campuran 2 Gaussian")
    ax[0].set_xlabel("x")
    ax[0].set_ylabel("p(x)")
    ax[0].legend(fontsize=8)
    LLs = [r[3] for r in riwayat]
    ax[1].plot(range(len(LLs)), LLs, marker="o", ms=4, color=WARNA[0])
    ax[1].set_title("Log-likelihood naik setiap iterasi EM")
    ax[1].set_xlabel("iterasi")
    ax[1].set_ylabel("ln L")
    simpan(fig, "gmm_01_contoh_manual.png")

    # ---- Data simulasi ----
    X, y = buat_data_rumah()
    n = len(X)
    mu_s = rata_rata_kolom(X)
    sd_s = [math.sqrt(sum((b[j] - mu_s[j]) ** 2 for b in X) / n) for j in range(2)]
    Z = [[(b[j] - mu_s[j]) / sd_s[j] for j in range(2)] for b in X]   # standarisasi agar skala setara
    print(f"Jumlah rumah: {len(X)} | fitur: log10(harga juta Rp) dan luas bangunan (m2)")

    # ---- Pemilihan jumlah klaster dengan BIC ----
    Ks = range(1, 7)
    bic = []
    model = {}
    for K in Ks:
        h = gmm_terbaik(Z, K)
        model[K] = h
        p = K * (1 + 2 + 3) - 1               # parameter: mean(2)+kov(3)+bobot per komponen, dikurangi 1
        bic.append(-2 * h["LL"][-1] + p * math.log(len(Z)))
    K_opt = list(Ks)[min(range(len(bic)), key=bic.__getitem__)]
    print("BIC per jumlah klaster:", ", ".join(f"K={k}: {b:.1f}" for k, b in zip(Ks, bic)))
    print(f"-> jumlah klaster terbaik (BIC terkecil) = {K_opt}")

    g = model[3]                              # hasil gmm_terbaik(Z, 3) (sama persis, tidak dihitung ulang)
    lab_mentah = [argmax(gm) for gm in g["gamma"]]
    # urutkan klaster berdasarkan harga rata-rata: 0 = rendah, 1 = menengah, 2 = tinggi
    urut = argsort([m[0] for m in g["mu"]])
    peta = [0] * 3
    for i, k in enumerate(urut):
        peta[k] = i
    lab_gmm = [peta[l] for l in lab_mentah]
    gamma = [[gm[k] for k in urut] for gm in g["gamma"]]
    mu_asli = [[g["mu"][k][j] * sd_s[j] + mu_s[j] for j in range(2)] for k in urut]
    S_asli = [[[g["S"][k][i][j] * sd_s[i] * sd_s[j] for j in range(2)] for i in range(2)] for k in urut]
    lab_km, c_km, _ = kmeans(Z, 3, seed=1)
    urut_km = argsort([c[0] for c in c_km])          # warna mengikuti segmen (urut harga)
    peta_km = [0] * 3
    for i, k in enumerate(urut_km):
        peta_km[k] = i
    lab_km = [peta_km[l] for l in lab_km]
    sil_gmm = silhouette(Z, lab_gmm)
    sil_km = silhouette(Z, lab_km)
    acc_gmm = akurasi_label(lab_gmm, y, 3)
    acc_km = akurasi_label(lab_km, y, 3)
    nama_seg = ["Profil rendah", "Profil menengah", "Profil tinggi"]
    pi_urut = [g["pi"][k] for k in urut]
    print("\nHasil GMM (3 klaster):")
    for k in range(3):
        print(f"   {nama_seg[k]:<16}: n = {lab_gmm.count(k):3d}, harga rata-rata ~ Rp "
              f"{10**mu_asli[k][0]/1000:.2f} M, luas ~ {mu_asli[k][1]:.0f} m2, bobot pi = {pi_urut[k]:.3f}")
    print(f"   Silhouette GMM   = {sil_gmm:.4f} (jurnal melaporkan 0,60866 pada data aslinya)")
    print(f"   Silhouette K-Means = {sil_km:.4f}")
    print(f"   Kecocokan dengan segmen sebenarnya: GMM {acc_gmm*100:.1f}% | K-Means {acc_km*100:.1f}%")
    pmax = [max(gm) for gm in gamma]
    ragu = sum(1 for p in pmax if p < 0.8)
    print(f"   Rumah dengan keanggotaan 'ragu' (prob. maks < 0,8): {ragu} rumah -> diberi info probabilitas")

    # ---- Grafik 2: hasil segmentasi + elips kovarians ----
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for k in range(3):
        idx = [i for i in range(n) if lab_gmm[i] == k]
        ax.scatter([X[i][1] for i in idx], [X[i][0] for i in idx], s=14, color=WARNA[k], alpha=0.7,
                   label=nama_seg[k], edgecolor="white", linewidth=0.4)
        S_balik = [[S_asli[k][1][1], S_asli[k][1][0]], [S_asli[k][0][1], S_asli[k][0][0]]]
        elips(ax, (mu_asli[k][1], mu_asli[k][0]), S_balik, WARNA[k])
    ax.set_xlabel("Luas bangunan (m2)")
    ax.set_ylabel("log10 harga (juta Rp)")
    yt = [3, 3.5, 4, 4.5]
    ax.set_yticks(yt)
    ax.set_yticklabels([f"{t}\n(Rp {10**t/1000:.1f} M)" for t in yt])
    ax.set_title("Segmentasi harga rumah dengan GMM (elips = 1 dan 2 simpangan baku)")
    ax.legend(loc="lower right")
    simpan(fig, "gmm_02_segmentasi_rumah.png", CATATAN_SIMULASI)

    # ---- Grafik 3: K-Means vs GMM ----
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for a_, lab, judul in ((ax[0], lab_km, f"K-Means (cocok {acc_km*100:.1f}%)"),
                           (ax[1], lab_gmm, f"GMM (cocok {acc_gmm*100:.1f}%)")):
        for k in range(3):
            idx = [i for i in range(n) if lab[i] == k]
            a_.scatter([X[i][1] for i in idx], [X[i][0] for i in idx], s=12, color=WARNA[k], alpha=0.7,
                       edgecolor="white", linewidth=0.3)
        a_.set_title(judul)
        a_.set_xlabel("Luas bangunan (m2)")
    ax[0].set_ylabel("log10 harga (juta Rp)")
    simpan(fig, "gmm_03_kmeans_vs_gmm.png", CATATAN_SIMULASI)

    # ---- Grafik 4: BIC ----
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(list(Ks), bic, marker="o", color=WARNA[0])
    ax.scatter([K_opt], [min(bic)], s=120, facecolor="none", edgecolor=WARNA[7], linewidth=2, zorder=5)
    ax.annotate(f"terkecil di K = {K_opt}", (K_opt, min(bic)), xytext=(10, 18),
                textcoords="offset points", fontsize=9)
    ax.set_xlabel("Jumlah klaster K")
    ax.set_ylabel("BIC = -2 ln L + p ln n")
    ax.set_title("Memilih jumlah segmen dengan BIC (berbasis log-likelihood)")
    simpan(fig, "gmm_04_bic.png", CATATAN_SIMULASI)

    # ---- Grafik 5: log-likelihood EM studi kasus ----
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(range(1, len(g["LL"]) + 1), g["LL"], color=WARNA[0])
    ax.set_xlabel("iterasi EM")
    ax.set_ylabel("ln L")
    ax.set_title("EM memaksimalkan log-likelihood (selalu naik)")
    simpan(fig, "gmm_05_loglikelihood.png", CATATAN_SIMULASI)

    # ---- Grafik 6: probabilitas keanggotaan ----
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(pmax, bins=25, color=WARNA[0], edgecolor="white")
    ax.axvline(0.8, color=WARNA[7], lw=1.5)
    ax.text(0.79, ax.get_ylim()[1] * 0.9, f"{ragu} rumah 'ragu' (< 0,8)", ha="right", fontsize=9)
    ax.set_xlabel("probabilitas segmen terbesar (gamma maks)")
    ax.set_ylabel("jumlah rumah")
    ax.set_title("GMM memberi probabilitas, bukan sekadar label")
    simpan(fig, "gmm_06_probabilitas_keanggotaan.png", CATATAN_SIMULASI)

    print("\nKesimpulan: GMM cocok untuk segmentasi harga rumah karena tiap segmen boleh punya")
    print("sebaran berbentuk elips (kovarians berbeda) dan setiap rumah mendapat probabilitas")
    print("masuk tiap segmen. EM menjamin log-likelihood naik di setiap iterasi.")


def main():
    x, riwayat = bagian_a()
    bagian_b(x, riwayat)


if __name__ == "__main__":
    main()
    if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template"):
        plt.show()
