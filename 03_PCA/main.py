# -*- coding: utf-8 -*-
"""
=====================================================================
 UAS MATEMATIKA INFORMATIKA II
 03. PRINCIPAL COMPONENT ANALYSIS (PCA) - EIGENFACE
---------------------------------------------------------------------
 Jurnal : Pratiwi, D. E., & Harjoko, A. (2013). Implementasi Pengenalan
          Wajah Menggunakan PCA (Principal Component Analysis).
          IJEIS (Indonesian Journal of Electronics and Instrumentation
          Systems), 3(2), 175-184.
 Link   : https://journal.ugm.ac.id/ijeis/article/view/3892
 DOI    : https://doi.org/10.22146/ijeis.3892
---------------------------------------------------------------------
 Langkah PCA:
   1. rata-rata          : xbar = (1/n) SUM x_i
   2. pusatkan data      : Phi_i = x_i - xbar
   3. matriks kovarians  : C = (1/(n-1)) SUM Phi_i Phi_i^T
   4. nilai & vektor eigen: det(C - lambda I) = 0 ,  C e = lambda e
   5. proyeksi           : z_i = E_k^T Phi_i   (E_k = k vektor eigen terbesar)
   Eigenface: wajah = vektor piksel; vektor eigen kovarians = "eigenface".
---------------------------------------------------------------------
 BAGIAN A - contoh kecil 2 dimensi (angka SAMA dengan perhitungan_manual.md)
 BAGIAN B - studi kasus pengenalan wajah (wajah sintetis) + grafik
 Cara menjalankan : python main.py      (butuh matplotlib saja, TANPA numpy)
=====================================================================
"""
import math
import os
import random
import sys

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
CATATAN_SIMULASI = ("Catatan: wajah adalah gambar SINTETIS buatan program (bukan foto orang asli, "
                    "bukan data jurnal).")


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
def dot(a, b):
    """Perkalian titik dua vektor."""
    return sum(x * y for x, y in zip(a, b))


def eigen_jacobi(A, toleransi=1e-13, maks_sapuan=100):
    """Nilai & vektor eigen matriks simetris dengan metode rotasi Jacobi.
    Hasil: (nilai, V) dengan kolom ke-k dari V = vektor eigen untuk nilai[k]."""
    n = len(A)
    a = [list(map(float, baris)) for baris in A]
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    total = math.sqrt(sum(x * x for baris in a for x in baris)) or 1.0
    for _ in range(maks_sapuan):
        off = math.sqrt(sum(a[i][j] ** 2 for i in range(n) for j in range(i + 1, n)))
        if off <= toleransi * total:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = a[p][q]
                if apq == 0.0:
                    continue
                theta = (a[q][q] - a[p][p]) / (2.0 * apq)
                t = (1.0 if theta >= 0 else -1.0) / (abs(theta) + math.sqrt(theta * theta + 1.0))
                c = 1.0 / math.sqrt(t * t + 1.0)
                s = t * c
                for k in range(n):                       # A <- A J  (kolom p & q)
                    akp, akq = a[k][p], a[k][q]
                    a[k][p] = c * akp - s * akq
                    a[k][q] = s * akp + c * akq
                ap, aq = a[p], a[q]                      # A <- J^T A (baris p & q)
                a[p] = [c * x - s * y for x, y in zip(ap, aq)]
                a[q] = [s * x + c * y for x, y in zip(ap, aq)]
                for baris in V:                          # V <- V J
                    vp, vq = baris[p], baris[q]
                    baris[p] = c * vp - s * vq
                    baris[q] = s * vp + c * vq
    return [a[i][i] for i in range(n)], V


def tanda_konsisten(v):
    """Vektor eigen boleh dikali -1; agar sama dengan perhitungan manual,
    buat komponen dengan nilai mutlak terbesar bernilai positif."""
    terbesar = max(v, key=abs)
    return [x if terbesar >= 0 else -x for x in v]


# ------------------------------------------------------------------
# BAGIAN A
# ------------------------------------------------------------------
def bagian_a():
    garis("BAGIAN A - CONTOH KECIL PCA 2 DIMENSI (cocokkan dengan perhitungan_manual.md)")
    X = [[1.0, 2.0], [2.0, 3.0], [3.0, 3.0], [4.0, 5.0], [5.0, 7.0]]
    n = len(X)
    print("Data (x1, x2):", X)
    rata = [sum(b[j] for b in X) / n for j in range(2)]
    print(f"Langkah 1 - rata-rata         : ({rata[0]:.4f}, {rata[1]:.4f})")
    Phi = [[b[j] - rata[j] for j in range(2)] for b in X]
    print("Langkah 2 - data dipusatkan   :", Phi)
    C = [[sum(p[i] * p[j] for p in Phi) / (n - 1) for j in range(2)] for i in range(2)]
    print("Langkah 3 - kovarians (n-1)   :")
    print(f"             [[{C[0][0]:.4f}, {C[0][1]:.4f}],\n              [{C[1][0]:.4f}, {C[1][1]:.4f}]]")
    jejak = C[0][0] + C[1][1]
    det = C[0][0] * C[1][1] - C[0][1] * C[1][0]
    print(f"Langkah 4 - persamaan karakteristik: lambda^2 - {jejak:.4f} lambda + {det:.4f} = 0")
    diskr = jejak ** 2 - 4 * det
    l1 = (jejak + math.sqrt(diskr)) / 2
    l2 = (jejak - math.sqrt(diskr)) / 2
    print(f"             diskriminan = {jejak:.4f}^2 - 4*{det:.4f} = {diskr:.4f}, akar = {math.sqrt(diskr):.6f}")
    print(f"             lambda1 = {l1:.6f}   lambda2 = {l2:.6f}")
    # vektor eigen untuk lambda1 dari (C - lambda1 I) e = 0  ->  e ~ (c12, lambda1 - c11)
    e = [C[0][1], l1 - C[0][0]]
    panjang = math.sqrt(e[0] ** 2 + e[1] ** 2)
    e1 = tanda_konsisten([e[0] / panjang, e[1] / panjang])
    e2 = [-e1[1], e1[0]]
    print(f"             vektor eigen e1 = ({e1[0]:.6f}, {e1[1]:.6f})")
    print(f"             vektor eigen e2 = ({e2[0]:.6f}, {e2[1]:.6f})")
    Ce1 = [round(dot(C[i], e1), 6) for i in range(2)]
    l1e1 = [round(l1 * v, 6) for v in e1]
    print(f"             cek C e1 = {Ce1}  ~  lambda1 e1 = {l1e1}")
    persen = [l1 / (l1 + l2) * 100, l2 / (l1 + l2) * 100]
    print(f"Langkah 5 - variansi dijelaskan: PC1 = {persen[0]:.2f}%, PC2 = {persen[1]:.2f}%")
    z = [dot(p, e1) for p in Phi]
    print("Langkah 6 - skor PC1 tiap data  z_i = Phi_i . e1:")
    for i in range(n):
        print(f"             data {i+1}: ({Phi[i][0]:+.0f})*{e1[0]:.6f} + ({Phi[i][1]:+.0f})*{e1[1]:.6f} = {z[i]:.6f}")
    rek = [[rata[j] + z[i] * e1[j] for j in range(2)] for i in range(n)]
    print("Langkah 7 - rekonstruksi dengan 1 komponen  x_hat = rata + z*e1:")
    for i in range(n):
        print(f"             data {i+1}: ({rek[i][0]:.4f}, {rek[i][1]:.4f})   asli ({X[i][0]:.0f}, {X[i][1]:.0f})")
    rz = sum(z) / n
    var_z = sum((v - rz) ** 2 for v in z) / (n - 1)
    print(f"             variansi skor PC1 = {var_z:.6f}  (= lambda1)")
    return X, rata, [l1, l2], e1, e2, z


# ------------------------------------------------------------------
# BAGIAN B : wajah sintetis + eigenface
# ------------------------------------------------------------------
UKURAN = 32


def buat_orang(rng):
    return dict(
        fw=rng.uniform(9, 12), fh=rng.uniform(12, 15), kulit=rng.uniform(0.55, 0.85),
        mata_dx=rng.uniform(3.8, 6.0), mata_y=rng.uniform(13, 15.5), mata_r=rng.uniform(1.1, 2.0),
        alis=rng.uniform(1.5, 3.0), hidung=rng.uniform(3, 6), mulut_w=rng.uniform(3.5, 6.5),
        mulut_y=rng.uniform(22, 24.5), rambut=rng.uniform(3, 8), gelap_rambut=rng.uniform(0.05, 0.35),
        latar=rng.uniform(0.15, 0.35))


def gambar_wajah(o, rng, senyum=False):
    """Gambar wajah 32x32 (list baris), nilai piksel 0..1."""
    cx = 16 + rng.uniform(-0.8, 0.8)
    cy = 17 + rng.uniform(-0.8, 0.8)
    my_mata = cy - 17 + o["mata_y"]
    my_mulut = cy - 17 + o["mulut_y"]
    lengkung = 0.12 if senyum else 0.0
    img = []
    for yy in range(UKURAN):
        baris = []
        for xx in range(UKURAN):
            v = o["latar"]
            if ((xx - cx) / o["fw"]) ** 2 + ((yy - cy) / o["fh"]) ** 2 < 1:      # wajah
                v = o["kulit"]
                if yy < cy - o["fh"] + o["rambut"]:                               # rambut
                    v = o["gelap_rambut"]
            for s in (-1, 1):
                mx = cx + s * o["mata_dx"]
                if (xx - mx) ** 2 + (yy - my_mata) ** 2 < o["mata_r"] ** 2:     # mata
                    v = 0.1
                if abs(yy - (my_mata - o["alis"])) < 0.6 and abs(xx - mx) < 2.2:  # alis
                    v = 0.2
            if abs(xx - cx) < 0.7 and cy - 2 < yy < cy - 2 + o["hidung"]:       # hidung
                v *= 0.8
            kurva = my_mulut - lengkung * (o["mulut_w"] ** 2 - (xx - cx) ** 2) * 0.5
            if abs(yy - kurva) < 0.8 and abs(xx - cx) < o["mulut_w"]:            # mulut
                v = 0.25
            baris.append(v)
        img.append(baris)
    miring = rng.uniform(-0.25, 0.25)                    # pencahayaan miring kiri/kanan
    skala = rng.uniform(0.9, 1.1)
    for yy in range(UKURAN):
        for xx in range(UKURAN):
            cahaya = 1 + miring * (xx - 16) / 16
            nilai = img[yy][xx] * cahaya * skala + rng.gauss(0, 0.03)
            img[yy][xx] = min(max(nilai, 0.0), 1.0)
    return img


def buat_dataset(n_orang=8, per_orang=10, seed=5):
    rng = random.Random(seed)
    orang = [buat_orang(rng) for _ in range(n_orang)]
    gambar, label, senyum = [], [], []
    for p, o in enumerate(orang):
        for j in range(per_orang):
            s = j % 2 == 1
            gambar.append(gambar_wajah(o, rng, senyum=s))
            label.append(p)
            senyum.append(s)
    return gambar, label, senyum


def latih_eigenface(G):
    """G: M baris (tiap baris 1 wajah, D piksel). Trik Turk-Pentland: eigen dari A^T A (M x M)."""
    M, D = len(G), len(G[0])
    psi = [sum(g[d] for g in G) / M for d in range(D)]
    A = [[x - p for x, p in zip(g, psi)] for g in G]     # M wajah terpusat (= kolom matriks A)
    L = [[0.0] * M for _ in range(M)]                    # L = A^T A (M x M, kecil)
    for i in range(M):
        for j in range(i, M):
            L[i][j] = L[j][i] = dot(A[i], A[j])
    nilai, v = eigen_jacobi(L)
    urut = sorted(range(M), key=lambda k: nilai[k], reverse=True)
    U, lam = [], []
    for k in urut:
        if nilai[k] > 1e-10:
            koef = [v[i][k] for i in range(M)]
            u = [sum(c * a[d] for c, a in zip(koef, A)) for d in range(D)]     # eigenface = A v
            panjang = math.sqrt(dot(u, u))
            U.append([x / panjang for x in u])
            lam.append(nilai[k] / (M - 1))
    return psi, U, lam                                   # U[k] = eigenface ke-k (panjang D)


def bobot_eigen(wajah, psi, U, k):
    """Proyeksi wajah ke k eigenface pertama: w = U_k^T (wajah - psi)."""
    phi = [x - p for x, p in zip(wajah, psi)]
    return [dot(phi, U[j]) for j in range(k)]


def bagian_b(Xm, rata_m, lam_m, e1_m, e2_m, z_m):
    garis("BAGIAN B - STUDI KASUS: PENGENALAN WAJAH DENGAN EIGENFACE (WAJAH SINTETIS)")

    # ---- Grafik 1: contoh manual ----
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.scatter([b[0] for b in Xm], [b[1] for b in Xm], s=60, color=WARNA[0], zorder=5,
               edgecolor="white", linewidth=2, label="data asli")
    rek = [[rata_m[j] + z * e1_m[j] for j in range(2)] for z in z_m]
    for i in range(len(Xm)):
        ax.plot([Xm[i][0], rek[i][0]], [Xm[i][1], rek[i][1]], color="#c2c2c2", lw=1)
    ax.scatter([r[0] for r in rek], [r[1] for r in rek], s=40, color=WARNA[1], zorder=6,
               label="proyeksi ke PC1")
    t = [-3.2, 3.2]
    ax.plot([rata_m[0] + ti * e1_m[0] for ti in t], [rata_m[1] + ti * e1_m[1] for ti in t],
            color=WARNA[7], lw=1, alpha=0.6)
    for e, lam, nama, w, ha in ((e1_m, lam_m[0], "PC1", WARNA[7], "left"),
                                (e2_m, lam_m[1], "PC2", WARNA[6], "right")):
        ujung = [rata_m[j] + 2.0 * math.sqrt(lam) * e[j] for j in range(2)]   # panjang = 2 simpangan baku
        ax.annotate("", xy=ujung, xytext=rata_m, annotation_clip=False,
                    arrowprops=dict(arrowstyle="-|>", color=w, lw=2.5))
        geser = 0.15 if ha == "left" else -0.15
        ax.text(ujung[0] + geser, ujung[1], f"{nama}\n(lambda = {lam:.3f})", color="#191919",
                fontsize=9, ha=ha, va="center")
    ax.scatter(*rata_m, marker="x", s=80, color="#191919", label="rata-rata", zorder=7)
    ax.set_xlim(-0.5, 7)
    ax.set_ylim(0.5, 8.5)
    ax.set_aspect("equal")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_title("Contoh manual: sumbu PCA & proyeksi")
    ax.legend(loc="upper left", fontsize=8)
    simpan(fig, "pca_01_contoh_manual.png")

    # ---- Dataset ----
    gambar, label, senyum = buat_dataset()
    M_total, D = len(gambar), UKURAN * UKURAN
    G = [[p for baris in img for p in baris] for img in gambar]      # tiap wajah -> vektor 1024
    latih = [False] * M_total
    for p in sorted(set(label)):
        idx = [i for i in range(M_total) if label[i] == p]
        for i in idx[:6]:                                # 6 latih, 4 uji per orang
            latih[i] = True
    G_lat = [G[i] for i in range(M_total) if latih[i]]
    y_lat = [label[i] for i in range(M_total) if latih[i]]
    G_uji = [G[i] for i in range(M_total) if not latih[i]]
    y_uji = [label[i] for i in range(M_total) if not latih[i]]
    print(f"Dataset: {len(set(label))} orang x 10 gambar ({UKURAN}x{UKURAN} piksel = {D} dimensi)")
    print(f"Data latih = {len(G_lat)} gambar, data uji = {len(G_uji)} gambar (senyum & netral)")

    psi, U, lam = latih_eigenface(G_lat)
    n_komp = len(U)
    persen = [l / sum(lam) for l in lam]
    kum, s = [], 0.0
    for p in persen:
        s += p
        kum.append(s)
    k90 = next(i for i, v in enumerate(kum) if v >= 0.90) + 1
    print(f"Jumlah eigenface (komponen) tersedia: {n_komp}")
    print(f"Variansi kumulatif: 5 komp = {kum[4]*100:.1f}%, 10 komp = {kum[9]*100:.1f}%, "
          f"90% tercapai pada {k90} komponen")

    # bobot semua komponen sekali hitung; untuk k komponen cukup ambil k bobot pertama
    W_lat = [bobot_eigen(g, psi, U, n_komp) for g in G_lat]
    W_uji = [bobot_eigen(g, psi, U, n_komp) for g in G_uji]
    jarak = [[0.0] * len(G_lat) for _ in G_uji]          # jarak kuadrat, ditambah 1 komponen tiap k
    akurasi = []
    for k in range(n_komp):
        benar = 0
        for i, wu in enumerate(W_uji):
            for j, wl in enumerate(W_lat):
                jarak[i][j] += (wu[k] - wl[k]) ** 2
            terdekat = min(range(len(W_lat)), key=jarak[i].__getitem__)
            benar += y_lat[terdekat] == y_uji[i]
        akurasi.append(benar / len(G_uji))
    ks = list(range(1, n_komp + 1))
    benar = 0
    for gu, yu in zip(G_uji, y_uji):
        jp = [sum((a - b) ** 2 for a, b in zip(gu, gl)) for gl in G_lat]
        benar += y_lat[min(range(len(jp)), key=jp.__getitem__)] == yu
    acc_piksel = benar / len(G_uji)
    k_terbaik = ks[max(range(len(akurasi)), key=akurasi.__getitem__)]
    print(f"Akurasi nearest-neighbor tanpa PCA (1024 dimensi piksel): {acc_piksel*100:.2f}%")
    for k in (1, 2, 5, 10, 20):
        print(f"Akurasi eigenface dengan {k:2d} komponen: {akurasi[k-1]*100:.2f}%")
    print(f"Akurasi terbaik {max(akurasi)*100:.2f}% pada {k_terbaik} komponen "
          f"(reduksi {D} -> {k_terbaik} dimensi = {k_terbaik/D*100:.1f}% ukuran awal)")
    print("(Jurnal melaporkan tingkat keberhasilan 82,81% pada wajah asli 8 orang.)")

    def jadi_gambar(vektor):
        return [vektor[r * UKURAN:(r + 1) * UKURAN] for r in range(UKURAN)]

    # ---- Grafik 2: contoh dataset ----
    fig, ax = plt.subplots(4, 8, figsize=(12, 6.4))
    for p in range(8):
        idx = [i for i in range(M_total) if label[i] == p][:4]
        for r, i in enumerate(idx):
            ax[r, p].imshow(gambar[i], cmap="gray", vmin=0, vmax=1)
            ax[r, p].set_xticks([])
            ax[r, p].set_yticks([])
            ax[r, p].grid(False)
            if r == 0:
                ax[r, p].set_title(f"Orang {p+1}", fontsize=9)
    fig.suptitle("Contoh dataset: 8 orang, ekspresi netral & senyum, cahaya berbeda", x=0.01, ha="left",
                 fontweight="bold")
    simpan(fig, "pca_02_dataset_wajah.png", CATATAN_SIMULASI)

    # ---- Grafik 3: wajah rata-rata & eigenface ----
    fig, ax = plt.subplots(1, 8, figsize=(13, 2.2))
    ax[0].imshow(jadi_gambar(psi), cmap="gray")
    ax[0].set_title("rata-rata", fontsize=9)
    for i in range(7):
        ax[i + 1].imshow(jadi_gambar(U[i]), cmap="RdBu_r")
        ax[i + 1].set_title(f"eigenface {i+1}\n({persen[i]*100:.1f}%)", fontsize=9)
    for a_ in ax:
        a_.set_xticks([])
        a_.set_yticks([])
        a_.grid(False)
    simpan(fig, "pca_03_eigenface.png", CATATAN_SIMULASI)

    # ---- Grafik 4: variansi kumulatif ----
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.bar(range(1, len(persen) + 1), [p * 100 for p in persen], color="#c2c2c2",
           label="variansi tiap komponen")
    ax.plot(range(1, len(kum) + 1), [k * 100 for k in kum], color=WARNA[0], marker="o", ms=3,
            label="kumulatif")
    ax.axhline(90, color=WARNA[7], lw=1)
    ax.annotate(f"90% pada {k90} komponen", (k90, 90), xytext=(8, -18), textcoords="offset points",
                fontsize=9)
    ax.set_xlabel("komponen ke-")
    ax.set_ylabel("variansi dijelaskan (%)")
    ax.set_title(f"Sedikit komponen sudah merangkum sebagian besar informasi {D} piksel")
    ax.legend(loc="center right")
    simpan(fig, "pca_04_variansi_kumulatif.png", CATATAN_SIMULASI)

    # ---- Grafik 5: akurasi vs k ----
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.plot(ks, [a * 100 for a in akurasi], color=WARNA[0], marker="o", ms=3, label="eigenface (PCA)")
    ax.axhline(acc_piksel * 100, color=WARNA[1], lw=1.5, label=f"tanpa PCA ({D} dimensi)")
    ax.set_xlabel("jumlah eigenface dipakai (dimensi)")
    ax.set_ylabel("akurasi pengenalan (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Akurasi setara memakai jauh lebih sedikit dimensi")
    ax.legend(loc="lower right")
    simpan(fig, "pca_05_akurasi_vs_komponen.png", CATATAN_SIMULASI)

    # ---- Grafik 6: proyeksi 2D (3 orang pertama) ----
    W_all = [bobot_eigen(g, psi, U, 2) for g in G]
    fig, ax = plt.subplots(figsize=(6.5, 5))
    penanda = {False: "o", True: "^"}
    for p in range(3):
        for s in (False, True):
            idx = [i for i in range(M_total) if label[i] == p and senyum[i] == s]
            ax.scatter([W_all[i][0] for i in idx], [W_all[i][1] for i in idx], s=55, color=WARNA[p],
                       marker=penanda[s], edgecolor="white", linewidth=1.5,
                       label=f"Orang {p+1} ({'senyum' if s else 'netral'})")
    ax.set_xlabel("bobot eigenface 1")
    ax.set_ylabel("bobot eigenface 2")
    ax.set_title("Wajah orang yang sama berkumpul di ruang eigen")
    ax.legend(fontsize=8, ncol=2)
    simpan(fig, "pca_06_proyeksi_2d.png", CATATAN_SIMULASI)

    # ---- Grafik 7: rekonstruksi ----
    contoh = G_uji[0]
    fig, ax = plt.subplots(1, 6, figsize=(11, 2.3))
    ax[0].imshow(jadi_gambar(contoh), cmap="gray", vmin=0, vmax=1)
    ax[0].set_title("asli", fontsize=9)
    for j, k in enumerate((1, 5, 10, 20, n_komp)):
        w = bobot_eigen(contoh, psi, U, k)
        r = [psi[d] + sum(w[c] * U[c][d] for c in range(k)) for d in range(D)]   # psi + U_k w
        ax[j + 1].imshow(jadi_gambar(r), cmap="gray", vmin=0, vmax=1)
        ax[j + 1].set_title(f"{k} komponen", fontsize=9)
    for a_ in ax:
        a_.set_xticks([])
        a_.set_yticks([])
        a_.grid(False)
    simpan(fig, "pca_07_rekonstruksi.png", CATATAN_SIMULASI)

    print("\nKesimpulan: PCA memadatkan 1024 piksel menjadi beberapa bobot eigenface yang menyimpan")
    print("variansi terbesar. Pencocokan wajah menjadi cepat (vektor pendek) tetapi tetap akurat.")


def main():
    hasil = bagian_a()
    bagian_b(*hasil)


if __name__ == "__main__":
    main()
    if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template"):
        plt.show()
