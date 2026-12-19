# -*- coding: utf-8 -*-
"""
=====================================================================
 UAS MATEMATIKA INFORMATIKA II
 16. TEORI MARKOV  (rantai Markov perpindahan merek platform streaming)
---------------------------------------------------------------------
 Jurnal : Permatasari, D. R., & Tarigan, A. I. (2024). Penerapan Rantai
          Markov untuk Menganalisis Perilaku Perpindahan Merek Platform
          Streaming Online. Jurnal SainTek, 1(1), 1-12.
 Link   : https://jurnal.ut.ac.id/index.php/saintek/article/view/10038
 DOI    : https://doi.org/10.33830/saintek.v1i1.10038.2024
---------------------------------------------------------------------
 Rumus:
   Matriks transisi P, P[i][j] = peluang pelanggan merek i pada periode
   berikutnya memakai merek j (setiap baris berjumlah 1).
   Pangsa pasar periode berikutnya : pi(t+1) = pi(t) x P   (vektor baris)
   Setelah n periode               : pi(n) = pi(0) x P^n
   Steady state (keseimbangan)     : pi = pi x P  dan  SUM pi = 1
     -> pi adalah vektor eigen kiri P untuk nilai eigen 1
---------------------------------------------------------------------
 BAGIAN A - contoh 3 merek (angka SAMA dengan perhitungan_manual.md)
 BAGIAN B - 8 merek, 36 periode (matriks transisi SIMULASI) + grafik
 Cara menjalankan : python main.py      (butuh matplotlib saja, TANPA numpy)
=====================================================================
"""
import math
import os
import random
import sys

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch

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
CATATAN_SIMULASI = ("Catatan: pangsa awal dan matriks transisi adalah SIMULASI (dibuat agar steady state sama "
                    "dengan hasil jurnal), bukan data survei 200 responden.")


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
    """Tulis vektor seperti [0.4375 0.3125 0.25  ]: digit seperlunya, titik desimal sejajar."""
    teks = []
    for x in v:
        s = repr(float(x))
        if "e" in s or len(s.split(".")[1]) > 8:
            s = f"{x:.8f}".rstrip("0")
        if s.endswith(".0"):
            s = s[:-1]                       # 1.0 -> "1."
        teks.append(s.split("."))
    kiri = max(len(a) for a, _ in teks)
    kanan = max(len(b) for _, b in teks)
    return "[" + " ".join(a.rjust(kiri) + "." + b.ljust(kanan) for a, b in teks) + "]"


def kali_vektor_matriks(v, M):
    """Vektor baris v dikali matriks M:  (v M)_j = SUM_i v_i M_ij."""
    return [sum(v[i] * M[i][j] for i in range(len(v))) for j in range(len(M[0]))]


def selesaikan(A, b):
    """Selesaikan A x = b dengan eliminasi Gauss + pivot parsial."""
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


def dekomposisi_qr(A):
    """A = Q R dengan Gram-Schmidt termodifikasi."""
    n = len(A)
    V = [list(kol) for kol in zip(*A)]             # kolom-kolom A
    Q, R = [], [[0.0] * n for _ in range(n)]
    for j in range(n):
        v = V[j][:]
        for i, q in enumerate(Q):
            R[i][j] = sum(a * b for a, b in zip(q, v))
            v = [a - R[i][j] * b for a, b in zip(v, q)]
        R[j][j] = math.sqrt(sum(a * a for a in v))
        Q.append([a / R[j][j] if R[j][j] > 1e-300 else 0.0 for a in v])
    return [list(b) for b in zip(*Q)], R


def nilai_eigen(A, iterasi_maks=500):
    """Nilai eigen (bagian real) matriks persegi dengan algoritma QR bergeser + deflasi."""
    H = [list(map(float, b)) for b in A]
    hasil = []
    m = len(H)
    langkah = 0
    while m > 0:
        if m == 1:
            hasil.append(H[0][0])
            break
        bawah = max(abs(H[m - 1][j]) for j in range(m - 1))
        skala = abs(H[m - 1][m - 1]) + abs(H[m - 2][m - 2]) or 1.0
        if bawah < 1e-13 * skala:                   # baris terakhir sudah segitiga -> deflasi
            hasil.append(H[m - 1][m - 1])
            m -= 1
            langkah = 0
            continue
        a, b, c, d = H[m - 2][m - 2], H[m - 2][m - 1], H[m - 1][m - 2], H[m - 1][m - 1]
        tr, det = a + d, a * d - b * c
        disk = tr * tr / 4 - det
        if m == 2 or langkah >= iterasi_maks:       # blok 2x2 terakhir: pakai rumus kuadrat
            akar = math.sqrt(max(disk, 0.0))
            hasil += [tr / 2 + akar, tr / 2 - akar]
            m -= 2
            langkah = 0
            continue
        if disk >= 0:                               # geser Wilkinson: akar 2x2 terdekat ke d
            r1, r2 = tr / 2 + math.sqrt(disk), tr / 2 - math.sqrt(disk)
            mu = r1 if abs(r1 - d) < abs(r2 - d) else r2
        else:
            mu = d
        sub = [[H[i][j] - (mu if i == j else 0.0) for j in range(m)] for i in range(m)]
        Q, R = dekomposisi_qr(sub)
        RQ = [[sum(R[i][k] * Q[k][j] for k in range(m)) for j in range(m)] for i in range(m)]
        for i in range(m):
            for j in range(m):
                H[i][j] = RQ[i][j] + (mu if i == j else 0.0)
        langkah += 1
    return hasil


def steady_state(P):
    """Selesaikan pi (P - I) = 0 dengan syarat SUM pi = 1 (ganti satu persamaan)."""
    n = len(P)
    A = [[P[j][i] - (1.0 if i == j else 0.0) for j in range(n)] for i in range(n)]   # (P - I)^T
    A[-1] = [1.0] * n
    b = [0.0] * n
    b[-1] = 1.0
    x = selesaikan(A, b)
    return [0.0 if abs(v) < 1e-12 else v for v in x]           # buang -0.0 akibat pembulatan


def steady_state_eigen(P, iterasi=2000):
    """Vektor eigen kiri untuk nilai eigen 1 dengan metode pangkat (power method): v <- v P."""
    n = len(P)
    v = [1.0 / n] * n
    for _ in range(iterasi):
        v_baru = kali_vektor_matriks(v, P)
        s = sum(v_baru)
        v_baru = [x / s for x in v_baru]
        if max(abs(a - b) for a, b in zip(v_baru, v)) < 1e-16:
            v = v_baru
            break
        v = v_baru
    v = [0.0 if abs(x) < 1e-12 else x for x in v]
    return v, nilai_eigen(P)


# ------------------------------------------------------------------
# BAGIAN A
# ------------------------------------------------------------------
MEREK_A = ["Netflix", "Disney+", "Lainnya"]
P_A = [[0.8, 0.1, 0.1],
       [0.2, 0.7, 0.1],
       [0.1, 0.2, 0.7]]
PI0_A = [0.4, 0.3, 0.3]


def bagian_a():
    garis("BAGIAN A - RANTAI MARKOV 3 MEREK (cocokkan dengan perhitungan_manual.md)")
    print("Matriks transisi P (baris = merek sekarang, kolom = merek periode berikutnya):")
    for nama, baris in zip(MEREK_A, P_A):
        print(f"   {nama:8s} " + "  ".join(f"{v:.1f}" for v in baris) + f"   (jumlah {sum(baris):.1f})")
    print(f"Pangsa awal pi(0) = {format_larik(PI0_A)}")
    pi = PI0_A[:]
    riwayat = [pi]
    for t in range(1, 4):
        baru = kali_vektor_matriks(pi, P_A)
        rinci = []
        for j in range(3):
            rinci.append(" + ".join(f"{pi[i]:.4f}x{P_A[i][j]:.1f}" for i in range(3)) + f" = {baru[j]:.4f}")
        print(f"pi({t}):")
        for nama, r in zip(MEREK_A, rinci):
            print(f"   {nama:8s}: {r}")
        pi = baru
        riwayat.append(pi)
    ss = steady_state(P_A)
    ss_e, nilai = steady_state_eigen(P_A)
    print("\nSteady state dari persamaan pi = pi P dan pi1 + pi2 + pi3 = 1:")
    print("   (i)  pi1 = 0.8 pi1 + 0.2 pi2 + 0.1 pi3  ->  2 pi1 = 2 pi2 + pi3")
    print("   (ii) pi2 = 0.1 pi1 + 0.7 pi2 + 0.2 pi3  ->  3 pi2 = pi1 + 2 pi3")
    print("   hasil: pi1 = 7/16, pi2 = 5/16, pi3 = 4/16")
    print(f"   = {ss[0]:.4f}, {ss[1]:.4f}, {ss[2]:.4f}")
    nilai_urut = [round(v, 4) for v in sorted(nilai, reverse=True)]
    print(f"Cek metode eigen: nilai eigen P = {format_larik(nilai_urut)}, vektor eigen kiri (lambda=1) "
          f"dinormalisasi = {format_larik([round(v, 4) for v in ss_e])}")
    print(f"Cek: pi x P = {format_larik([round(v, 4) for v in kali_vektor_matriks(ss, P_A)])} (sama dengan pi)")
    pi = PI0_A[:]
    for t in range(1, 60):
        pi = kali_vektor_matriks(pi, P_A)
        if [round(v, 4) for v in pi] == [round(v, 4) for v in ss]:
            print(f"pi(t) dibulatkan 4 desimal sama dengan steady state mulai periode t = {t}")
            break
    return riwayat, ss


# ------------------------------------------------------------------
# BAGIAN B
# ------------------------------------------------------------------
MEREK = ["Netflix", "Disney+ Hotstar", "HBO GO", "Prime Video", "VIU", "WeTV", "Bioskop Online", "Lainnya"]
SS_JURNAL = [0.266, 0.090, 0.000, 0.134, 0.072, 0.061, 0.110, 0.267]
PI0 = [0.30, 0.15, 0.05, 0.12, 0.10, 0.08, 0.06, 0.14]          # simulasi
BETA = [0.14, 0.30, 0.50, 0.20, 0.25, 0.30, 0.18, 0.14]         # peluang pindah tiap periode


def matriks_transisi():
    """P[i,j] = (1 - beta_i) [i = j] + beta_i q_j, dengan q_j ~ s_j beta_j -> steady state = s."""
    sb = [s * b for s, b in zip(SS_JURNAL, BETA)]
    q = [v / sum(sb) for v in sb]
    n = len(BETA)
    return [[(1 - BETA[i] if i == j else 0.0) + BETA[i] * q[j] for j in range(n)] for i in range(n)]


def gambar_diagram(ax, P, nama, warna):
    pos = {0: (0.0, 1.0), 1: (-1.0, -0.6), 2: (1.0, -0.6)}
    r = 0.33
    for i, (x, y) in pos.items():
        ax.add_patch(Circle((x, y), r, fc="white", ec=warna[i], lw=2, zorder=3))
        ax.text(x, y, nama[i], ha="center", va="center", fontsize=9, fontweight="bold", zorder=4)
        panjang = math.hypot(x, y) + 1e-9
        arah = (x / panjang, y / panjang)
        lx, ly = x + arah[0] * (r + 0.28), y + arah[1] * (r + 0.28)
        ax.add_patch(FancyArrowPatch((x + arah[0] * r * 0.6 - arah[1] * 0.2, y + arah[1] * r * 0.6 + arah[0] * 0.2),
                                     (x + arah[0] * r * 0.6 + arah[1] * 0.2, y + arah[1] * r * 0.6 - arah[0] * 0.2),
                                     connectionstyle="arc3,rad=-1.8", arrowstyle="-|>", mutation_scale=10,
                                     color=warna[i], lw=1.2, zorder=2))
        ax.text(lx + arah[0] * 0.12, ly + arah[1] * 0.12, f"{P[i][i]:.1f}", ha="center", va="center",
                fontsize=9, color="#191919")
    for i in range(3):
        for j in range(3):
            if i == j:
                continue
            (x1, y1), (x2, y2) = pos[i], pos[j]
            d = math.hypot(x2 - x1, y2 - y1)
            ux, uy = (x2 - x1) / d, (y2 - y1) / d
            a = FancyArrowPatch((x1 + ux * r, y1 + uy * r), (x2 - ux * r, y2 - uy * r),
                                connectionstyle="arc3,rad=0.18", arrowstyle="-|>", mutation_scale=12,
                                color=warna[i], lw=1.2, zorder=2)
            ax.add_patch(a)
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            nx, ny = uy, -ux
            ax.text(mx + nx * 0.2, my + ny * 0.2, f"{P[i][j]:.1f}", ha="center", va="center", fontsize=9,
                    color="#191919", bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none"))
    ax.set_xlim(-1.9, 1.9)
    ax.set_ylim(-1.45, 1.9)
    ax.set_aspect("equal")
    ax.axis("off")


def bagian_b(riwayat_a, ss_a):
    garis("BAGIAN B - STUDI KASUS: 8 PLATFORM STREAMING, 36 PERIODE (DATA SIMULASI)")
    P = matriks_transisi()
    print("Matriks transisi (simulasi), baris = merek sekarang:")
    print("   " + " ".join(f"{m[:7]:>8s}" for m in MEREK))
    for nama, baris in zip(MEREK, P):
        print(f"   " + " ".join(f"{v:8.4f}" for v in baris) + f"   <- {nama} (jumlah {sum(baris):.4f})")
    jejak = [PI0]
    pi = PI0[:]
    periode_ss = None
    for t in range(1, 37):
        pi = kali_vektor_matriks(pi, P)
        jejak.append(pi)
        if periode_ss is None and [round(v, 3) for v in pi] == [round(v, 3) for v in SS_JURNAL]:
            periode_ss = t
    ss = steady_state(P)
    ss_e, nilai = steady_state_eigen(P)
    print(f"\nSteady state (sistem persamaan): " + ", ".join(f"{m} {v*100:.1f}%" for m, v in zip(MEREK, ss)))
    print(f"Steady state (vektor eigen)     : " + ", ".join(f"{v*100:.1f}%" for v in ss_e))
    print(f"Pangsa periode 36               : " + ", ".join(f"{v*100:.1f}%" for v in jejak[-1]))
    print(f"Steady state tercapai (pangsa dibulatkan 3 desimal = steady state) pada periode {periode_ss} "
          f"(jurnal: periode 34)")
    lam = sorted((abs(v) for v in nilai), reverse=True)
    print(f"Nilai eigen terbesar kedua |lambda2| = {lam[1]:.4f} -> selisih mengecil kira-kira {lam[1]:.4f}^t")

    # ---------------- Grafik 1: contoh manual ----------------
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.1, 1.2]})
    gambar_diagram(ax[0], P_A, MEREK_A, WARNA)
    ax[0].set_title("Diagram transisi 3 merek")
    data = riwayat_a + [ss_a]
    xs = list(range(5))
    for j in range(3):
        posisi = [x + (j - 1) * 0.26 for x in xs]
        ax[1].bar(posisi, [d[j] for d in data], width=0.25, color=WARNA[j], label=MEREK_A[j])
        for xx, d in zip(posisi, data):
            ax[1].text(xx, d[j] + 0.008, f"{d[j]:.3f}", ha="center", fontsize=7.5)
    ax[1].set_xticks(xs, ["π(0)", "π(1)", "π(2)", "π(3)", "steady\nstate"])
    ax[1].set_ylabel("pangsa pasar")
    ax[1].set_ylim(0, 0.55)
    ax[1].legend(ncol=3, loc="upper left", fontsize=8)
    ax[1].set_title("π(t+1) = π(t)·P menuju (7/16, 5/16, 4/16)")
    ax[1].grid(axis="x", visible=False)
    fig.tight_layout()
    simpan(fig, "markov_01_contoh_manual.png")
    plt.close(fig)

    # ---------------- Grafik 2: matriks transisi ----------------
    fig, ax = plt.subplots(figsize=(8.5, 6.6))
    im = ax.imshow(P, cmap="Blues", vmin=0, vmax=1)
    for i in range(8):
        for j in range(8):
            ax.text(j, i, f"{P[i][j]:.3f}", ha="center", va="center", fontsize=8,
                    color="white" if P[i][j] > 0.55 else "#191919")
    ax.set_xticks(range(8), MEREK, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(8), MEREK, fontsize=8)
    ax.set_xlabel("merek periode berikutnya")
    ax.set_ylabel("merek sekarang")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="peluang transisi")
    ax.set_title("Matriks transisi: diagonal = peluang tetap setia")
    fig.tight_layout()
    simpan(fig, "markov_02_matriks_transisi.png", CATATAN_SIMULASI)
    plt.close(fig)

    # ---------------- Grafik 3: pangsa pasar 36 periode ----------------
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    t = list(range(37))
    y_label = [v * 100 for v in jejak[-1]]
    urut = sorted(range(8), key=y_label.__getitem__)
    posisi = y_label[:]
    for a, b in zip(urut[:-1], urut[1:]):                 # geser label agar tidak bertumpuk
        if posisi[b] - posisi[a] < 1.3:
            posisi[b] = posisi[a] + 1.3
    for j, nama in enumerate(MEREK):
        ax.plot(t, [p[j] * 100 for p in jejak], color=WARNA[j], lw=1.8)
        ax.scatter([36.7], [posisi[j]], marker="s", s=28, color=WARNA[j], clip_on=False, zorder=4)
        ax.text(37.2, posisi[j], f"{nama} {jejak[-1][j]*100:.1f}%", fontsize=8, va="center",
                color="#191919")
    ax.axvline(periode_ss, color="#666666", lw=0.8, ls="--")
    ax.text(periode_ss - 0.4, 31, f"steady state\nperiode {periode_ss}", fontsize=8, color="#666666", ha="right")
    ax.set_xlim(0, 45)
    ax.set_xticks(range(0, 37, 4))
    ax.set_xlabel("periode")
    ax.set_ylabel("pangsa pasar (%)")
    ax.set_title("Prediksi pangsa pasar π(t) = π(0)·Pᵗ selama 36 periode")
    fig.tight_layout()
    simpan(fig, "markov_03_pangsa_pasar_36_periode.png", CATATAN_SIMULASI)
    plt.close(fig)

    # ---------------- Grafik 4: awal vs steady state ----------------
    fig, ax = plt.subplots(figsize=(11, 4.4))
    xs = list(range(8))
    ax.bar([x - 0.2 for x in xs], [v * 100 for v in PI0], width=0.38, color=ABU, label="pangsa awal (simulasi)")
    ax.bar([x + 0.2 for x in xs], [v * 100 for v in ss], width=0.38, color=WARNA[0], label="steady state program")
    ax.scatter([x + 0.2 for x in xs], [v * 100 for v in SS_JURNAL], marker="_", s=400, color=WARNA[1], lw=2.5,
               zorder=4, label="steady state jurnal")
    for xx, v in zip(xs, ss):
        ax.text(xx + 0.2, v * 100 + 0.8, f"{v*100:.1f}", ha="center", fontsize=8)
    ax.set_xticks(xs, MEREK, fontsize=9)
    ax.set_ylabel("pangsa pasar (%)")
    ax.legend(fontsize=8, loc="upper center")
    ax.set_title("Jangka panjang: Netflix & 'Lainnya' memimpin, HBO GO ditinggalkan (0%)")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    simpan(fig, "markov_04_awal_vs_steady_state.png", CATATAN_SIMULASI)
    plt.close(fig)

    # ---------------- Grafik 5: konvergensi ----------------
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    selisih = [max(abs(a - b) for a, b in zip(p, ss)) for p in jejak]
    ax[0].plot(t, selisih, marker="o", ms=3, color=WARNA[0], label="max |π(t) − π*|")
    ax[0].plot(t, [selisih[0] * lam[1] ** k for k in t], color=WARNA[1], ls="--", lw=1.5,
               label=f"{lam[1]:.2f}ᵗ (nilai eigen ke-2)")
    ax[0].axhline(0.0005, color="#999999", lw=0.8)
    ax[0].text(1, 0.0006, "0,0005 (pembulatan 3 desimal)", fontsize=8, color="#666666")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("periode")
    ax[0].set_ylabel("selisih ke steady state (log)")
    ax[0].legend(fontsize=8)
    ax[0].set_title("Selisih mengecil secara geometris")
    rng = random.Random(3)
    for k in range(6):
        g = [rng.gammavariate(1.0, 1.0) for _ in range(8)]   # Dirichlet(1,...,1) = gamma dinormalisasi
        pi = [v / sum(g) for v in g]
        jalur = [pi[0]]
        for _ in range(36):
            pi = kali_vektor_matriks(pi, P)
            jalur.append(pi[0])
        ax[1].plot(t, [v * 100 for v in jalur], color=ABU, lw=1.5, label="6 pangsa awal acak" if k == 0 else None)
    ax[1].plot(t, [p[0] * 100 for p in jejak], color=WARNA[0], lw=2, label="pangsa awal simulasi (30%)")
    ax[1].axhline(ss[0] * 100, color="#191919", lw=0.8, ls="--")
    ax[1].text(36, ss[0] * 100 + 1, f"{ss[0]*100:.1f}%", ha="right", fontsize=8)
    ax[1].set_xlabel("periode")
    ax[1].set_ylabel("pangsa Netflix (%)")
    ax[1].legend(fontsize=8)
    ax[1].set_title("Dari pangsa awal mana pun, hasil akhirnya sama")
    fig.tight_layout()
    simpan(fig, "markov_05_konvergensi.png", CATATAN_SIMULASI)
    plt.close(fig)

    print("\nKesimpulan: rantai Markov memprediksi pangsa pasar periode demi periode dan keseimbangan")
    print("jangka panjangnya (steady state), sehingga perusahaan tahu merek mana yang akan bertahan.")


def main():
    riwayat, ss = bagian_a()
    bagian_b(riwayat, ss)


if __name__ == "__main__":
    main()
    if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template"):
        plt.show()
