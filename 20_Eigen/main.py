# -*- coding: utf-8 -*-
"""
=====================================================================
 UAS MATEMATIKA INFORMATIKA II
 20. EIGEN  (nilai & vektor eigen pada AHP untuk seleksi beasiswa)
---------------------------------------------------------------------
 Jurnal : Iflakhah, N., & Hafiyusholeh, M. (2021). Analytical Hierarchy
          Process (AHP) dalam Menentukan Penerima Beasiswa Bidikmisi.
          AXIOM: Jurnal Pendidikan dan Matematika, 10(1), 82-93.
 Link   : https://jurnal.uinsu.ac.id/index.php/axiom/article/view/8837
 DOI    : https://doi.org/10.30821/axiom.v10i1.8837
---------------------------------------------------------------------
 Rumus:
   Matriks perbandingan berpasangan A (a_ji = 1/a_ij). Bobot kriteria w adalah
   vektor eigen utama:  A w = lambda_max w
   Pendekatan manual (dipakai jurnal): normalisasi kolom lalu rata-rata baris
   lambda_max = rata-rata (A w)_i / w_i
   CI = (lambda_max - n)/(n - 1),  CR = CI / RI   (konsisten jika CR <= 0,1)
   RI: n = 3 -> 0,58 ; n = 4 -> 0,90
   Persamaan karakteristik: det(A - lambda I) = 0
   Metode pangkat (power method): w(k+1) = A w(k) / jumlah(A w(k))
---------------------------------------------------------------------
 BAGIAN A - matriks 3x3 (angka SAMA dengan perhitungan_manual.md)
 BAGIAN B - matriks 4x4 kriteria beasiswa dari jurnal + 39 pendaftar simulasi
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
RI = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41}
A3 = [[1, 3, 5], [1 / 3, 1, 2], [1 / 5, 1 / 2, 1]]
KRITERIA = ["Pekerjaan orang tua", "Rumah tinggal", "Ekonomi", "Pendidikan"]
A_JURNAL = [[1, 0.3684, 0.2370, 0.5507],
            [2.7144, 1, 0.5, 1.8171],
            [4.2172, 2, 1, 1.9574],
            [1.8171, 0.5501, 0.5107, 1]]
BOBOT_JURNAL = [0.1014, 0.2743, 0.4389, 0.1854]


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
def kali_matriks_vektor(A, w):
    return [sum(a * b for a, b in zip(baris, w)) for baris in A]


def _bagian_angka(x):
    """Pisahkan angka menjadi (bagian bulat, bagian desimal) dengan digit seperlunya."""
    s = repr(float(x))
    if "e" in s or len(s.split(".")[1]) > 8:
        s = f"{x:.8f}".rstrip("0")
    if s.endswith(".0"):
        s = s[:-1]
    return s.split(".")


def format_larik(v):
    """Tulis vektor seperti [0.648329 0.229651 0.12202 ] (titik desimal sejajar)."""
    teks = [_bagian_angka(x) for x in v]
    kiri = max(len(a) for a, _ in teks)
    kanan = max(len(b) for _, b in teks)
    return "[" + " ".join(a.rjust(kiri) + "." + b.ljust(kanan) for a, b in teks) + "]"


def format_kompleks(v):
    """Tulis vektor bilangan kompleks seperti [-0.0018-0.1053j -0.0018+0.1053j]."""
    re = [_bagian_angka(z.real) for z in v]
    im = [_bagian_angka(abs(z.imag)) for z in v]
    kr, kr2 = max(len(a) for a, _ in re), max(len(b) for _, b in re)
    ki, ki2 = max(len(a) for a, _ in im), max(len(b) for _, b in im)
    isi = []
    for z, (a, b), (c, d) in zip(v, re, im):
        tanda = "-" if z.imag < 0 else "+"
        isi.append(a.rjust(kr) + "." + b.ljust(kr2) + tanda + c.rjust(ki) + "." + d.ljust(ki2) + "j")
    return "[" + " ".join(isi) + "]"


def akar_kubik_depresi(c):
    """Akar-akar x^3 - 3x + c = 0 (satu akar real, dua kompleks bila c^2/4 > 1), rumus Cardano."""
    p, q = -3.0, c
    D = q * q / 4 + p ** 3 / 27
    akar_D = math.sqrt(D)

    def cbrt(t):
        return math.copysign(abs(t) ** (1 / 3), t)
    u, v = cbrt(-q / 2 + akar_D), cbrt(-q / 2 - akar_D)
    x1 = u + v
    for _ in range(5):                                   # perhalus dengan metode Newton
        f, df = x1 ** 3 - 3 * x1 + c, 3 * x1 ** 2 - 3
        x1 -= f / df
    re = -x1 / 2                                         # dua akar lain: x^2 + x1 x + (x1^2 - 3) = 0
    im = math.sqrt(max(4 * (x1 * x1 - 3) - x1 * x1, 0.0)) / 2
    return x1, complex(re, im), complex(re, -im)


def eigen_utama(A, iterasi_maks=5000, tol=1e-15):
    """Nilai eigen terbesar & vektor eigennya (jumlah = 1) untuk matriks positif, metode pangkat."""
    n = len(A)
    w = [1.0 / n] * n
    lam = 0.0
    for _ in range(iterasi_maks):
        v = kali_matriks_vektor(A, w)
        lam = sum(v)                                     # karena jumlah w = 1, A w = lam w -> jumlah = lam
        w_baru = [x / lam for x in v]
        if max(abs(a - b) for a, b in zip(w_baru, w)) < tol:
            w = w_baru
            break
        w = w_baru
    return lam, w


def ahp_normalisasi(A):
    n = len(A)
    kol = [sum(A[i][j] for i in range(n)) for j in range(n)]
    N = [[A[i][j] / kol[j] for j in range(n)] for i in range(n)]
    w = [sum(baris) / n for baris in N]
    Aw = kali_matriks_vektor(A, w)
    lam = sum(a / b for a, b in zip(Aw, w)) / n
    CI = (lam - n) / (n - 1)
    CR = CI / RI[n] if RI[n] > 0 else 0.0
    return dict(kol=kol, N=N, w=w, Aw=Aw, lam=lam, CI=CI, CR=CR)


def power_method(A, iterasi=12):
    n = len(A)
    w = [1.0 / n] * n
    jejak = [w[:]]
    lam_jejak = []
    for _ in range(iterasi):
        v = kali_matriks_vektor(A, w)
        lam_jejak.append(sum(v))
        w = [x / sum(v) for x in v]
        jejak.append(w[:])
    return jejak, lam_jejak


# ------------------------------------------------------------------
# BAGIAN A
# ------------------------------------------------------------------
def bagian_a():
    garis("BAGIAN A - MATRIKS PERBANDINGAN 3x3 (cocokkan dengan perhitungan_manual.md)")
    A = A3
    print("A = [[1, 3, 5], [1/3, 1, 2], [1/5, 1/2, 1]]")
    h = ahp_normalisasi(A)
    print("Jumlah kolom: " + ", ".join(f"{v:.6f}" for v in h["kol"]))
    print("Matriks ternormalisasi (elemen / jumlah kolom) dan rata-rata baris = bobot w:")
    for i in range(3):
        print("   " + "  ".join(f"{v:.6f}" for v in h["N"][i]) + f"   -> w{i+1} = {h['w'][i]:.6f}")
    print("A x w:")
    for i in range(3):
        rinci = " + ".join(f"{A[i][j]:.4f}x{h['w'][j]:.6f}" for j in range(3))
        print(f"   baris {i+1}: {rinci} = {h['Aw'][i]:.6f};  (A w)/w = {h['Aw'][i] / h['w'][i]:.6f}")
    print(f"lambda_max = {h['lam']:.6f}")
    print(f"CI = ({h['lam']:.6f} - 3)/2 = {h['CI']:.6f};  CR = CI/0.58 = {h['CR']:.6f}  -> konsisten (<= 0.1)")

    print("\nPersamaan karakteristik matriks resiprokal 3x3:")
    print("   det(A - lambda I) = (1-lambda)^3 - 3(1-lambda) + a12 a23/a13 + a13/(a12 a23)")
    konst = 3 * 2 / 5 + 5 / (3 * 2)
    print(f"   = (1-lambda)^3 - 3(1-lambda) + 6/5 + 5/6 = (1-lambda)^3 - 3(1-lambda) + {konst:.6f}")
    x1, x2, x3 = akar_kubik_depresi(konst)               # x^3 - 3x + konst = 0, x = 1 - lambda
    lam_real = 1 - x1
    x = 1 - lam_real
    print(f"   akar real: lambda_max = {lam_real:.6f}  (cek: x = 1 - lambda = {x:.6f}, "
          f"x^3 - 3x + {konst:.6f} = {x**3 - 3*x + konst:.2e})")
    lam_kompleks = [1 - x2, 1 - x3]
    lam_kompleks = [complex(round(z.real, 4), round(z.imag, 4)) for z in lam_kompleks]
    print(f"   nilai eigen lain (kompleks): {format_kompleks(lam_kompleks)}")

    print("\nMetode pangkat (power method), mulai w0 = (1/3, 1/3, 1/3):")
    jejak, lam_j = power_method(A, 6)
    for k in range(1, 5):
        print(f"   iterasi {k}: A w = jumlah {lam_j[k-1]:.6f} -> w = " + ", ".join(f"{v:.6f}" for v in jejak[k]))
    jejak_p, lam_p = power_method(A, 50)
    print(f"   setelah konvergen: w = {format_larik([round(v, 6) for v in jejak_p[-1]])}, lambda = {lam_p[-1]:.6f}")
    return h, jejak_p, lam_p, lam_real, konst


# ------------------------------------------------------------------
# BAGIAN B
# ------------------------------------------------------------------
def cr_acak(n, rng, jumlah=3000):
    skala = [1 / 9, 1 / 8, 1 / 7, 1 / 6, 1 / 5, 1 / 4, 1 / 3, 1 / 2, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    hasil = []
    for _ in range(jumlah):
        A = [[1.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                v = rng.choice(skala)
                A[i][j], A[j][i] = v, 1 / v
        lam, _ = eigen_utama(A, iterasi_maks=2000, tol=1e-12)
        hasil.append((lam - n) / (n - 1) / RI[n])
    return hasil


def bagian_b(hasil_a):
    h3, jejak_p, lam_p, lam_real, konst = hasil_a
    garis("BAGIAN B - STUDI KASUS: BOBOT KRITERIA BEASISWA (MATRIKS JURNAL) + 39 PENDAFTAR SIMULASI")
    h = ahp_normalisasi(A_JURNAL)
    lam_eig, w_eig = eigen_utama(A_JURNAL)
    print(f"{'Kriteria':22s} {'normalisasi':>11s} {'vektor eigen':>12s} {'jurnal':>8s}")
    for nama, a, b, c in zip(KRITERIA, h["w"], w_eig, BOBOT_JURNAL):
        print(f"{nama:22s} {a:11.4f} {b:12.4f} {c:8.4f}")
    print(f"lambda_max (normalisasi) = {h['lam']:.4f}, lambda_max (eigen eksak) = {lam_eig:.4f}, "
          f"jurnal = 4.0323")
    print(f"CI = {h['CI']:.4f} (jurnal 0.0108), CR = {h['CR']:.4f} (jurnal 0.0119) -> konsisten")

    rng = random.Random(20)
    skor = [[min(max(rng.gauss(0.55, 0.2), 0.05), 1.0) for _ in range(4)] for _ in range(39)]  # skor 0..1
    total = [sum(s * w for s, w in zip(baris, h["w"])) for baris in skor]
    total_sama = [sum(baris) / 4 for baris in skor]
    urut = sorted(range(39), key=lambda i: -total[i])
    terpilih = set(urut[:12])
    terpilih_sama = set(sorted(range(39), key=lambda i: -total_sama[i])[:12])
    beda = len(terpilih ^ terpilih_sama) // 2
    print(f"39 pendaftar (simulasi), kuota 12: skor tertinggi {total[urut[0]]:.4f}, batas lolos "
          f"{total[urut[11]]:.4f}; jika bobot dianggap sama, {beda} dari 12 penerima berubah")
    crs = cr_acak(4, random.Random(4))
    persen_konsisten = sum(1 for c in crs if c <= 0.1) / len(crs) * 100
    print(f"Matriks 4x4 acak: {persen_konsisten:.1f}% konsisten (CR <= 0.1); matriks jurnal CR = {h['CR']:.4f}")

    # ---------------- Grafik 1: contoh manual ----------------
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    it = list(range(len(jejak_p[:9])))
    for i, nm in enumerate(["w1 (kriteria 1)", "w2 (kriteria 2)", "w3 (kriteria 3)"]):
        ax[0].plot(it, [w[i] for w in jejak_p[:9]], marker="o", color=WARNA[i], label=nm)
        ax[0].text(8.2, jejak_p[8][i], f"{jejak_p[-1][i]:.4f}", va="center", fontsize=8)
    ax[0].set_xlabel("iterasi metode pangkat")
    ax[0].set_ylabel("bobot")
    ax[0].set_xlim(-0.3, 9.2)
    ax[0].legend(fontsize=8, loc="center right", bbox_to_anchor=(0.9, 0.62))
    ax[0].set_title("w(k+1) = A·w(k) / jumlah → vektor eigen utama")
    lam = [-0.5 + 4.1 * i / 399 for i in range(400)]
    f = [(1 - l) ** 3 - 3 * (1 - l) + konst for l in lam]
    ax[1].plot(lam, f, color=WARNA[0])
    ax[1].axhline(0, color="#666666", lw=0.8)
    ax[1].scatter([lam_real], [0], color=WARNA[1], zorder=4, s=50)
    ax[1].annotate(f"λmax = {lam_real:.4f}", (lam_real, 0), xytext=(-110, 25), textcoords="offset points",
                   fontsize=9, arrowprops=dict(arrowstyle="->", color="#666666"))
    ax[1].set_xlabel("λ")
    ax[1].set_ylabel("det(A − λI)")
    ax[1].set_ylim(-6, 6)
    ax[1].set_title("Persamaan karakteristik: akar real terbesar = λmax")
    fig.tight_layout()
    simpan(fig, "eig_01_contoh_manual.png")
    plt.close(fig)

    # ---------------- Grafik 2: matriks perbandingan jurnal ----------------
    fig, ax = plt.subplots(figsize=(7.5, 5.6))
    log_A = [[math.log(v) for v in baris] for baris in A_JURNAL]
    im = ax.imshow(log_A, cmap="RdBu", vmin=-1.6, vmax=1.6)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{A_JURNAL[i][j]:.4f}", ha="center", va="center", fontsize=10,
                    color="white" if abs(log_A[i][j]) > 1.0 else "#191919")
    ax.set_xticks(range(4), KRITERIA, rotation=20, ha="right", fontsize=9)
    ax.set_yticks(range(4), KRITERIA, fontsize=9)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("ln(a_ij): biru = baris lebih penting")
    ax.set_title("Matriks perbandingan berpasangan kriteria (dari jurnal)")
    fig.tight_layout()
    simpan(fig, "eig_02_matriks_perbandingan.png")
    plt.close(fig)

    # ---------------- Grafik 3: bobot ----------------
    fig, ax = plt.subplots(figsize=(10, 4.4))
    x = list(range(4))
    urut_k = sorted(range(4), key=lambda i: -h["w"][i])
    ax.bar([v - 0.27 for v in x], [h["w"][i] for i in urut_k], width=0.26, color=WARNA[0],
           label="normalisasi (program)")
    ax.bar(x, [w_eig[i] for i in urut_k], width=0.26, color=WARNA[2], label="vektor eigen eksak (program)")
    ax.bar([v + 0.27 for v in x], [BOBOT_JURNAL[i] for i in urut_k], width=0.26, color=ABU, label="jurnal")
    for xx, i in zip(x, urut_k):
        ax.text(xx - 0.27, h["w"][i] + 0.008, f"{h['w'][i]:.4f}", ha="center", fontsize=8)
    ax.set_xticks(x, [KRITERIA[i] for i in urut_k])
    ax.set_ylabel("bobot (prioritas)")
    ax.legend(fontsize=8)
    ax.set_title(f"Bobot kriteria = vektor eigen utama (λmax = {h['lam']:.4f}, CR = {h['CR']:.4f})")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    simpan(fig, "eig_03_bobot_kriteria.png")
    plt.close(fig)

    # ---------------- Grafik 4: konsistensi ----------------
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.hist([min(max(c, 0), 2.5) for c in crs], bins=50, color=ABU,
            label="3000 matriks 4×4 acak (skala Saaty 1/9–9)")
    ax.axvline(0.1, color=WARNA[1], lw=1.5, ls="--")
    ax.text(0.12, ax.get_ylim()[1] * 0.72, "batas\nCR = 0,1", fontsize=8, color="#191919")
    ax.axvline(h["CR"], color=WARNA[0], lw=2)
    ax.annotate(f"matriks jurnal\nCR = {h['CR']:.4f}", (h["CR"], ax.get_ylim()[1] * 0.55),
                xytext=(0.45, ax.get_ylim()[1] * 0.97), fontsize=8, va="top",
                arrowprops=dict(arrowstyle="->", color="#666666"))
    ax.set_xlabel("consistency ratio CR = (λmax − n)/(n − 1)/RI   (CR > 2,5 digabung di ujung kanan)")
    ax.set_ylabel("banyak matriks")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title(f"Hanya {persen_konsisten:.1f}% matriks acak yang konsisten; penilaian jurnal konsisten")
    fig.tight_layout()
    simpan(fig, "eig_04_uji_konsistensi.png",
           "Catatan: matriks acak dibangkitkan program (SIMULASI) sebagai pembanding.")
    plt.close(fig)

    # ---------------- Grafik 5: peringkat pendaftar ----------------
    fig, ax = plt.subplots(figsize=(13, 5))
    kiri = [0.0] * 39
    kontrib = [[skor[i][c] * h["w"][c] for c in range(4)] for i in urut]
    for c in sorted(range(4), key=lambda k: -h["w"][k]):
        nilai_c = [kb[c] for kb in kontrib]
        ax.bar(range(39), nilai_c, bottom=kiri, color=WARNA[[2, 1, 0, 3][c]], width=0.8,
               label=KRITERIA[c], edgecolor="white", linewidth=0.5)
        kiri = [a + b for a, b in zip(kiri, nilai_c)]
    ax.axvline(11.5, color="#191919", lw=1, ls="--")
    ax.text(11.7, max(kiri) * 0.97, "12 penerima beasiswa ←  |  → tidak lolos", fontsize=9)
    ax.set_xticks(range(39), [f"P{i+1:02d}" for i in urut], rotation=90, fontsize=7)
    ax.set_ylabel("skor akhir = Σ bobot × skor kriteria")
    ax.legend(fontsize=8, ncol=4, loc="upper right")
    ax.set_title("Peringkat 39 pendaftar dengan bobot vektor eigen (kontribusi tiap kriteria)")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    simpan(fig, "eig_05_peringkat_pendaftar.png",
           "Catatan: skor 39 pendaftar adalah data SIMULASI; bobot kriteria dari matriks jurnal.")
    plt.close(fig)

    print("\nKesimpulan: vektor eigen utama matriks perbandingan memberi bobot tiap kriteria, dan nilai")
    print("eigen maksimum dipakai untuk menguji konsistensi penilaian, sehingga seleksi beasiswa objektif.")


def main():
    hasil = bagian_a()
    bagian_b(hasil)


if __name__ == "__main__":
    main()
    if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template"):
        plt.show()
