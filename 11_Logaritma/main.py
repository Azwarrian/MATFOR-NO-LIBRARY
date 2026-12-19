# -*- coding: utf-8 -*-
"""
=====================================================================
 UAS MATEMATIKA INFORMATIKA II
 11. LOGARITMA  (transformasi log untuk citra digital gelap)
---------------------------------------------------------------------
 Jurnal : Adhinata, F. D., Wardhana, A. C., Rakhmadani, D. P., & Jayadi, A.
          (2020). Peningkatan Kualitas Citra pada Citra Digital Gelap.
          Jurnal E-Komtek (Elektronika-Komputer-Teknik), 4(2), 136-144.
 Link   : https://jurnal.politeknik-kebumen.ac.id/E-KOMTEK/article/view/373
 DOI    : https://doi.org/10.37339/e-komtek.v4i2.373
---------------------------------------------------------------------
 Rumus transformasi log:
     s = c x log(1 + r)            r = intensitas asal (0..255), s = hasil
     c = 255 / log(1 + 255)        agar r = 255 tetap menjadi s = 255
   Hasilnya SAMA untuk basis log apa pun (log10 atau ln), karena
     c x log_b(1+r) = 255 x log_b(1+r) / log_b(256) = 255 x ln(1+r) / ln(256)
   Kemiringan kurva: ds/dr = c / ((1 + r) x ln 10)  (untuk log10)
     -> besar saat r kecil (piksel gelap diregangkan), kecil saat r besar.
 Metode pembanding dalam jurnal: negatif, contrast stretching, bit-plane
 slicing, histogram equalization (HE).
---------------------------------------------------------------------
 BAGIAN A - citra 3x3 (angka SAMA dengan perhitungan_manual.md)
 BAGIAN B - citra gelap simulasi: log vs metode lain + grafik
 Cara menjalankan : python main.py      (butuh matplotlib saja, TANPA numpy)
=====================================================================
"""
import cmath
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
CATATAN_SIMULASI = ("Catatan: citra adalah citra SIMULASI (pemandangan buatan yang digelapkan), "
                    "bukan citra dari jurnal.")
C = 255 / math.log10(256)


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
# Fungsi bantu citra (Python murni). Citra = list baris berisi bilangan bulat 0..255.
# ------------------------------------------------------------------
def ratakan(M):
    return [v for baris in M for v in baris]


def cetak_matriks(M):
    """Cetak matriks bilangan bulat rata kanan, misalnya [[  0   5  10] ...]."""
    w = max(len(str(v)) for v in ratakan(M))
    baris = ["[" + " ".join(f"{v:>{w}}" for v in b) + "]" for b in M]
    print("[" + "\n ".join(baris) + "]")


def rata(daftar):
    return sum(daftar) / len(daftar)


def simpangan_baku(daftar):
    m = rata(daftar)
    return math.sqrt(sum((v - m) ** 2 for v in daftar) / len(daftar))


def persentil(data, p):
    s = sorted(data)
    pos = p / 100 * (len(s) - 1)
    bawah = int(math.floor(pos))
    atas = min(bawah + 1, len(s) - 1)
    return s[bawah] + (s[atas] - s[bawah]) * (pos - bawah)


def histogram(img):
    """Banyak piksel untuk setiap intensitas 0..255."""
    h = [0] * 256
    for v in ratakan(img):
        h[v] += 1
    return h


# ------------------------------------------------------------------
# Metode peningkatan citra (semua dari nol)
# ------------------------------------------------------------------
def transformasi_log(r):
    return [[int(min(max(round(C * math.log10(1 + v)), 0), 255)) for v in b] for b in r]


def negatif(r):
    return [[255 - v for v in b] for b in r]


def contrast_stretching(r):
    semua = ratakan(r)
    rmin, rmax = min(semua), max(semua)
    return [[int(round((v - rmin) / (rmax - rmin) * 255)) for v in b] for b in r]


def bit_plane(r, bit):
    return [[((v >> bit) & 1) * 255 for v in b] for b in r]


def histogram_equalization(r):
    hist = histogram(r)
    cdf, s = [], 0
    for h in hist:
        s += h
        cdf.append(s)
    cdf_min = next(c for c in cdf if c > 0)
    ukuran = len(r) * len(r[0])
    peta = [min(max(round((c - cdf_min) / (ukuran - cdf_min) * 255), 0), 255) for c in cdf]
    return [[int(peta[v]) for v in b] for b in r], peta


def entropi(img):
    n = len(img) * len(img[0])
    return -sum((h / n) * math.log2(h / n) for h in histogram(img) if h > 0)


def detail_gelap(img, ref_gelap):
    """Rata-rata beda antar piksel tetangga di daerah yang aslinya gelap (detail yang terlihat)."""
    nilai = []
    for i in range(len(img) - 1):
        for j in range(len(img[0]) - 1):
            if ref_gelap[i][j]:
                gx = abs(img[i][j + 1] - img[i][j])
                gy = abs(img[i + 1][j] - img[i][j])
                nilai.append(math.hypot(gx, gy))
    return rata(nilai)


def fft1(x):
    """FFT radix-2 rekursif (panjang 2^p)."""
    N = len(x)
    if N == 1:
        return [complex(x[0])]
    genap, ganjil = fft1(x[0::2]), fft1(x[1::2])
    out = [0j] * N
    for k in range(N // 2):
        o = cmath.exp(-2j * math.pi * k / N) * ganjil[k]
        out[k] = genap[k] + o
        out[k + N // 2] = genap[k] - o
    return out


def fft2(f):
    baris = [fft1(b) for b in f]
    kolom = [fft1(list(k)) for k in zip(*baris)]
    return [list(b) for b in zip(*kolom)]


# ------------------------------------------------------------------
# BAGIAN A
# ------------------------------------------------------------------
def bagian_a():
    garis("BAGIAN A - TRANSFORMASI LOG CITRA 3x3 (cocokkan dengan perhitungan_manual.md)")
    r = [[0, 5, 10], [20, 30, 40], [60, 80, 100]]
    print("Citra asal r:")
    cetak_matriks(r)
    print(f"\nc = 255 / log10(1 + 255) = 255 / {math.log10(256):.6f} = {C:.6f}")
    print("\n   r    1+r   log10(1+r)   s = c x log10(1+r)   dibulatkan")
    s_real = [[C * math.log10(1 + v) for v in b] for b in r]
    for v, sv in zip(ratakan(r), ratakan(s_real)):
        print(f"   {v:3d}  {v+1:4d}   {math.log10(1+v):.6f}     {sv:10.4f}          {int(round(sv)):3d}")
    s = transformasi_log(r)
    print("\nCitra hasil s:")
    cetak_matriks(s)
    print(f"\nRata-rata kecerahan: sebelum = {rata(ratakan(r)):.4f}, sesudah = {rata(ratakan(s)):.4f}")
    print(f"Beda r = 0 dan r = 5   : sebelum 5, sesudah {s[0][1] - s[0][0]}")
    print(f"Beda r = 80 dan r = 100: sebelum 20, sesudah {s[2][2] - s[2][1]}")
    for rr in (0, 50, 200):
        print(f"Kemiringan ds/dr di r = {rr:3d}: c / ((1 + r) x ln10) = {C:.6f} / ({1+rr} x "
              f"{math.log(10):.6f}) = {C / ((1 + rr) * math.log(10)):.4f}")
    c_ln = 255 / math.log(256)
    print(f"\nCek basis lain (ln): c' = 255 / ln256 = {c_ln:.6f}; s(5) = c' x ln 6 = "
          f"{c_ln * math.log(6):.4f}  (sama dengan {s_real[0][1]:.4f})")
    return r, s


# ------------------------------------------------------------------
# BAGIAN B
# ------------------------------------------------------------------
def buat_pemandangan(n=256, seed=11):
    """Pemandangan buatan terang (0..255): langit, gunung, rumah, pohon, tekstur rumput."""
    rng = random.Random(seed)
    derau = [[rng.gauss(0, 8) for _ in range(n)] for _ in range(n)]     # tekstur rumput
    img = []
    for i in range(n):
        y = i / n
        baris = []
        for j in range(n):
            x = j / n
            v = 170 + 70 * (1 - y)                                         # langit
            gunung = 0.55 - 0.18 * math.sin(5 * x) * math.exp(-((x - 0.5) ** 2) / 0.2)
            if y > gunung:
                v = 120 + 40 * math.sin(18 * x) * (y - gunung)
            if y > 0.72:                                                   # tanah
                v = 95 + 25 * math.sin(60 * x + 30 * y) + derau[i][j]
            if 0.18 < x < 0.42 and 0.56 < y < 0.80:                        # rumah
                v = 200
            if 0.44 < y < 0.56 and abs(x - 0.30) < (y - 0.44) * 1.1:       # atap
                v = 70
            if 0.27 < x < 0.33 and 0.66 < y < 0.80:                        # pintu
                v = 40
            if (0.21 < x < 0.25 or 0.36 < x < 0.40) and 0.61 < y < 0.66:   # jendela
                v = 235
            for cx, cy in [(0.68, 0.62), (0.80, 0.60), (0.90, 0.64)]:      # pohon
                if (x - cx) ** 2 + ((y - cy) * 1.3) ** 2 < 0.004:          # daun
                    v = 60 + 30 * math.sin(200 * x * y)
                if abs(x - cx) < 0.008 and cy < y < cy + 0.13:             # batang
                    v = 50
            if (x - 0.82) ** 2 + (y - 0.15) ** 2 < 0.004:                  # matahari
                v = 250
            baris.append(min(max(v, 0.0), 255.0))
        img.append(baris)
    return img


def bagian_b(r_manual, s_manual):
    garis("BAGIAN B - STUDI KASUS: CITRA DIGITAL GELAP (CITRA SIMULASI)")
    terang = buat_pemandangan()
    rng = random.Random(5)
    gelap = [[int(min(max(round(255 * (v / 255) ** 2.4 * 0.28 + rng.gauss(0, 0.8)), 0), 255)) for v in b]
             for b in terang]
    terang_u8 = [[int(round(v)) for v in b] for b in terang]
    daerah_gelap = [[v < 130 for v in b] for b in terang]               # bagian yang aslinya agak gelap

    he, peta_he = histogram_equalization(gelap)
    hasil = {
        "Citra gelap (input)": gelap,
        "Negatif": negatif(gelap),
        "Transformasi log": transformasi_log(gelap),
        "Contrast stretching": contrast_stretching(gelap),
        "Bit-plane slicing (bit 5)": bit_plane(gelap, 5),
        "Histogram equalization": he,
    }
    semua_gelap = ratakan(gelap)
    print(f"Citra gelap: min {min(semua_gelap)}, maks {max(semua_gelap)}, rata-rata {rata(semua_gelap):.2f}, "
          f"{sum(1 for v in semua_gelap if v < 50) / len(semua_gelap)*100:.1f}% piksel < 50")
    print(f"{'Metode':28s} {'rata-rata':>9s} {'kontras(sd)':>11s} {'%piksel<50':>10s} "
          f"{'entropi':>8s} {'detail gelap':>12s}")
    metrik = {}
    for nama, img in hasil.items():
        v = ratakan(img)
        m = (rata(v), simpangan_baku(v), sum(1 for p in v if p < 50) / len(v) * 100, entropi(img),
             detail_gelap(img, daerah_gelap))
        metrik[nama] = m
        print(f"{nama:28s} {m[0]:9.2f} {m[1]:11.2f} {m[2]:10.1f} {m[3]:8.3f} {m[4]:12.2f}")

    # ---------------- Grafik 1: contoh manual ----------------
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 4.0), gridspec_kw={"width_ratios": [1, 1, 1.4]})
    for a, (img, jd) in enumerate([(r_manual, "Sebelum (r)"), (s_manual, "Sesudah s = c·log10(1+r)")]):
        ax[a].imshow(img, cmap="gray", vmin=0, vmax=255)
        ax[a].grid(False)
        ax[a].set_xticks([])
        ax[a].set_yticks([])
        for i in range(3):
            for j in range(3):
                ax[a].text(j, i, str(int(img[i][j])), ha="center", va="center", fontsize=12,
                           color="white" if img[i][j] < 128 else "#191919", fontweight="bold")
        ax[a].set_title(jd)
    rr = list(range(256))
    ax[2].plot(rr, rr, color=ABU, lw=1.5, label="tanpa perubahan (s = r)")
    ax[2].plot(rr, [C * math.log10(1 + v) for v in rr], color=WARNA[0], label="s = c·log10(1 + r)")
    ax[2].scatter(ratakan(r_manual), ratakan(s_manual), color=WARNA[1], zorder=3, s=30,
                  label="9 piksel contoh")
    ax[2].set_xlabel("intensitas asal r")
    ax[2].set_ylabel("intensitas hasil s")
    ax[2].set_xlim(0, 255)
    ax[2].set_ylim(0, 260)
    ax[2].legend(loc="lower right")
    ax[2].set_title("r 0–100 (gelap) dipetakan ke 0–212")
    fig.tight_layout()
    simpan(fig, "log_01_contoh_manual.png")
    plt.close(fig)

    # ---------------- Grafik 2: kurva transformasi semua metode ----------------
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4))
    rmin, rmax = min(semua_gelap), max(semua_gelap)
    kurva = [("Negatif", [255 - v for v in rr], WARNA[4]),
             ("Transformasi log", [C * math.log10(1 + v) for v in rr], WARNA[0]),
             ("Contrast stretching", [min(max((v - rmin) / (rmax - rmin) * 255, 0), 255) for v in rr], WARNA[2]),
             ("Histogram equalization", peta_he, WARNA[1])]
    ax[0].plot(rr, rr, color=ABU, lw=1.2, label="identitas (s = r)")
    for nm, yv, c in kurva:
        ax[0].plot(rr, yv, color=c, label=nm)
    ax[0].axvspan(0, persentil(semua_gelap, 99), color="#e7e7e7", alpha=0.6, lw=0)
    ax[0].set_xlabel("intensitas asal r")
    ax[0].set_ylabel("intensitas hasil s")
    ax[0].set_xlim(0, 255)
    ax[0].set_ylim(0, 258)
    ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=8)
    ax[0].set_title("Kurva pemetaan (area abu = rentang 99% piksel citra gelap)")
    turunan = [C / ((1 + v) * math.log(10)) for v in rr]
    ax[1].plot(rr, turunan, color=WARNA[0])
    ax[1].axhline(1, color="#666666", lw=0.8, ls="--")
    ax[1].text(150, 1.15, "ds/dr = 1 (tidak berubah)", fontsize=8, color="#666666")
    ax[1].set_yscale("log")
    ax[1].set_yticks([0.2, 0.5, 1, 2, 5, 10, 20, 46])
    ax[1].set_yticklabels(["0,2", "0,5", "1", "2", "5", "10", "20", "46"])
    ax[1].minorticks_off()
    ax[1].set_xlabel("intensitas asal r")
    ax[1].set_ylabel("kemiringan ds/dr (skala log)")
    ax[1].set_title("Log meregangkan nada gelap (ds/dr > 1)\ndan memampatkan nada terang (ds/dr < 1)")
    fig.tight_layout()
    simpan(fig, "log_02_kurva_transformasi.png")
    plt.close(fig)

    # ---------------- Grafik 3: hasil citra ----------------
    fig, ax = plt.subplots(2, 4, figsize=(13, 7))
    panel = [("Referensi terang (tidak diketahui)", terang_u8)] + list(hasil.items())
    for a, (nm, img) in enumerate(panel):
        axx = ax.ravel()[a]
        axx.imshow(img, cmap="gray", vmin=0, vmax=255)
        axx.set_title(nm, fontsize=10)
        axx.set_xticks([])
        axx.set_yticks([])
        axx.grid(False)
    ax.ravel()[7].axis("off")
    ax.ravel()[7].text(0.0, 0.5, "Log & HE membuat rumah, pintu,\npohon dan tekstur rumput yang\n"
                       "tadinya hampir hitam terlihat lagi.\n\nNegatif hanya membalik warna,\n"
                       "bit-plane hanya mengambil 1 bit.", fontsize=10, va="center")
    fig.tight_layout()
    simpan(fig, "log_03_hasil_citra.png", CATATAN_SIMULASI)
    plt.close(fig)

    # ---------------- Grafik 4: histogram ----------------
    fig, ax = plt.subplots(1, 4, figsize=(13.5, 3.6), sharey=True)
    for a, (nm, c) in enumerate([("Citra gelap (input)", ABU), ("Transformasi log", WARNA[0]),
                                 ("Contrast stretching", WARNA[2]), ("Histogram equalization", WARNA[1])]):
        ukuran = len(hasil[nm]) * len(hasil[nm][0])
        h = [v / ukuran * 100 for v in histogram(hasil[nm])]
        ax[a].bar(range(256), h, width=1.0, color=c)
        ax[a].set_title(nm, fontsize=10)
        ax[a].set_xlim(0, 255)
        ax[a].set_xlabel("intensitas")
        ax[a].grid(axis="x", visible=False)
    ax[0].set_ylabel("% piksel")
    fig.suptitle("Histogram: citra gelap menumpuk di kiri; log & HE menyebarkannya ke seluruh rentang",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    simpan(fig, "log_04_histogram.png", CATATAN_SIMULASI)
    plt.close(fig)

    # ---------------- Grafik 5: metrik ----------------
    nama_m = list(hasil)
    pendek = ["Gelap\n(input)", "Negatif", "Log", "Contrast\nstretching", "Bit-plane", "HE"]
    warna_m = [ABU, WARNA[4], WARNA[0], WARNA[2], WARNA[3], WARNA[1]]
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.0))
    for a, (idx, jd, sat) in enumerate([(0, "Rata-rata kecerahan", ""),
                                        (2, "Piksel sangat gelap (< 50)", "%"),
                                        (4, "Detail di daerah gelap", "")]):
        vals = [metrik[n][idx] for n in nama_m]
        ax[a].bar(range(len(vals)), vals, color=warna_m, width=0.65)
        for x, v in enumerate(vals):
            ax[a].text(x, v + max(vals) * 0.02, f"{v:.1f}{sat}", ha="center", fontsize=8)
        ax[a].set_xticks(range(len(vals)), pendek, fontsize=8)
        ax[a].set_title(jd)
        ax[a].grid(axis="x", visible=False)
        ax[a].set_ylim(0, max(vals) * 1.15)
    ax[2].set_ylabel("rata-rata beda piksel bertetangga")
    fig.tight_layout()
    simpan(fig, "log_05_perbandingan_metrik.png", CATATAN_SIMULASI)
    plt.close(fig)

    # ---------------- Grafik 6: log untuk menampilkan spektrum Fourier ----------------
    n = len(terang)
    m_terang = rata(ratakan(terang))
    spektrum = fft2([[v - m_terang for v in b] for b in terang])
    F = [[abs(spektrum[(i + n // 2) % n][(j + n // 2) % n]) for j in range(n)] for i in range(n)]  # pusatkan
    logF = [[math.log10(1 + v) for v in b] for b in F]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.6))
    ax[0].imshow(F, cmap="gray")
    ax[0].set_title("|F| apa adanya: hampir hitam semua")
    ax[1].imshow(logF, cmap="gray")
    ax[1].set_title("log10(1 + |F|): pola frekuensi terlihat")
    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
        a.grid(False)
    semua_F = sorted(v for v in ratakan(F) if v > 0)
    tengah = len(semua_F) // 2
    median = semua_F[tengah] if len(semua_F) % 2 else (semua_F[tengah - 1] + semua_F[tengah]) / 2
    rasio = semua_F[-1] / median
    print(f"Spektrum Fourier: nilai maks / median = {rasio:,.0f} kali -> setelah log10(1+|F|) "
          f"rentangnya {min(ratakan(logF)):.2f}..{max(ratakan(logF)):.2f}")
    fig.suptitle("Log juga memampatkan rentang nilai yang sangat lebar (contoh: spektrum Fourier)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    simpan(fig, "log_06_log_untuk_rentang_lebar.png", CATATAN_SIMULASI)
    plt.close(fig)

    print("\nKesimpulan: transformasi log s = c·log(1+r) memperbesar perbedaan antar nilai gelap")
    print("(kemiringan > 1 untuk r kecil), sehingga detail citra gelap kembali terlihat.")
    print("Histogram equalization menyebarkan histogram paling merata (hasil terbaik di jurnal).")


def main():
    r, s = bagian_a()
    bagian_b(r, s)


if __name__ == "__main__":
    main()
    if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template"):
        plt.show()
