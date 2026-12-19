# -*- coding: utf-8 -*-
"""
=====================================================================
 UAS MATEMATIKA INFORMATIKA II
 06. DISCRETE FOURIER TRANSFORM (DFT) - WATERMARKING CITRA
---------------------------------------------------------------------
 Jurnal : Solikhin, M., Pratama, Y., Pasaribu, P., Rumahorbo, J., &
          Simanullang, B. (2022). Analisis Watermarking Menggunakan
          Metode Discrete Cosine Transform (DCT) dan Discrete Fourier
          Transform (DFT). Jurnal Sistem Cerdas, 5(3), 155-170.
 Link   : https://apic.id/jurnal/index.php/jsc/article/view/192
 DOI    : https://doi.org/10.37396/jsc.v5i3.192
---------------------------------------------------------------------
 Rumus:
   DFT 1-D : X[k] = SUM_{n=0}^{N-1} x[n] e^(-j 2 pi k n / N)
   IDFT    : x[n] = (1/N) SUM_k X[k] e^(+j 2 pi k n / N)
   DFT 2-D : F(u,v) = SUM_x SUM_y f(x,y) e^(-j 2 pi (u x / M + v y / N))
             dalam bentuk matriks: F = W_M  f  W_N^T,  W_N[k,n] = e^(-j2pi kn/N)
   Watermark (pada magnitudo frekuensi tengah, tanpa mengubah fase):
             |F'(u,v)| = rata-rata |F| 8 tetangga + delta * s,  s = +1 (bit 1) / -1 (bit 0)
             ekstraksi: bit = 1 jika |F(u,v)| > rata-rata |F| tetangganya
   Korelasi (ukuran kemiripan watermark asli vs hasil ekstraksi, seperti jurnal):
             r = SUM (a-abar)(b-bbar) / sqrt(SUM(a-abar)^2 * SUM(b-bbar)^2)
---------------------------------------------------------------------
 BAGIAN A - DFT 4 titik, IDFT, DFT 2-D 2x2 & sisip watermark (sama dgn manual)
 BAGIAN B - watermarking citra 128x128 dengan DFT + uji serangan + grafik
 Cara menjalankan : python main.py      (butuh matplotlib saja, TANPA numpy;
                    bilangan kompleks memakai tipe complex bawaan Python + cmath)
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
CATATAN_SIMULASI = "Catatan: citra host & logo watermark dibuat program (SINTETIS), bukan citra jurnal."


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


def fmt(z):
    re = 0.0 if abs(z.real) < 5e-10 else z.real
    im = 0.0 if abs(z.imag) < 5e-10 else z.imag
    if im == 0:
        return f"{re:.4f}"
    if re == 0:
        return f"{im:.4f}j"
    return f"{re:.4f}{'+' if im >= 0 else '-'}{abs(im):.4f}j"


# ------------------------------------------------------------------
# DFT dari definisi (matriks) - Python murni
# ------------------------------------------------------------------
_CACHE_W = {}


def matriks_dft(N):
    """W_N[k][n] = e^(-j 2 pi k n / N)."""
    if N not in _CACHE_W:
        _CACHE_W[N] = [[cmath.exp(-2j * math.pi * (k * n) / N) for n in range(N)] for k in range(N)]
    return _CACHE_W[N]


def transpos(A):
    return [list(kolom) for kolom in zip(*A)]


def konjugat(A):
    return [[z.conjugate() for z in baris] for baris in A]


def kali_matriks(A, B):
    """Perkalian matriks A (m x p) dan B (p x n)."""
    Bt = transpos(B)
    return [[sum(a * b for a, b in zip(baris, kolom)) for kolom in Bt] for baris in A]


def dft1(x):
    return [sum(w * v for w, v in zip(baris, x)) for baris in matriks_dft(len(x))]


def idft1(X):
    N = len(X)
    return [sum(w.conjugate() * v for w, v in zip(baris, X)) / N for baris in matriks_dft(N)]


def dft2(f):
    M, N = len(f), len(f[0])
    return kali_matriks(kali_matriks(matriks_dft(M), f), transpos(matriks_dft(N)))


def idft2(F):
    M, N = len(F), len(F[0])
    G = kali_matriks(kali_matriks(konjugat(matriks_dft(M)), F), transpos(konjugat(matriks_dft(N))))
    return [[g / (M * N) for g in baris] for baris in G]


def fft1(x):
    """FFT radix-2 rekursif (hanya untuk mengecek hasil DFT 2-D)."""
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
    return transpos([fft1(kolom) for kolom in transpos(baris)])


# ------------------------------------------------------------------
# BAGIAN A
# ------------------------------------------------------------------
def bagian_a():
    garis("BAGIAN A - DFT DARI DEFINISI (cocokkan dengan perhitungan_manual.md)")
    x = [1.0, 2.0, 3.0, 4.0]
    N = len(x)
    print(f"(1) DFT 1-D, x = {[int(v) for v in x]}, N = {N},  W4 = e^(-j pi/2) = -j")
    W = matriks_dft(N)
    print("    Matriks DFT W4 (baris k, kolom n):")
    for k in range(N):
        print("     [" + ", ".join(f"{fmt(w):>8}" for w in W[k]) + "]")
    X = dft1(x)
    for k in range(N):
        suku = " + ".join(f"{int(x[n])}*({fmt(W[k][n])})" for n in range(N))
        print(f"    X[{k}] = {suku} = {fmt(X[k])}   |X[{k}]| = {abs(X[k]):.4f}")
    xr = idft1(X)
    print(f"(2) IDFT kembali ke sinyal: {[fmt(v) for v in xr]}")

    print("\n(3) DFT 2-D blok citra 2x2,  f = [[1, 2], [3, 4]]")
    f = [[1.0, 2.0], [3.0, 4.0]]
    F = dft2(f)
    for u in range(2):
        for v in range(2):
            print(f"    F({u},{v}) = {fmt(F[u][v])}")
    alpha = 4.0
    print(f"\n(4) Sisipkan 1 bit watermark (bit = 1) di koefisien F(1,1): F'(1,1) = F(1,1) + alpha,"
          f" alpha = {alpha:.0f}")
    Fw = [baris[:] for baris in F]
    Fw[1][1] += alpha
    fw = [[z.real for z in baris] for baris in idft2(Fw)]
    print("    F' =", [[fmt(Fw[u][v]) for v in range(2)] for u in range(2)])
    print("    citra ber-watermark f' = IDFT2(F') =", [[round(v, 4) for v in baris] for baris in fw])
    perubahan = [[round(fw[i][j] - f[i][j], 4) for j in range(2)] for i in range(2)]
    print(f"    perubahan piksel = f' - f = {perubahan}  (masing-masing alpha/4 = {alpha/4:.0f})")
    Fe = dft2(fw)
    print(f"(5) Ekstraksi: F'(1,1) - F(1,1) = {fmt(Fe[1][1])} - {fmt(F[1][1])} = "
          f"{(Fe[1][1]-F[1][1]).real:.4f} > 0  -> bit = 1")
    return x, X, f, F, fw, Fw


# ------------------------------------------------------------------
# BAGIAN B
# ------------------------------------------------------------------
def buat_citra_host(n=128, seed=4):
    rng = random.Random(seed)
    img = []
    for i in range(n):
        yy = i / n
        baris = []
        for j in range(n):
            xx = j / n
            v = 90 + 60 * xx + 30 * math.sin(6 * yy) * math.cos(4 * xx)
            v += 50 * (((xx - 0.3) ** 2 + (yy - 0.35) ** 2) < 0.03)
            v -= 40 * (abs(xx - 0.7) < 0.12 and abs(yy - 0.65) < 0.2)
            v += 25 * math.sin(40 * xx * yy)
            baris.append(v)
        img.append(baris)
    return [[min(max(v + rng.gauss(0, 4), 0.0), 255.0) for v in baris] for baris in img]


def buat_logo(n=16):
    """Logo biner 16x16 berbentuk huruf 'UAS' sederhana."""
    L = [[0] * n for _ in range(n)]
    for r in range(3, 13):
        L[r][1] = L[r][4] = 1                    # U
        L[r][6] = L[r][9] = 1                    # A
    for c in range(1, 5):
        L[12][c] = 1
    for c in range(6, 10):
        L[3][c] = L[7][c] = 1
    for c in range(11, 15):                      # S
        L[3][c] = L[7][c] = L[12][c] = 1
    for r in range(3, 8):
        L[r][11] = 1
    for r in range(7, 13):
        L[r][14] = 1
    return L


def posisi_sisip(n, jumlah, kunci=2024):
    """Posisi frekuensi tengah (setengah bidang, indeks genap) yang dipilih dengan kunci rahasia."""
    rng = random.Random(kunci)
    calon = []
    for u in range(n):
        for v in range(n):
            us = u - n if u > n // 2 else u
            vs = v - n if v > n // 2 else v
            r = math.sqrt(us ** 2 + vs ** 2)
            if (6 <= r <= 28 and (vs > 0 or (vs == 0 and us > 0))
                    and us % 2 == 0 and vs % 2 == 0):
                calon.append((u, v))
    rng.shuffle(calon)
    return calon[:jumlah]


def rata_tetangga(M, u, v):
    n = len(M)
    nilai = [M[(u + du) % n][(v + dv) % n] for du in (-1, 0, 1) for dv in (-1, 0, 1)
             if (du, dv) != (0, 0)]
    return sum(nilai) / len(nilai)


def sisip_dft(img, bits, delta=2500.0):
    n = len(img)
    F = dft2(img)
    pos = posisi_sisip(n, len(bits))
    mag = [[abs(z) for z in baris] for baris in F]
    fase = [[cmath.phase(z) for z in baris] for baris in F]
    for (u, v), b in zip(pos, bits):
        s = 1 if b else -1
        target = max(rata_tetangga(mag, u, v) + s * delta, 0.0)
        for (uu, vv) in ((u, v), ((-u) % n, (-v) % n)):      # jaga simetri konjugat
            mag[uu][vv] = target
    Fw = [[cmath.rect(m, p) for m, p in zip(bm, bp)] for bm, bp in zip(mag, fase)]   # fase tetap
    return [[z.real for z in baris] for baris in idft2(Fw)]


def ekstrak_dft(img_uji, n_bit):
    """Ekstraksi buta (tidak butuh citra asli): bandingkan |F| dengan rata-rata tetangganya."""
    n = len(img_uji)
    B = [[abs(z) for z in baris] for baris in dft2(img_uji)]
    pos = posisi_sisip(n, n_bit)
    return [int(B[u][v] > rata_tetangga(B, u, v)) for (u, v) in pos]


def sisip_lsb(img, bits, kunci=2024):
    rng = random.Random(kunci)
    n = len(img)
    out = [int(round(v)) for baris in img for v in baris]
    for i, b in zip(rng.sample(range(len(out)), len(bits)), bits):
        out[i] = (out[i] & ~1) | b
    return [[float(v) for v in out[r * n:(r + 1) * n]] for r in range(n)]


def ekstrak_lsb(img_uji, n_bit, kunci=2024):
    rng = random.Random(kunci)
    v = [int(min(max(round(p), 0), 255)) for baris in img_uji for p in baris]
    return [v[i] & 1 for i in rng.sample(range(len(v)), n_bit)]


def korelasi(a, b):
    n = len(a)
    ra, rb = sum(a) / n, sum(b) / n
    sa = sum((x - ra) ** 2 for x in a)
    sb = sum((y - rb) ** 2 for y in b)
    if sa == 0 or sb == 0:
        return 0.0
    return sum((x - ra) * (y - rb) for x, y in zip(a, b)) / math.sqrt(sa * sb)


def psnr(a, b):
    n = len(a) * len(a[0])
    mse = sum((x - y) ** 2 for ba, bb in zip(a, b) for x, y in zip(ba, bb)) / n
    return 10 * math.log10(255 ** 2 / mse)


def serangan(img, jenis, rng):
    n, m = len(img), len(img[0])
    if jenis == "Tanpa serangan":
        return [baris[:] for baris in img]
    if jenis == "Noise Gaussian (sd 5)":
        return [[min(max(v + rng.gauss(0, 5), 0.0), 255.0) for v in baris] for baris in img]
    if jenis == "Kecerahan +30":
        return [[min(max(v + 30, 0.0), 255.0) for v in baris] for baris in img]
    if jenis == "Geser (5, 7) piksel":
        return [[img[(i - 5) % n][(j - 7) % m] for j in range(m)] for i in range(n)]
    if jenis == "Blur rata-rata 3x3":                         # tepi menyambung (wrap)
        return [[sum(img[(i + di) % n][(j + dj) % m] for di in (-1, 0, 1) for dj in (-1, 0, 1)) / 9
                 for j in range(m)] for i in range(n)]
    raise ValueError(jenis)


def bagian_b(x_m, X_m, f_m, F_m, fw_m, Fw_m):
    garis("BAGIAN B - STUDI KASUS: WATERMARKING CITRA DENGAN DFT (CITRA SINTETIS)")

    # ---- Grafik 1: contoh manual ----
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.4))
    ax[0].stem(range(4), x_m, linefmt="#257de0", markerfmt="o", basefmt="#c2c2c2")
    ax[0].set_title("x[n] = [1, 2, 3, 4]")
    ax[0].set_xlabel("n")
    mag_m = [abs(z) for z in X_m]
    ax[1].bar(range(4), mag_m, color=WARNA[0], width=0.5)
    for k, v in enumerate(mag_m):
        ax[1].text(k, v + 0.2, f"{v:.4f}", ha="center", fontsize=8)
    ax[1].set_title("|X[k]| hasil DFT")
    ax[1].set_xlabel("k")
    for a_, M, judul in ((ax[2], f_m, "blok asli f"), (ax[3], fw_m, "f' (ber-watermark)")):
        a_.imshow(M, cmap="gray", vmin=0, vmax=6)
        for i, baris in enumerate(M):
            for j, val in enumerate(baris):
                a_.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=14,
                        color="white" if val < 3 else "#191919")
        a_.set_title(judul)
        a_.set_xticks([])
        a_.set_yticks([])
        a_.grid(False)
    simpan(fig, "dft_01_contoh_manual.png")

    # ---- Watermarking ----
    host = buat_citra_host()
    logo = buat_logo()
    bits = [b for baris in logo for b in baris]
    n = len(host)
    F = dft2(host)
    selisih_fft = max(abs(a - b) for ba, bb in zip(F, fft2(host)) for a, b in zip(ba, bb))
    print(f"Citra host {n}x{n}, watermark logo biner 16x16 = {len(bits)} bit")
    print(f"Cek DFT dari definisi vs FFT radix-2: selisih maks = {selisih_fft:.2e} (hasilnya sama)")
    wm_dft = sisip_dft(host, bits)
    wm_lsb = sisip_lsb(host, bits)
    print(f"PSNR citra ber-watermark DFT = {psnr(host, wm_dft):.2f} dB (>= 30 dB = tidak terlihat mata)")
    print(f"PSNR citra ber-watermark LSB = {psnr(host, wm_lsb):.2f} dB")

    rng = random.Random(9)
    daftar = ["Tanpa serangan", "Noise Gaussian (sd 5)", "Kecerahan +30", "Geser (5, 7) piksel",
              "Blur rata-rata 3x3"]
    hasil = {}
    print("\nKorelasi watermark asli vs hasil ekstraksi (1 = sama persis):")
    print(f"   {'Serangan':<24} {'DFT':>8} {'LSB':>8}")
    for s in daftar:
        a_dft = serangan(wm_dft, s, rng)
        a_lsb = serangan(wm_lsb, s, rng)
        e_dft = ekstrak_dft(a_dft, len(bits))
        e_lsb = ekstrak_lsb(a_lsb, len(bits))
        hasil[s] = (korelasi(bits, e_dft), korelasi(bits, e_lsb), e_dft, e_lsb)
        print(f"   {s:<24} {hasil[s][0]:>8.4f} {hasil[s][1]:>8.4f}")

    def geser(A):                                              # pusatkan frekuensi nol
        return [[A[(i - n // 2) % n][(j - n // 2) % n] for j in range(n)] for i in range(n)]

    # ---- Grafik 2: spektrum ----
    pos = posisi_sisip(n, len(bits))
    spek = [[math.log1p(abs(z)) for z in baris] for baris in F]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.6))
    ax[0].imshow(host, cmap="gray", vmin=0, vmax=255)
    ax[0].set_title("Citra host")
    ax[1].imshow(geser(spek), cmap="Blues")
    py = [(u + n // 2) % n for u, _ in pos]
    px = [(v + n // 2) % n for _, v in pos]
    ax[1].scatter(px, py, s=6, color=WARNA[1], label="posisi sisip (frekuensi tengah)")
    ax[1].scatter([(n - x) % n for x in px], [(n - y) % n for y in py], s=6, color=WARNA[1])
    ax[1].set_title("log |F(u,v)| (frekuensi 0 di tengah)")
    ax[1].legend(loc="lower left", fontsize=8)
    for a_ in ax:
        a_.set_xticks([])
        a_.set_yticks([])
        a_.grid(False)
    simpan(fig, "dft_02_spektrum_dft.png", CATATAN_SIMULASI)

    # ---- Grafik 3: hasil sisip ----
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.2))
    ax[0].imshow(host, cmap="gray", vmin=0, vmax=255)
    ax[0].set_title("Asli")
    ax[1].imshow(wm_dft, cmap="gray", vmin=0, vmax=255)
    ax[1].set_title(f"Ber-watermark DFT (PSNR {psnr(host, wm_dft):.1f} dB)")
    beda = [[a - b for a, b in zip(ba, bb)] for ba, bb in zip(wm_dft, host)]
    im = ax[2].imshow(beda, cmap="RdBu_r", vmin=-10, vmax=10)
    ax[2].set_title("Selisih piksel (halus)")
    fig.colorbar(im, ax=ax[2], shrink=0.8, label="perubahan nilai piksel")
    for a_ in ax:
        a_.set_xticks([])
        a_.set_yticks([])
        a_.grid(False)
    simpan(fig, "dft_03_citra_berwatermark.png", CATATAN_SIMULASI)

    def jadi_16x16(v):
        return [v[r * 16:(r + 1) * 16] for r in range(16)]

    # ---- Grafik 4: ekstraksi ----
    fig, ax = plt.subplots(2, len(daftar) + 1, figsize=(14, 5))
    ax[0, 0].imshow(logo, cmap="gray_r")
    ax[0, 0].set_title("Logo asli", fontsize=9)
    ax[1, 0].axis("off")
    for j, s in enumerate(daftar):
        rd, rl, ed, el = hasil[s]
        ax[0, j + 1].imshow(jadi_16x16(ed), cmap="gray_r")
        ax[0, j + 1].set_title(f"{s}\nDFT r = {rd:.2f}", fontsize=8)
        ax[1, j + 1].imshow(jadi_16x16(el), cmap="gray_r")
        ax[1, j + 1].set_title(f"LSB r = {rl:.2f}", fontsize=8)
    for a_ in ax.ravel():
        a_.set_xticks([])
        a_.set_yticks([])
        a_.grid(False)
    fig.suptitle("Hasil ekstraksi watermark: baris atas metode DFT, baris bawah metode spasial LSB",
                 x=0.01, ha="left", fontweight="bold")
    simpan(fig, "dft_04_ekstraksi_serangan.png", CATATAN_SIMULASI)

    # ---- Grafik 5: korelasi ----
    fig, ax = plt.subplots(figsize=(9, 4))
    y = list(range(len(daftar)))
    ax.barh([v - 0.18 for v in y], [hasil[s][0] for s in daftar], height=0.34, color=WARNA[0], label="DFT")
    ax.barh([v + 0.18 for v in y], [hasil[s][1] for s in daftar], height=0.34, color=WARNA[1],
            label="LSB (spasial)")
    ax.set_yticks(y)
    ax.set_yticklabels(daftar)
    ax.invert_yaxis()
    ax.set_xlim(-0.2, 1.1)
    ax.axvline(0, color="#c2c2c2", lw=1)
    ax.set_xlabel("korelasi watermark asli vs hasil ekstraksi")
    ax.set_title("Watermark DFT tetap terbaca setelah serangan; LSB mudah rusak")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    ax.grid(axis="y", visible=False)
    simpan(fig, "dft_05_korelasi_ketahanan.png", CATATAN_SIMULASI)

    print("\nKesimpulan: menyisipkan watermark di koefisien DFT (frekuensi tengah) membuatnya tak")
    print("terlihat sekaligus tahan noise, perubahan kecerahan, dan pergeseran (magnitudo DFT tidak")
    print("berubah bila citra digeser), sesuatu yang tidak dimiliki penyisipan langsung di piksel.")


def main():
    hasil = bagian_a()
    bagian_b(*hasil)


if __name__ == "__main__":
    main()
    if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template"):
        plt.show()
