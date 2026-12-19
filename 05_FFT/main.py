# -*- coding: utf-8 -*-
"""
=====================================================================
 UAS MATEMATIKA INFORMATIKA II
 05. FAST FOURIER TRANSFORM (FFT) - radix-2 decimation in time
---------------------------------------------------------------------
 Jurnal : Suroqoh, K. F., & Hariyono, J. (2026). Sistem Identifikasi
          Suara Berbasis Analisis Sinyal Wicara Menggunakan Algoritma
          Fast Fourier Transform. Transmisi: Jurnal Ilmiah Teknik
          Elektro, 28(3), 133-139.
 Link   : https://ejournal.undip.ac.id/index.php/transmisi/article/view/74120
 DOI    : https://doi.org/10.14710/transmisi.28.3.133-139
---------------------------------------------------------------------
 Rumus:
   DFT  : X[k] = SUM_{n=0}^{N-1} x[n] * W_N^(kn),   W_N = e^(-j 2 pi / N)
   FFT  : X[k]       = E[k] + W_N^k * O[k]
          X[k + N/2] = E[k] - W_N^k * O[k]        (butterfly)
          E = DFT sampel indeks genap, O = DFT sampel indeks ganjil
   Frekuensi bin ke-k : f_k = k * fs / N
   Kompleksitas: DFT ~ N^2 perkalian, FFT ~ (N/2) log2 N perkalian
---------------------------------------------------------------------
 BAGIAN A - FFT 8 titik langkah demi langkah (sama dengan perhitungan_manual.md)
 BAGIAN B - identifikasi suara pria/wanita/anak dari frekuensi dominan
            (sinyal suara sintetis) + grafik
 Cara menjalankan : python main.py      (butuh matplotlib saja, TANPA numpy;
                    bilangan kompleks memakai tipe complex bawaan Python + cmath)
=====================================================================
"""
import cmath
import math
import os
import random
import sys
import time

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
CATATAN_SIMULASI = ("Catatan: sinyal suara adalah sinyal SINTETIS (harmonik + noise) untuk ilustrasi, "
                    "bukan rekaman jurnal.")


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
    """Tulis bilangan kompleks rapi, mis. 4+4j atau 13.6569."""
    re = 0.0 if abs(z.real) < 5e-10 else z.real
    im = 0.0 if abs(z.imag) < 5e-10 else z.imag
    if im == 0:
        return f"{re:.4f}"
    if re == 0:
        return f"{im:.4f}j"
    return f"{re:.4f}{'+' if im >= 0 else '-'}{abs(im):.4f}j"


_CACHE_BR = {}


def bit_reverse_indeks(N):
    if N not in _CACHE_BR:
        bit = int(math.log2(N))
        _CACHE_BR[N] = [int(format(i, f"0{bit}b")[::-1], 2) for i in range(N)]
    return _CACHE_BR[N]


def fft_iteratif(x, catat=False):
    """FFT radix-2 decimation-in-time (iteratif). x panjangnya harus 2^p."""
    N = len(x)
    if N & (N - 1):
        raise ValueError("Panjang sinyal harus pangkat 2")
    X = [complex(x[i]) for i in bit_reverse_indeks(N)]
    tahap = [X[:]]
    ukuran = 2
    while ukuran <= N:
        setengah = ukuran // 2
        W = [cmath.exp(-2j * math.pi * k / ukuran) for k in range(setengah)]    # faktor twiddle
        for awal in range(0, N, ukuran):
            for k in range(setengah):
                a, b = awal + k, awal + k + setengah
                e = X[a]
                o = X[b] * W[k]
                X[a] = e + o                                # butterfly
                X[b] = e - o
        tahap.append(X[:])
        ukuran *= 2
    return (X, tahap) if catat else X


def ifft(X):
    """Invers FFT: x = conj( FFT( conj(X) ) ) / N."""
    N = len(X)
    y = fft_iteratif([z.conjugate() for z in X])
    return [z.conjugate() / N for z in y]


def dft_langsung(x):
    """DFT dari definisi, O(N^2)."""
    N = len(x)
    faktor = -2j * math.pi / N
    return [sum(x[n] * cmath.exp(faktor * (k * n)) for n in range(N)) for k in range(N)]


def argmax(daftar):
    return max(range(len(daftar)), key=daftar.__getitem__)


# ------------------------------------------------------------------
# BAGIAN A
# ------------------------------------------------------------------
def bagian_a():
    garis("BAGIAN A - FFT 8 TITIK LANGKAH DEMI LANGKAH (cocokkan dengan perhitungan_manual.md)")
    x = [4.0, 2.0, 0.0, -2.0, -4.0, -2.0, 0.0, 2.0]
    fs = 800.0
    N = len(x)
    print(f"Sinyal x[n] = {[int(v) for v in x]},  N = {N},  fs = {fs:.0f} Hz")
    br = bit_reverse_indeks(N)
    print(f"Urutan bit-reversal indeks : {br}")
    print(f"x setelah bit-reversal     : {[int(x[i]) for i in br]}")
    print("Faktor twiddle W8^k = e^(-j 2 pi k / 8):")
    for k in range(4):
        print(f"   W8^{k} = {fmt(cmath.exp(-2j*math.pi*k/8))}")
    X, tahap = fft_iteratif(x, catat=True)
    nama_tahap = ["input (bit-reversal)", "tahap 1 (butterfly 2 titik, W2^0 = 1)",
                  "tahap 2 (butterfly 4 titik, W4^0 = 1, W4^1 = -j)", "tahap 3 (butterfly 8 titik, W8^k)"]
    for t, (nm, v) in enumerate(zip(nama_tahap, tahap)):
        print(f"{nm}:")
        print("   [" + ", ".join(fmt(z) for z in v) + "]")
    print("\nHasil akhir X[k], |X[k]| dan frekuensi f_k = k*fs/N:")
    for k in range(N):
        print(f"   k={k}: X = {fmt(X[k]):>16}   |X| = {abs(X[k]):8.4f}   f = {k*fs/N:5.0f} Hz")
    k_dom = argmax([abs(z) for z in X[1:N // 2 + 1]]) + 1
    print(f"Frekuensi dominan (k = 1..N/2) = k {k_dom} -> {k_dom*fs/N:.0f} Hz")
    selisih = max(abs(a - b) for a, b in zip(X, dft_langsung(x)))
    print(f"Cek dengan DFT langsung: selisih maks = {selisih:.2e}")
    print(f"Perkalian kompleks: DFT = N^2 = {N*N},  FFT = (N/2)*log2(N) = {N//2*int(math.log2(N))}")
    return x, X, tahap


# ------------------------------------------------------------------
# BAGIAN B
# ------------------------------------------------------------------
FS = 8000
N_FFT = 4096
KELAS = ["Pria", "Wanita", "Anak"]
RENTANG_F0 = [(95, 150), (180, 245), (265, 340)]
BATAS = (165.0, 255.0)  # aturan klasifikasi frekuensi dominan (rentang tipikal literatur)


def suara_sintetis(f0, rng, durasi=N_FFT / FS):
    n = int(durasi * FS)
    t = [i / FS for i in range(n)]
    fase, total = [], 0.0
    for ti in t:                                       # fase = 2 pi * cumsum(f0 * vibrato) / FS
        total += f0 * (1 + 0.01 * math.sin(2 * math.pi * 5 * ti))
        fase.append(2 * math.pi * total / FS)
    s = [0.0] * n
    for k in range(1, 12):                             # 11 harmonik dengan fase acak
        a, ph = 1 / k ** 1.1, rng.uniform(0, 2 * math.pi)
        s = [si + a * math.sin(k * f + ph) for si, f in zip(s, fase)]
    ph = rng.uniform(0, 6)
    s = [si * (0.6 + 0.4 * math.sin(2 * math.pi * 3 * ti + ph) ** 2)   # amplitudo naik-turun
         for si, ti in zip(s, t)]
    s = [si + rng.gauss(0, 0.15) for si in s]
    puncak = max(abs(v) for v in s)
    return [v / puncak for v in s]


def kompresi_sederhana(s):
    """Simulasi efek kompresi/pita sempit: redam < 160 Hz & kuantisasi kasar."""
    N = len(s)
    S = fft_iteratif(s)
    for k in range(N // 2 + 1):
        if k * FS / N < 160:                           # redam frekuensi positif & cerminannya
            S[k] *= 0.15
            if 0 < k < N - k:
                S[N - k] *= 0.15
    y = [z.real for z in ifft(S)]
    puncak = max(abs(v) for v in y)
    return [round(v / puncak * 7) / 7 for v in y]      # kuantisasi 4 bit


def frekuensi_dominan(s):
    N = len(s)
    w = [0.5 - 0.5 * math.cos(2 * math.pi * i / (N - 1)) for i in range(N)]    # jendela Hanning
    X = fft_iteratif([a * b for a, b in zip(s, w)])
    mag = [abs(z) for z in X[: N_FFT // 2]]
    f = [k * FS / N_FFT for k in range(N_FFT // 2)]
    i = max((k for k in range(len(f)) if 60 <= f[k] <= 1000), key=mag.__getitem__)
    return f[i], f, mag


def klasifikasi(fd):
    if fd < BATAS[0]:
        return 0
    if fd <= BATAS[1]:
        return 1
    return 2


def gambar_butterfly(ax, tahap, X):
    N = 8
    kolom = [[fmt(z) for z in v] for v in tahap]
    xs = [0, 1.6, 3.2, 4.8]
    for c in range(3):
        ukuran = 2 ** (c + 1)
        for blok in range(0, N, ukuran):
            for k in range(ukuran // 2):
                a, b = blok + k, blok + k + ukuran // 2
                for (src, dst) in ((a, a), (b, a), (a, b), (b, b)):
                    ax.plot([xs[c] + 0.55, xs[c + 1] - 0.05], [-src, -dst], color="#c2c2c2", lw=0.8)
    for c, nilai in enumerate(kolom):
        for r, teks in enumerate(nilai):
            ax.text(xs[c], -r, teks, fontsize=7.2, ha="left", va="center",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#c2c2c2", lw=0.6))
    for c, judul in enumerate(["input\n(bit-reversal)", "tahap 1", "tahap 2", "tahap 3 = X[k]"]):
        ax.text(xs[c], 1.0, judul, fontsize=8, fontweight="bold", va="bottom")
    ax.set_xlim(-0.2, 6.2)
    ax.set_ylim(-7.6, 1.8)
    ax.axis("off")


def bagian_b(x_m, X_m, tahap_m):
    garis("BAGIAN B - STUDI KASUS: IDENTIFIKASI SUARA DARI FREKUENSI DOMINAN (SINTETIS)")

    # ---- Grafik 1: contoh manual ----
    fig = plt.figure(figsize=(13, 4.6))
    ax1 = fig.add_axes([0.03, 0.12, 0.18, 0.75])
    ax2 = fig.add_axes([0.25, 0.05, 0.47, 0.9])
    ax3 = fig.add_axes([0.77, 0.12, 0.21, 0.75])
    ax1.stem(range(8), x_m, linefmt="#257de0", markerfmt="o", basefmt="#c2c2c2")
    ax1.set_title("Sinyal x[n]")
    ax1.set_xlabel("n")
    gambar_butterfly(ax2, tahap_m, X_m)
    ax2.set_title("Diagram butterfly FFT 8 titik (3 tahap)")
    fs = 800
    mag_m = [abs(z) for z in X_m]
    ax3.bar([k * fs / 8 for k in range(8)], mag_m, width=60, color=WARNA[0])
    ax3.axvline(fs / 2, color=WARNA[7], lw=1)
    ax3.text(fs / 2 + 10, max(mag_m) * 0.9, "Nyquist\n(fs/2)", fontsize=8)
    ax3.set_title("|X[k]| (fs = 800 Hz)")
    ax3.set_xlabel("frekuensi (Hz)")
    simpan(fig, "fft_01_contoh_manual.png")

    # ---- Data suara sintetis ----
    rng = random.Random(21)
    rekaman = []
    for c, (lo, hi) in enumerate(RENTANG_F0):
        for _ in range(10):
            f0 = rng.uniform(lo, hi)
            rekaman.append((c, f0, suara_sintetis(f0, rng)))
    print(f"{len(rekaman)} rekaman sintetis (10 pria, 10 wanita, 10 anak), fs = {FS} Hz, N = {N_FFT}")
    print(f"Resolusi frekuensi = fs/N = {FS/N_FFT:.2f} Hz")
    print(f"Aturan: f_dominan < {BATAS[0]:.0f} Hz -> Pria, {BATAS[0]:.0f}-{BATAS[1]:.0f} Hz -> Wanita, "
          f"> {BATAS[1]:.0f} Hz -> Anak")
    hasil = []
    for c, f0, s in rekaman:
        fd, _, _ = frekuensi_dominan(s)
        fd2, _, _ = frekuensi_dominan(kompresi_sederhana(s))
        hasil.append((c, f0, fd, fd2))
    benar_asli = sum(klasifikasi(fd) == c for c, _, fd, _ in hasil) / len(hasil)
    benar_komp = sum(klasifikasi(fd2) == c for c, _, _, fd2 in hasil) / len(hasil)
    galat = sum(abs(fd - f0) for _, f0, fd, _ in hasil) / len(hasil)
    print(f"Rata-rata selisih f_dominan vs F0 sebenarnya = {galat:.2f} Hz")
    print(f"Akurasi identifikasi rekaman jernih      : {benar_asli*100:.2f}%")
    print(f"Akurasi identifikasi rekaman 'terkompresi': {benar_komp*100:.2f}%  "
          "(jurnal juga menemukan akurasi turun pada rekaman terkompresi)")

    # ---- Grafik 2: sinyal waktu ----
    contoh = [next(r for r in rekaman if r[0] == c) for c in range(3)]
    t = [i / FS * 1000 for i in range(N_FFT)]
    fig, ax = plt.subplots(3, 1, figsize=(9, 5.6), sharex=True)
    for i, (c, f0, s) in enumerate(contoh):
        ax[i].plot(t[:240], s[:240], color=WARNA[c], lw=1.4)
        ax[i].set_ylabel(KELAS[c])
        ax[i].set_title(f"{KELAS[c]} (F0 sebenarnya {f0:.1f} Hz)", fontsize=9)
    ax[-1].set_xlabel("waktu (ms)")
    fig.suptitle("Domain waktu: sulit membaca frekuensinya langsung", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    simpan(fig, "fft_02_sinyal_waktu.png", CATATAN_SIMULASI)

    # ---- Grafik 3: spektrum ----
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    for c, f0, s in contoh:
        fd, f, mag = frekuensi_dominan(s)
        idx = [k for k in range(len(f)) if f[k] <= 1200]
        mmax = max(mag)
        ax.plot([f[k] for k in idx], [mag[k] / mmax for k in idx], color=WARNA[c], lw=1.4,
                label=f"{KELAS[c]}: dominan {fd:.1f} Hz")
        ax.scatter([fd], [1.0], color=WARNA[c], s=50, zorder=5, edgecolor="white", linewidth=1.5)
    for b in BATAS:
        ax.axvline(b, color="#666666", lw=1)
    ax.text(BATAS[0] - 5, 1.08, "batas 165 Hz", ha="right", fontsize=8, color="#666666")
    ax.text(BATAS[1] + 5, 1.08, "batas 255 Hz", ha="left", fontsize=8, color="#666666")
    ax.set_xlabel("frekuensi (Hz)")
    ax.set_ylabel("|X(f)| (dinormalkan)")
    ax.set_ylim(0, 1.18)
    ax.set_title("Domain frekuensi (hasil FFT): puncak = frekuensi dominan suara")
    ax.legend(loc="upper right", fontsize=8)
    simpan(fig, "fft_03_spektrum.png", CATATAN_SIMULASI)

    # ---- Grafik 4: klasifikasi 30 rekaman ----
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    for a_, kol, judul, acc in ((ax[0], 2, "Rekaman jernih", benar_asli),
                                (ax[1], 3, "Rekaman 'terkompresi'", benar_komp)):
        a_.axhspan(0, BATAS[0], color="#257de0", alpha=0.06)
        a_.axhspan(BATAS[0], BATAS[1], color="#f47230", alpha=0.06)
        a_.axhspan(BATAS[1], 1000, color="#00b894", alpha=0.06)
        for c in range(3):
            baris = [h for h in hasil if h[0] == c]
            benar = [h for h in baris if klasifikasi(h[kol]) == c]
            salah = [h for h in baris if klasifikasi(h[kol]) != c]
            a_.scatter([h[1] for h in benar], [h[kol] for h in benar], color=WARNA[c], s=45,
                       edgecolor="white", linewidth=1.2, label=f"{KELAS[c]} (benar)")
            a_.scatter([h[1] for h in salah], [h[kol] for h in salah], color=WARNA[c], s=70, marker="X",
                       label=f"{KELAS[c]} (salah)" if salah else None)
        a_.set_title(f"{judul}: akurasi {acc*100:.1f}%")
        a_.set_xlabel("F0 sebenarnya (Hz)")
        a_.set_ylim(60, 400)
    ax[0].set_ylabel("frekuensi dominan hasil FFT (Hz)")
    ax[0].legend(fontsize=7.5, loc="upper left")
    ax[1].legend(fontsize=7.5, loc="upper left")
    simpan(fig, "fft_04_identifikasi_suara.png", CATATAN_SIMULASI)

    # ---- Grafik 5: kecepatan DFT vs FFT ----
    ukuran = [64, 128, 256, 512, 1024, 2048, 4096]
    t_dft, t_fft = [], []
    sinyal = [rng.gauss(0, 1) for _ in range(4096)]
    for N in ukuran:
        s = sinyal[:N]
        t0 = time.perf_counter()
        dft_langsung(s)
        t_dft.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        for _ in range(20):
            fft_iteratif(s)
        t_fft.append((time.perf_counter() - t0) / 20)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    ax[0].loglog(ukuran, [n * n for n in ukuran], marker="o", color=WARNA[1], label="DFT: N^2")
    ax[0].loglog(ukuran, [n / 2 * math.log2(n) for n in ukuran], marker="o", color=WARNA[0],
                 label="FFT: (N/2) log2 N")
    ax[0].set_xlabel("N (jumlah sampel)")
    ax[0].set_ylabel("jumlah perkalian kompleks")
    ax[0].set_title("Jumlah operasi")
    ax[0].legend()
    ax[1].loglog(ukuran, t_dft, marker="o", color=WARNA[1], label="DFT langsung")
    ax[1].loglog(ukuran, t_fft, marker="o", color=WARNA[0], label="FFT (program ini)")
    ax[1].set_xlabel("N (jumlah sampel)")
    ax[1].set_ylabel("waktu (detik)")
    ax[1].set_title(f"Waktu nyata: N = 4096 -> FFT {t_dft[-1]/t_fft[-1]:.0f}x lebih cepat")
    ax[1].legend()
    simpan(fig, "fft_05_kecepatan_dft_vs_fft.png")
    print(f"Waktu N=4096: DFT langsung {t_dft[-1]*1000:.1f} ms, FFT {t_fft[-1]*1000:.2f} ms")

    print("\nKesimpulan: FFT mengubah sinyal suara ke domain frekuensi dengan cepat sehingga frekuensi")
    print("dominan (ciri suara pria/wanita/anak) mudah dibaca dan diklasifikasikan.")


def main():
    hasil = bagian_a()
    bagian_b(*hasil)


if __name__ == "__main__":
    main()
    if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template"):
        plt.show()
