# -*- coding: utf-8 -*-
"""
=====================================================================
 UAS MATEMATIKA INFORMATIKA II
 14. KOMBINATORIAL  (keamanan & kompleksitas password)
---------------------------------------------------------------------
 Jurnal : Ritonga, A., Togatorop, B. P. D., Ginting, H. Br, Laoli, K. M.,
          Sinaga, M. T. Y., Amelia, R. I., & Pangaribuan, W. K. (2025).
          Analisis Kombinatorik Dalam Menentukan Keamanan dan Kompleksitas
          Password dengan Penerapan Teori Kombinatorik. Katalis Pendidikan:
          Jurnal Ilmu Pendidikan dan Matematika, 2(2), 49-64.
 Link   : https://journal.lpkd.or.id/index.php/Katalis/article/view/1463
 DOI    : https://doi.org/10.62383/katalis.v2i2.1463
---------------------------------------------------------------------
 Rumus:
   Aturan perkalian (boleh berulang) : N = n^L   (n = jumlah karakter, L = panjang)
   Permutasi (tanpa pengulangan)     : P(n, r) = n! / (n - r)!
   Kombinasi                         : C(n, r) = n! / (r! (n - r)!)
   Inklusi-eksklusi                  : |A u B| = |A| + |B| - |A n B|
   Entropi password                  : H = L x log2(n)  bit
   Waktu brute force (terburuk)      : T = N / kecepatan tebakan
   Program memakai asumsi 10^10 tebakan/detik (serangan offline dengan GPU);
   jurnal tidak menyebut angka kecepatan, jadi ini asumsi program.
 Ukuran himpunan karakter: huruf kecil 26, huruf besar 26, angka 10,
 simbol 32 (simbol yang bisa diketik di keyboard ASCII) -> total 94.
---------------------------------------------------------------------
 BAGIAN A - contoh hitungan (angka SAMA dengan perhitungan_manual.md)
 BAGIAN B - tabel waktu brute force, aturan komposisi, kecepatan penyerang
 Cara menjalankan : python main.py      (butuh matplotlib saja, TANPA numpy)
=====================================================================
"""
import os
import sys
import math
import itertools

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
KECEPATAN = 10 ** 10                 # tebakan per detik (asumsi)
DETIK_PER_TAHUN = 365 * 24 * 3600     # 31.536.000
HIMPUNAN = [("huruf kecil", 26), ("huruf kecil + besar", 52),
            ("huruf + angka", 62), ("huruf + angka + simbol", 94)]
CATATAN_ASUMSI = ("Catatan: waktu = jumlah kemungkinan / 10^10 tebakan per detik (asumsi serangan offline "
                  "GPU), kasus terburuk; rata-rata = setengahnya.")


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


def ribuan(x):
    return f"{x:,}".replace(",", ".")


def angka(x, d=4):
    """Format gaya Indonesia: titik pemisah ribuan, koma desimal."""
    t = f"{x:,.{d}f}"
    return t.replace(",", "X").replace(".", ",").replace("X", ".")


def _bulat(v):
    return angka(v, 1) if v < 10 else angka(v, 0)


def waktu_teks(detik):
    if detik < 1:
        return "< 1 detik"
    satuan = [(60, "detik"), (60, "menit"), (24, "jam"), (365, "hari")]
    nilai = detik
    for batas, nama in satuan:
        if nilai < batas:
            return f"{_bulat(nilai)} {nama}"
        nilai /= batas
    tahun = nilai
    for besar, nama in [(1e12, "triliun tahun"), (1e9, "miliar tahun"), (1e6, "juta tahun"),
                        (1e3, "ribu tahun")]:
        if tahun >= besar:
            return f"{_bulat(tahun / besar)} {nama}"
    return f"{_bulat(tahun)} tahun"


def permutasi(n, r):
    return math.factorial(n) // math.factorial(n - r)


def kombinasi(n, r):
    return math.factorial(n) // (math.factorial(r) * math.factorial(n - r))


# ------------------------------------------------------------------
# BAGIAN A
# ------------------------------------------------------------------
def bagian_a():
    garis("BAGIAN A - CONTOH HITUNGAN KOMBINATORIK (cocokkan dengan perhitungan_manual.md)")
    print("1) Aturan perkalian N = n^L:")
    contoh = [("PIN 4 angka", 10, 4), ("8 huruf kecil", 26, 8), ("8 karakter lengkap", 94, 8),
              ("12 karakter lengkap", 94, 12)]
    hasil = []
    for nama, n, L in contoh:
        N = n ** L
        t = N / KECEPATAN
        H = L * math.log2(n)
        hasil.append((nama, n, L, N, t, H))
        print(f"   {nama:20s}: {n}^{L} = {ribuan(N)}")
        print(f"   {'':20s}  waktu terburuk = {ribuan(N)} / 10^10 = {angka(t, 4)} detik = {waktu_teks(t)}")
        print(f"   {'':20s}  entropi = {L} x log2({n}) = {L} x {angka(math.log2(n), 6)} = {angka(H, 4)} bit")
    t8 = (94 ** 8) / KECEPATAN
    print(f"   cek 8 karakter : {angka(t8, 4)} detik / 86.400 detik per hari = {angka(t8 / 86400, 4)} hari")
    t12 = (94 ** 12) / KECEPATAN
    print(f"   cek 12 karakter: {angka(t12, 0)} detik / {ribuan(DETIK_PER_TAHUN)} detik per tahun = "
          f"{angka(t12 / DETIK_PER_TAHUN, 0)} tahun")

    print("\n2) Permutasi tanpa pengulangan, 8 huruf kecil berbeda:")
    P = permutasi(26, 8)
    print(f"   P(26, 8) = 26!/18! = 26x25x24x23x22x21x20x19 = {ribuan(P)}")
    print(f"   dibanding 26^8 = {ribuan(26**8)} -> boleh berulang {angka(26**8 / P, 4)} kali lebih banyak")

    print("\n3) Kombinasi: password 8 karakter berisi tepat 3 angka dan 5 huruf kecil:")
    C = kombinasi(8, 3)
    total = C * 10 ** 3 * 26 ** 5
    print(f"   posisi angka C(8, 3) = 8!/(3! 5!) = {C}")
    print(f"   jumlah = C(8,3) x 10^3 x 26^5 = {C} x 1000 x {ribuan(26**5)} = {ribuan(total)}")

    print("\n4) Inklusi-eksklusi, karakter {a, b, c, 1, 2}, panjang 3:")
    huruf, digit = "abc", "12"
    semua = list(itertools.product(huruf + digit, repeat=3))
    tanpa_angka = 3 ** 3
    tanpa_huruf = 2 ** 3
    rumus = 5 ** 3 - tanpa_angka - tanpa_huruf
    cacah = sum(1 for pw in semua if any(c in huruf for c in pw) and any(c in digit for c in pw))
    print(f"   total = 5^3 = {5**3}; hanya huruf = 3^3 = {tanpa_angka}; hanya angka = 2^3 = {tanpa_huruf}")
    print(f"   minimal 1 huruf DAN minimal 1 angka = 125 - 27 - 8 = {rumus}")
    print(f"   cek dengan mendaftar semua {len(semua)} password satu per satu = {cacah}")
    return hasil


# ------------------------------------------------------------------
# BAGIAN B
# ------------------------------------------------------------------
def bagian_b(hasil_a):
    garis("BAGIAN B - STUDI KASUS: KEAMANAN PASSWORD")
    panjang = list(range(4, 17))
    T = [[0.0] * len(panjang) for _ in HIMPUNAN]           # T[i][j] = waktu (detik)
    for i, (nama, n) in enumerate(HIMPUNAN):
        baris = []
        for j, L in enumerate(panjang):
            T[i][j] = (n ** L) / KECEPATAN
            baris.append(waktu_teks(T[i][j]))
        print(f"   {nama:24s}: " + " | ".join(f"L={L}: {b}" for L, b in zip(panjang[::4], baris[::4])))

    # cek klaim jurnal
    print("\nCek klaim jurnal:")
    for L in (6, 7):
        print(f"   {L} huruf kecil: 26^{L} / 10^10 = {angka(26 ** L / KECEPATAN, 4)} detik  (jurnal: hitungan detik)")
    print(f"   12 karakter lengkap: {waktu_teks(94 ** 12 / KECEPATAN)}  (jurnal: lebih dari 1 juta tahun)")

    # inklusi-eksklusi untuk aturan komposisi
    L = 8
    total = 62 ** L
    tanpa_angka = 52 ** L
    tanpa_huruf = 10 ** L
    sah = total - tanpa_angka - tanpa_huruf
    print(f"\nAturan 'minimal 1 huruf & 1 angka' (62 karakter, L = 8): {ribuan(total)} - {ribuan(tanpa_angka)} - "
          f"{ribuan(tanpa_huruf)} = {ribuan(sah)} ({angka(sah / total * 100, 2)}% dari semua)")

    # ---------------- Grafik 1: jumlah kemungkinan vs panjang ----------------
    fig, ax = plt.subplots(figsize=(10, 5))
    garis_waktu = [(1, "1 detik"), (3600, "1 jam"), (86400 * 365, "1 tahun"),
                   (86400 * 365 * 1e6, "1 juta tahun")]
    for t, lbl in garis_waktu:
        ax.axhline(t, color="#999999", lw=0.8, ls="--")
        ax.text(16.1, t, lbl, fontsize=8, color="#666666", va="center")
    for i, (nama, n) in enumerate(HIMPUNAN):
        ax.plot(panjang, T[i], marker="o", ms=4, color=WARNA[i], label=f"{nama} ({n})")
    for nama, n, L_, N, t, H in hasil_a[1:]:
        ax.scatter([L_], [t], s=150, facecolor="none", edgecolor="#191919", lw=1.3, zorder=4)
    ax.set_yscale("log")
    ax.set_xlabel("panjang password L")
    ax.set_ylabel("waktu brute force terburuk (detik, skala log)")
    ax.set_xticks(panjang)
    ax.set_xlim(3.6, 17.6)
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title("Waktu = n^L / kecepatan: tumbuh eksponensial terhadap panjang (lingkaran = contoh manual)")
    fig.tight_layout()
    simpan(fig, "komb_01_waktu_vs_panjang.png", CATATAN_ASUMSI)
    plt.close(fig)

    # ---------------- Grafik 2: tabel waktu (heatmap) ----------------
    fig, ax = plt.subplots(figsize=(14, 3.8))
    logT = [[math.log10(max(t, 1e-3)) for t in baris] for baris in T]
    im = ax.imshow(logT, cmap="Blues", aspect="auto", vmin=-3, vmax=18)
    for i in range(len(HIMPUNAN)):
        for j in range(len(panjang)):
            teks = waktu_teks(T[i][j]).replace(" tahun", "\ntahun")
            ax.text(j, i, teks, ha="center", va="center", fontsize=7.5,
                    color="white" if logT[i][j] > 9 else "#191919")
    ax.set_xticks(range(len(panjang)), [f"{L} karakter" for L in panjang], fontsize=8, rotation=30)
    ax.set_yticks(range(len(HIMPUNAN)), [f"{a} ({n})" for a, n in HIMPUNAN])
    ax.grid(False)
    ax.set_title("Berapa lama password ditebak dengan brute force? (makin gelap makin aman)")
    fig.tight_layout()
    simpan(fig, "komb_02_tabel_waktu_crack.png", CATATAN_ASUMSI)
    plt.close(fig)

    # ---------------- Grafik 3: panjang vs jenis karakter ----------------
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    L0 = 8
    kali_panjang = [26 ** (L0 + k) / 26 ** L0 for k in range(0, 5)]
    ax[0].bar([f"+{k}" for k in range(5)], kali_panjang, color=WARNA[0], width=0.6)
    for x, v in enumerate(kali_panjang):
        ax[0].text(x, v * 1.3, ribuan(int(v)), ha="center", fontsize=8)
    ax[0].set_yscale("log")
    ax[0].set_xlabel("tambahan karakter pada 8 huruf kecil")
    ax[0].set_ylabel("kemungkinan naik berapa kali (log)")
    ax[0].set_title("Setiap +1 karakter: kemungkinan × 26")
    ax[0].grid(axis="x", visible=False)
    bit = [(nama, L_ * math.log2(n)) for nama, n in HIMPUNAN for L_ in (8,)]
    bit12 = [(nama, 12 * math.log2(n)) for nama, n in HIMPUNAN]
    x = list(range(len(HIMPUNAN)))
    ax[1].bar([v - 0.2 for v in x], [b for _, b in bit], width=0.38, color=WARNA[1], label="L = 8")
    ax[1].bar([v + 0.2 for v in x], [b for _, b in bit12], width=0.38, color=WARNA[0], label="L = 12")
    for xx, (_, b) in zip(x, bit):
        ax[1].text(xx - 0.2, b + 1, f"{b:.1f}", ha="center", fontsize=8)
    for xx, (_, b) in zip(x, bit12):
        ax[1].text(xx + 0.2, b + 1, f"{b:.1f}", ha="center", fontsize=8)
    ax[1].set_xticks(x, [f"{a}\n({n})" for a, n in HIMPUNAN], fontsize=8)
    ax[1].set_ylabel("entropi H = L · log2(n)  (bit)")
    ax[1].legend(loc="upper left")
    ax[1].set_title("Entropi: panjang lebih berpengaruh daripada jenis karakter")
    ax[1].grid(axis="x", visible=False)
    fig.tight_layout()
    simpan(fig, "komb_03_panjang_vs_jenis_karakter.png")
    plt.close(fig)

    # ---------------- Grafik 4: inklusi-eksklusi ----------------
    fig, ax = plt.subplots(figsize=(10, 3.6))
    bagian = [("hanya huruf (52^8)", tanpa_angka, ABU), ("hanya angka (10^8)", tanpa_huruf, WARNA[3]),
              ("min. 1 huruf & 1 angka", sah, WARNA[0])]
    kiri = 0
    for nama, v, c in bagian:
        ax.barh([0], [v / total * 100], left=kiri, color=c, height=0.5, label=nama,
                edgecolor="white", linewidth=2)
        if v / total > 0.05:
            ax.text(kiri + v / total * 50, 0, f"{angka(v / total * 100, 2)}%", ha="center", va="center",
                    color="white" if c != ABU else "#191919", fontsize=10, fontweight="bold")
        kiri += v / total * 100
    ax.set_xlim(0, 100)
    ax.set_yticks([])
    ax.set_xlabel("% dari 62^8 password 8 karakter huruf+angka")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.35), ncol=3)
    ax.set_title(f"Inklusi-eksklusi: 62^8 − 52^8 − 10^8 = {ribuan(sah)} password memenuhi aturan")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    simpan(fig, "komb_04_inklusi_eksklusi.png")
    plt.close(fig)

    # ---------------- Grafik 5: kecepatan penyerang ----------------
    kecepatan = [1e3, 1e6, 1e9, 1e10, 1e12]
    label_kec = ["10³\n(online)", "10⁶", "10⁹", "10¹⁰\n(GPU)", "10¹²\n(klaster)"]
    kebijakan = [("8 huruf kecil", 26, 8), ("8 karakter lengkap", 94, 8), ("12 karakter lengkap", 94, 12),
                 ("16 huruf kecil", 26, 16)]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for i, (nama, n, L_) in enumerate(kebijakan):
        t = [(n ** L_) / k / DETIK_PER_TAHUN for k in kecepatan]
        ax.plot(kecepatan, t, marker="o", color=WARNA[i], label=nama)
    ax.axhline(1, color="#999999", lw=0.8, ls="--")
    ax.text(1.3e12, 1.6, "1 tahun", fontsize=8, color="#666666")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(kecepatan, label_kec)
    ax.minorticks_off()
    ax.set_xlabel("kecepatan penyerang (tebakan per detik)")
    ax.set_ylabel("waktu terburuk (tahun, skala log)")
    ax.legend(fontsize=9)
    ax.set_title("Penyerang makin cepat, tetapi password panjang tetap aman")
    fig.tight_layout()
    simpan(fig, "komb_05_kecepatan_penyerang.png")
    plt.close(fig)

    print("\nKesimpulan: jumlah kemungkinan password = n^L naik eksponensial terhadap panjang L,")
    print("sehingga panjang password paling menentukan keamanannya terhadap brute force.")


def main():
    hasil = bagian_a()
    bagian_b(hasil)


if __name__ == "__main__":
    main()
    if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template"):
        plt.show()
