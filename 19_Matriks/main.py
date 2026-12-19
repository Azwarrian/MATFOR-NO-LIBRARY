# -*- coding: utf-8 -*-
"""
=====================================================================
 UAS MATEMATIKA INFORMATIKA II
 19. MATRIKS  (Hill cipher: enkripsi citra berwarna dengan perkalian matriks)
---------------------------------------------------------------------
 Jurnal : Sholahudin, M. I., & Asmunin. (2020). Implementasi Algoritma Hill
          Cipher untuk Enkripsi dan Dekripsi pada Citra Berwarna.
          JINACS (Journal of Informatics and Computer Science), 2(1), 69-78.
 Link   : https://ejournal.unesa.ac.id/index.php/jinacs/article/view/36670
 DOI    : https://doi.org/10.26740/jinacs.v2n01.p69-78
---------------------------------------------------------------------
 Rumus (dikerjakan per kanal R, G, B; nilai piksel 0..255 -> modulo 256):
   Enkripsi : C = K x P (mod 256)          P = vektor 2 piksel, K = kunci 2x2
   Dekripsi : P = K^-1 x C (mod 256)
   K^-1     = det(K)^-1 x adj(K) (mod 256)
              det(K) = ad - bc,  adj(K) = [[d, -b], [-c, a]]
   Syarat   : FPB(det(K), 256) = 1 (det ganjil) agar K punya invers mod 256
   det(K)^-1 dicari dengan algoritma Euclid diperluas.
 Padding : jika tinggi citra ganjil, baris terakhir digandakan (dihapus lagi saat dekripsi).
---------------------------------------------------------------------
 BAGIAN A - kunci 2x2 & satu blok piksel (angka SAMA dengan perhitungan_manual.md)
 BAGIAN B - enkripsi citra berwarna simulasi + analisis keamanan + grafik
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
CATATAN_SIMULASI = "Catatan: citra berwarna adalah citra SIMULASI buatan program, bukan citra dari jurnal."
K = [[3, 2], [5, 7]]
P_BLOK = [[100, 150], [200, 50]]     # kolom = pasangan piksel (baris atas, baris bawah)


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


def euclid_diperluas(a, m, cetak=False):
    """Kembalikan x dengan a*x = 1 (mod m)."""
    baris = []
    r0, r1 = m, a
    while r1 != 0:
        q = r0 // r1
        baris.append((r0, q, r1, r0 - q * r1))
        r0, r1 = r1, r0 - q * r1
    if r0 != 1:
        raise ValueError("tidak punya invers")
    if cetak:
        for (r0_, q, r1_, sisa) in baris:
            print(f"      {r0_} = {q} x {r1_} + {sisa}")
    s0, s1 = 0, 1                     # koefisien untuk a
    r0, r1 = m, a
    while r1 != 0:
        q = r0 // r1
        r0, r1 = r1, r0 - q * r1
        s0, s1 = s1, s0 - q * s1
    return s0 % m, s0


def invers_kunci(Kk, cetak=False):
    a, b = Kk[0][0], Kk[0][1]
    c, d = Kk[1][0], Kk[1][1]
    det = a * d - b * c
    if cetak:
        print(f"   det(K) = {a} x {d} - {b} x {c} = {det}")
        print(f"   FPB({det % 256}, 256) = {math.gcd(det % 256, 256)} -> K punya invers modulo 256")
        print(f"   Cari {det % 256}^-1 mod 256 dengan algoritma Euclid:")
    inv_det, koef = euclid_diperluas(det % 256, 256, cetak)
    adj = [[d, -b], [-c, a]]
    Kinv = [[(inv_det * v) % 256 for v in baris] for baris in adj]
    if cetak:
        print(f"      koefisien = {koef} -> {det % 256} x ({koef}) = 1 (mod 256) -> invers = {koef} + 256 = {inv_det}")
        print(f"      cek: {det % 256} x {inv_det} = {det % 256 * inv_det} = {det % 256 * inv_det // 256} x 256 + "
              f"{det % 256 * inv_det % 256}")
        print(f"   adj(K) = [[{d}, {-b}], [{-c}, {a}]]")
        for i in range(2):
            for j in range(2):
                v = inv_det * adj[i][j]
                print(f"   K^-1[{i+1},{j+1}] = {inv_det} x {adj[i][j]:3d} = {v:6d} mod 256 = {v % 256}")
    return Kinv, det, inv_det


def kali_mod(Mm, B):
    """(Mm x B) mod 256 untuk matriks bilangan bulat."""
    return [[sum(Mm[i][k] * B[k][j] for k in range(len(B))) % 256 for j in range(len(B[0]))]
            for i in range(len(Mm))]


def enkripsi_citra(img, Kk):
    """img: H x W x 3 (list). Pasangan piksel vertikal (baris 2i, 2i+1) dikalikan kunci."""
    H = len(img)
    x = [baris for baris in img]
    if H % 2 == 1:
        x = x + [x[-1]]                                    # padding: gandakan baris terakhir
    (k00, k01), (k10, k11) = Kk
    y = []
    for r in range(0, len(x), 2):
        atas, bawah = x[r], x[r + 1]
        c_atas = [[(k00 * a + k01 * b) % 256 for a, b in zip(pa, pb)] for pa, pb in zip(atas, bawah)]
        c_bawah = [[(k10 * a + k11 * b) % 256 for a, b in zip(pa, pb)] for pa, pb in zip(atas, bawah)]
        y += [c_atas, c_bawah]
    return y, H


def dekripsi_citra(cimg, Kinv, H_asli):
    hasil, _ = enkripsi_citra(cimg, Kinv)
    return hasil[:H_asli]


def kanal(img, c):
    return [[px[c] for px in baris] for baris in img]


def korelasi(a, b):
    n = len(a)
    ra, rb = sum(a) / n, sum(b) / n
    sab = sum((x - ra) * (y - rb) for x, y in zip(a, b))
    saa = sum((x - ra) ** 2 for x in a)
    sbb = sum((y - rb) ** 2 for y in b)
    return sab / math.sqrt(saa * sbb)


def korelasi_tetangga(ch, rng, n=3000, arah="vertikal"):
    H, W = len(ch), len(ch[0])
    i = [rng.randrange(0, H - 1) for _ in range(n)]
    j = [rng.randrange(0, W - 1) for _ in range(n)]
    a = [float(ch[ii][jj]) for ii, jj in zip(i, j)]
    if arah == "vertikal":
        b = [float(ch[ii + 1][jj]) for ii, jj in zip(i, j)]
    else:
        b = [float(ch[ii][jj + 1]) for ii, jj in zip(i, j)]
    return a, b, korelasi(a, b)


def histogram(ch):
    h = [0] * 256
    for baris in ch:
        for v in baris:
            h[v] += 1
    return h


def entropi(ch):
    n = len(ch) * len(ch[0])
    return -sum((h / n) * math.log2(h / n) for h in histogram(ch) if h > 0)


def mse(A, B):
    selisih = [(a - b) ** 2 for ra, rb in zip(A, B) for pa, pb in zip(ra, rb) for a, b in zip(pa, pb)]
    return sum(selisih) / len(selisih)


# ------------------------------------------------------------------
# BAGIAN A
# ------------------------------------------------------------------
def bagian_a():
    garis("BAGIAN A - KUNCI 2x2 & SATU BLOK PIKSEL (cocokkan dengan perhitungan_manual.md)")
    print(f"Kunci K = {K}")
    Kinv, det, inv_det = invers_kunci(K, cetak=True)
    print(f"   K^-1 = {Kinv}")
    I = kali_mod(K, Kinv)
    print(f"   cek K x K^-1 mod 256 = {I} (matriks identitas)")
    print(f"\nBlok piksel P (kolom = pasangan piksel atas-bawah) = {P_BLOK}")
    C = kali_mod(K, P_BLOK)
    for j in range(2):
        p0, p1 = P_BLOK[0][j], P_BLOK[1][j]
        for i in range(2):
            v = K[i][0] * p0 + K[i][1] * p1
            print(f"   C[{i+1},{j+1}] = {K[i][0]} x {p0} + {K[i][1]} x {p1} = {v} mod 256 = {v % 256}")
    print(f"   Cipher C = {C}")
    D = kali_mod(Kinv, C)
    for j in range(2):
        c0, c1 = C[0][j], C[1][j]
        for i in range(2):
            v = Kinv[i][0] * c0 + Kinv[i][1] * c1
            print(f"   P[{i+1},{j+1}] = {Kinv[i][0]} x {c0} + {Kinv[i][1]} x {c1} = {v} mod 256 = {v % 256}")
    print(f"   Hasil dekripsi = {D} (sama dengan P: {D == P_BLOK})")
    return Kinv, C


# ------------------------------------------------------------------
# BAGIAN B
# ------------------------------------------------------------------
def buat_citra(H=201, W=240, seed=19):
    rng = random.Random(seed)
    img = []
    for y in range(H):
        baris = []
        for x in range(W):
            px = [60 + 150 * x / W, 90 + 120 * y / H, 200 - 80 * x / W]
            if (x - 80) ** 2 + (y - 90) ** 2 < 45 ** 2:              # lingkaran kuning
                px = [240, 200, 40]
            if 140 < x < 215 and 40 < y < 150:                       # kotak merah
                px = [200, 40, 60]
            if abs((y - 160) - 0.3 * (x - 20)) < 4 and 20 < x < 220:  # garis gelap
                px = [30, 30, 30]
            baris.append(px)
        img.append(baris)
    return [[[int(min(max(round(v + rng.gauss(0, 3)), 0), 255)) for v in px] for px in baris] for baris in img]


def bagian_b(Kinv, C_manual):
    garis("BAGIAN B - STUDI KASUS: ENKRIPSI CITRA BERWARNA (CITRA SIMULASI)")
    img = buat_citra()
    H = len(img)
    enc, H_asli = enkripsi_citra(img, K)
    dec = dekripsi_citra(enc, Kinv, H_asli)
    K_salah = [[3, 2], [5, 9]]
    Kinv_salah, _, _ = invers_kunci(K_salah)
    dec_salah = dekripsi_citra(enc, Kinv_salah, H_asli)
    print(f"Citra {len(img)} x {len(img[0])} x 3 (tinggi ganjil -> padding 1 baris menjadi {len(enc)})")
    print(f"Dekripsi dengan kunci benar sama persis dengan asli: {dec == img} "
          f"(MSE = {mse(dec, img):.1f})")
    print(f"Dekripsi dengan kunci salah {K_salah}: MSE = {mse(dec_salah, img):.1f}")
    hasil_kor = {}
    for nama, im in [("asli", img), ("terenkripsi", enc[:H])]:
        kor = []
        for c in range(3):
            a, b, r = korelasi_tetangga(kanal(im, c), random.Random(c))
            kor.append(r)
        hasil_kor[nama] = kor
        ent = [entropi(kanal(im, c)) for c in range(3)]
        print(f"   {nama:12s}: entropi R/G/B = {ent[0]:.3f}/{ent[1]:.3f}/{ent[2]:.3f} bit "
              f"(maks 8) | korelasi piksel vertikal R/G/B = {kor[0]:.3f}/{kor[1]:.3f}/{kor[2]:.3f}")
    # sensitivitas: ubah 1 piksel
    img2 = [[px[:] for px in baris] for baris in img]
    img2[50][60][0] = (img2[50][60][0] + 1) % 256
    enc2, _ = enkripsi_citra(img2, K)
    beda = sum(1 for b1, b2 in zip(enc2, enc) for p1, p2 in zip(b1, b2) if p1 != p2)
    print(f"   Ubah 1 piksel asli -> hanya {beda} piksel cipher yang berubah (Hill cipher blok 2 piksel)")

    # ---------------- Grafik 1: contoh manual ----------------
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    for a, (M, jd, cm) in enumerate([(P_BLOK, "Blok asli P", "gray"), (C_manual, "Cipher C = K·P mod 256", "gray"),
                                     (kali_mod(Kinv, C_manual), "Dekripsi K⁻¹·C mod 256", "gray")]):
        ax[a].imshow(M, cmap=cm, vmin=0, vmax=255)
        for i in range(2):
            for j in range(2):
                ax[a].text(j, i, str(int(M[i][j])), ha="center", va="center", fontsize=14, fontweight="bold",
                           color="white" if M[i][j] < 128 else "#191919")
        ax[a].set_xticks([])
        ax[a].set_yticks([])
        ax[a].grid(False)
        ax[a].set_title(jd)
    fig.suptitle(f"K = {K}, det = 11, 11⁻¹ ≡ 163 (mod 256), K⁻¹ = {Kinv}",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    simpan(fig, "mat_01_contoh_manual.png")
    plt.close(fig)

    # ---------------- Grafik 2: citra ----------------
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.9))
    for a, (im, jd) in enumerate([(img, "Citra asli"), (enc[:H], "Terenkripsi (Hill cipher)"),
                                  (dec, "Didekripsi kunci benar"), (dec_salah, "Didekripsi kunci SALAH")]):
        ax[a].imshow(im)
        ax[a].set_title(jd, fontsize=10)
        ax[a].set_xticks([])
        ax[a].set_yticks([])
        ax[a].grid(False)
    fig.tight_layout()
    simpan(fig, "mat_02_enkripsi_dekripsi_citra.png", CATATAN_SIMULASI)
    plt.close(fig)

    # ---------------- Grafik 3: histogram ----------------
    fig, ax = plt.subplots(2, 3, figsize=(13, 5.6), sharex=True)
    nama_ch = ["Merah (R)", "Hijau (G)", "Biru (B)"]
    warna_ch = [WARNA[7], WARNA[5], WARNA[0]]
    for c in range(3):
        for r, (im, lbl) in enumerate([(img, "asli"), (enc[:H], "terenkripsi")]):
            ch = kanal(im, c)
            ax[r, c].bar(range(256), histogram(ch), width=1.0, color=warna_ch[c] if r == 0 else ABU)
            ax[r, c].set_title(f"{nama_ch[c]} {lbl} (entropi {entropi(ch):.2f} bit)", fontsize=9)
            ax[r, c].grid(axis="x", visible=False)
    for c in range(3):
        ax[1, c].set_xlabel("intensitas")
    ax[0, 0].set_ylabel("jumlah piksel")
    ax[1, 0].set_ylabel("jumlah piksel")
    fig.suptitle("Histogram asli bergelombang (mudah dikenali), histogram terenkripsi jauh lebih rata",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    simpan(fig, "mat_03_histogram.png", CATATAN_SIMULASI)
    plt.close(fig)

    # ---------------- Grafik 4: korelasi piksel bertetangga ----------------
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
    for a, (im, jd, w) in enumerate([(img, "asli", WARNA[0]), (enc[:H], "terenkripsi", WARNA[1])]):
        x1, x2, r = korelasi_tetangga(kanal(im, 0), random.Random(5))
        ax[a].scatter(x1, x2, s=4, color=w, alpha=0.5)
        ax[a].set_xlim(0, 255)
        ax[a].set_ylim(0, 255)
        ax[a].set_aspect("equal")
        ax[a].set_xlabel("piksel (i, j)  kanal R")
        ax[a].set_ylabel("piksel (i+1, j)")
        ax[a].set_title(f"Citra {jd}: korelasi r = {r:.3f}")
    fig.tight_layout()
    simpan(fig, "mat_04_korelasi_piksel_tetangga.png", CATATAN_SIMULASI)
    plt.close(fig)

    # ---------------- Grafik 5: perkalian matriks pada satu kolom piksel ----------------
    fig, ax = plt.subplots(figsize=(11, 4.2))
    j = 30
    asli = [img[i][j][0] for i in range(40)]
    sandi = [enc[i][j][0] for i in range(40)]
    ax.plot(range(40), asli, marker="o", ms=3, color=WARNA[0], label="nilai R asli (kolom 30)")
    ax.plot(range(40), sandi, marker="o", ms=3, color=WARNA[1], label="setelah C = K·P mod 256")
    ax.set_xlabel("baris piksel")
    ax.set_ylabel("intensitas")
    ax.set_ylim(-5, 275)
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.set_title("Perkalian matriks + modulo mengubah nilai yang halus menjadi acak (pasangan baris 0-1, 2-3, …)")
    fig.tight_layout()
    simpan(fig, "mat_05_nilai_piksel_sebelum_sesudah.png", CATATAN_SIMULASI)
    plt.close(fig)

    print("\nKesimpulan: perkalian matriks kunci modulo 256 mengacak nilai piksel; dengan invers")
    print("matriks kunci, citra kembali sama persis. Tanpa kunci yang benar citra tidak dapat dibaca.")


def main():
    Kinv, C = bagian_a()
    bagian_b(Kinv, C)


if __name__ == "__main__":
    main()
    if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template"):
        plt.show()
