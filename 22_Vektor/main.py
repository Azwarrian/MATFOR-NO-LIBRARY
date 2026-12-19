# -*- coding: utf-8 -*-
"""
=====================================================================
 UAS MATEMATIKA INFORMATIKA II
 22. VEKTOR  (Vector Space Model untuk tingkat kemiripan dokumen)
---------------------------------------------------------------------
 Jurnal : Cuaca, A. C., Hiryanto, L., & Sutrisno, T. (2018). Pembuatan Aplikasi
          Penentuan Tingkat Kemiripan antar Dokumen Teks Menggunakan Metode
          Vector Space Model. Jurnal Ilmu Komputer dan Sistem Informasi
          (JIKSI), 6(1), 17.
 Link   : https://journal.untar.ac.id/index.php/jiksi/article/view/2592
 DOI    : https://doi.org/10.24912/jiksi.v6i1.2592
---------------------------------------------------------------------
 Setiap dokumen = vektor; komponennya = bobot kata (TF-IDF).
   idf(t) = log10(N / df(t)),  w = tf x idf
   Perkalian titik : D0 . Di = SUM w0k x wik
   Panjang vektor  : |D| = sqrt(D . D)
   Cosine          : cos(theta) = (D0 . Di) / (|D0| x |Di|)  -> kemiripan (%)
   Sudut           : theta = arccos(cos)
   Tingkat (program): < 30% rendah, 30-70% sedang, > 70% tinggi
 Urutan kata tidak memengaruhi vektor (model "kantong kata").
---------------------------------------------------------------------
 BAGIAN A - 4 dokumen pendek (angka SAMA dengan perhitungan_manual.md)
 BAGIAN B - 21 dokumen skripsi simulasi dengan kasus penjiplakan + grafik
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
CATATAN_SIMULASI = ("Catatan: 21 dokumen adalah teks SIMULASI (kata berupa kode kata umum/topik/khusus) dengan "
                    "kasus penjiplakan buatan, bukan skripsi asli dari jurnal.")
DOK_MANUAL = {
    "D0": "sistem informasi akademik berbasis web",
    "D1": "sistem informasi akademik berbasis android",
    "D2": "web berbasis akademik informasi sistem",
    "D3": "aplikasi kasir toko berbasis android",
}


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
# Fungsi vektor (Python murni)
# ------------------------------------------------------------------
def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def norm(a):
    return math.sqrt(dot(a, a))


def rata(daftar):
    return sum(daftar) / len(daftar)


def simpangan_baku(daftar):
    m = rata(daftar)
    return math.sqrt(sum((v - m) ** 2 for v in daftar) / len(daftar))


def tfidf_matriks(daftar_token):
    vocab, sudah = [], set()
    for tok in daftar_token:
        for t in tok:
            if t not in sudah:                     # kosakata sesuai urutan kemunculan
                sudah.add(t)
                vocab.append(t)
    N = len(daftar_token)
    indeks = {t: i for i, t in enumerate(vocab)}
    tf = [[0.0] * len(vocab) for _ in range(N)]
    for d, tok in enumerate(daftar_token):
        for t in tok:
            tf[d][indeks[t]] += 1
    df = [sum(1 for d in range(N) if tf[d][k] > 0) for k in range(len(vocab))]
    idf = [math.log10(N / v) for v in df]
    W = [[a * b for a, b in zip(baris, idf)] for baris in tf]
    return vocab, tf, df, idf, W


def cosine(a, b):
    na, nb = norm(a), norm(b)
    return 0.0 if na == 0 or nb == 0 else dot(a, b) / (na * nb)


def tingkat(persen):
    return "rendah" if persen < 30 else ("sedang" if persen <= 70 else "tinggi")


# ------------------------------------------------------------------
# BAGIAN A
# ------------------------------------------------------------------
def bagian_a():
    garis("BAGIAN A - 4 DOKUMEN PENDEK (cocokkan dengan perhitungan_manual.md)")
    nama = list(DOK_MANUAL)
    token = [DOK_MANUAL[k].split() for k in nama]
    for k, t in zip(nama, token):
        print(f"   {k}: {t}")
    vocab, tf, df, idf, W = tfidf_matriks(token)
    N = len(token)
    print(f"\nN = {N} dokumen")
    for t, d, v in zip(vocab, df, idf):
        print(f"   {t:10s} df = {int(d)}  idf = log10({N}/{int(d)}) = {v:.6f}")
    print("\nVektor TF-IDF:")
    print("        " + " ".join(f"{t[:7]:>8s}" for t in vocab))
    for k, w in zip(nama, W):
        print(f"   {k}   " + " ".join(f"{v:8.6f}" for v in w))
    print("\nPanjang vektor:")
    for k, w in zip(nama, W):
        print(f"   |{k}| = sqrt({dot(w, w):.6f}) = {norm(w):.6f}")
    hasil = []
    print("\nKemiripan dokumen pembanding D0 dengan dokumen uji:")
    for i in range(1, N):
        d = dot(W[0], W[i])
        c = cosine(W[0], W[i])
        sudut = math.degrees(math.acos(min(1.0, max(-1.0, c))))
        hasil.append((nama[i], d, c, sudut))
        print(f"   D0 . {nama[i]} = {d:.6f};  cos = {d:.6f} / ({norm(W[0]):.6f} x "
              f"{norm(W[i]):.6f}) = {c:.6f} = {c*100:.2f}% ({tingkat(c*100)}), sudut = {sudut:.2f} derajat")
    return vocab, W, hasil


# ------------------------------------------------------------------
# BAGIAN B
# ------------------------------------------------------------------
TOPIK = ["sistem informasi", "jaringan", "kecerdasan buatan", "multimedia", "keamanan"]
KODE_TOPIK = {"sistem informasi": "si", "jaringan": "jar", "kecerdasan buatan": "ai",
              "multimedia": "mm", "keamanan": "kam"}


def _zipf(k, a):
    p = [1 / (i ** a) for i in range(1, k + 1)]
    s = sum(p)
    return [v / s for v in p]


def buat_dokumen(rng, topik, uid, n=140, f_umum=0.3, f_topik=0.4, n_topik=80, n_khusus=40):
    """Dokumen simulasi (kata = kode kata): 30% kata umum skripsi, 40% istilah topik
    (tiap dokumen menekankan istilah berbeda), 30% istilah khusus dokumen (nama objek, lokasi, dll)."""
    kode = KODE_TOPIK[topik]
    p_topik = _zipf(n_topik, 0.9)
    rng.shuffle(p_topik)                              # tiap dokumen menekankan istilah berbeda
    p_umum, p_khusus = _zipf(25, 0.7), _zipf(n_khusus, 0.8)
    tok = []
    for _ in range(n):
        r = rng.random()
        if r < f_umum:
            tok.append(f"umum{rng.choices(range(25), weights=p_umum)[0]:02d}")
        elif r < f_umum + f_topik:
            tok.append(f"{kode}{rng.choices(range(n_topik), weights=p_topik)[0]:03d}")
        else:
            tok.append(f"d{uid}_{rng.choices(range(n_khusus), weights=p_khusus)[0]:02d}")
    return tok


def jiplak(rng, asli, topik, uid, porsi):
    """Salin 'porsi' kata dokumen asli, sisanya tulisan sendiri (topik sama), lalu urutan diacak."""
    n = len(asli)
    salin = rng.sample(asli, int(porsi * n))
    tok = salin + buat_dokumen(rng, topik, uid, n - len(salin))
    rng.shuffle(tok)
    return tok


def bigram_overlap(a, b):
    ba = {(a[i], a[i + 1]) for i in range(len(a) - 1)}
    bb = {(b[i], b[i + 1]) for i in range(len(b) - 1)}
    return len(ba & bb) / max(1, len(ba | bb))


def bagian_b(vocab_a, W_a, hasil_a):
    garis("BAGIAN B - STUDI KASUS: 21 DOKUMEN SKRIPSI (DATA SIMULASI)")
    rng = random.Random(27)               # seed dipilih agar contoh penjiplakan terlihat jelas
    nama_topik = list(TOPIK)
    dokumen, label_topik = [], []
    for i in range(16):
        t = nama_topik[i % len(nama_topik)]
        dokumen.append(buat_dokumen(rng, t, i))
        label_topik.append(t)
    kasus = [(0, 0.9), (3, 0.7), (6, 0.5), (9, 0.3), (12, 0.15)]       # (dokumen asli, porsi salinan)
    pasangan_jiplak = []
    for asal, porsi in kasus:
        t = label_topik[asal]
        dokumen.append(jiplak(rng, dokumen[asal], t, len(dokumen), porsi))
        label_topik.append(t)
        pasangan_jiplak.append((asal, len(dokumen) - 1, porsi))
    vocab, tf, df, idf, W = tfidf_matriks(dokumen)
    n = len(dokumen)
    S = [[cosine(W[i], W[j]) for j in range(n)] for i in range(n)]
    print(f"{n} dokumen, kosakata {len(vocab)} kata")
    for asal, salinan, porsi in pasangan_jiplak:
        p = S[asal][salinan] * 100
        print(f"   S{asal+1:02d} vs S{salinan+1:02d} (menyalin {porsi*100:.0f}% kata): kemiripan {p:.1f}% -> {tingkat(p)}")
    jiplak_set = {(a, b) for a, b, _ in pasangan_jiplak}
    pasangan = [(i, j) for i in range(n) for j in range(i + 1, n)]
    bukan = [S[i][j] * 100 for i, j in pasangan if (i, j) not in jiplak_set]
    sama_topik = [S[i][j] * 100 for i, j in pasangan if (i, j) not in jiplak_set and label_topik[i] == label_topik[j]]
    print(f"   pasangan bukan jiplakan: rata-rata {rata(bukan):.1f}%, maksimum {max(bukan):.1f}% "
          f"(topik sama: rata-rata {rata(sama_topik):.1f}%)")

    # porsi salinan vs kemiripan (banyak percobaan)
    porsi_list = [i / 10 for i in range(11)]
    hasil_porsi = []
    for p in porsi_list:
        nilai = []
        for r in range(25):
            rr = random.Random(1000 + r)
            asli = buat_dokumen(rr, "jaringan", 0)
            salin = jiplak(rr, asli, "jaringan", 1, p)
            korpus = [asli, salin] + [buat_dokumen(rr, t, 2 + 2 * k + u)
                                      for k, t in enumerate(nama_topik) for u in range(2)]
            _, _, _, _, Wk = tfidf_matriks(korpus)
            nilai.append(cosine(Wk[0], Wk[1]) * 100)
        hasil_porsi.append((rata(nilai), simpangan_baku(nilai)))
    for p, (m, s) in zip(porsi_list, hasil_porsi):
        print(f"   menyalin {p*100:3.0f}% kata -> kemiripan rata-rata {m:5.1f}% (sd {s:.1f})")

    # urutan kata: VSM vs bigram
    asli = dokumen[0]
    acak = list(asli)
    random.Random(3).shuffle(acak)
    _, _, _, _, Wu = tfidf_matriks([asli, acak] + dokumen[1:6])
    c_vsm = cosine(Wu[0], Wu[1]) * 100
    c_bi = bigram_overlap(asli, acak) * 100
    print(f"   urutan kata diacak: VSM cosine = {c_vsm:.1f}%, kecocokan bigram (urutan) = {c_bi:.1f}%")

    # ---------------- Grafik 1: contoh manual ----------------
    fig = plt.figure(figsize=(13, 4.6))
    ax0 = fig.add_subplot(1, 2, 1)
    nama = list(DOK_MANUAL)
    x = list(range(len(vocab_a)))
    for d in range(4):
        ax0.bar([v + (d - 1.5) * 0.2 for v in x], W_a[d], width=0.19,
                color=[WARNA[0], WARNA[1], WARNA[2], WARNA[3]][d], label=nama[d])
    ax0.set_xticks(x, vocab_a, rotation=30, ha="right", fontsize=8)
    ax0.set_ylabel("bobot TF-IDF")
    ax0.legend(fontsize=8, ncol=4, loc="upper left")
    ax0.set_title("Vektor dokumen (komponen = kata)")
    ax0.grid(axis="x", visible=False)
    ax1 = fig.add_subplot(1, 2, 2)
    for r_ in (0.5, 1.0):
        t_ = [math.pi / 2 * i / 99 for i in range(100)]
        ax1.plot([r_ * math.cos(v) for v in t_], [r_ * math.sin(v) for v in t_], color="#e7e7e7", lw=0.8)
    ax1.annotate("", xy=(1, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=WARNA[0], lw=2.5))
    ax1.text(1.02, 0.03, "D0", fontsize=10, fontweight="bold")
    for (nm, d, c, sudut), w in zip(hasil_a, [WARNA[1], WARNA[2], WARNA[3]]):
        th = math.radians(sudut)
        panjang = 0.82 if nm == "D2" else 1.0
        ax1.annotate("", xy=(panjang * math.cos(th), panjang * math.sin(th)), xytext=(0, 0),
                     arrowprops=dict(arrowstyle="-|>", color=w, lw=2))
        if nm == "D1":
            ax1.text(math.cos(th) + 0.03, math.sin(th), f"D1: θ = {sudut:.1f}°, cos = {c*100:.1f}% (sedang)",
                     fontsize=8.5, va="center")
            t_ = [th * i / 49 for i in range(50)]
            ax1.plot([0.25 * math.cos(v) for v in t_], [0.25 * math.sin(v) for v in t_], color=w, lw=1)
        elif nm == "D2":
            ax1.text(0.5, -0.07, f"D2 (urutan kata dibalik): θ = {sudut:.0f}°, cos = {c*100:.0f}% (tinggi)",
                     fontsize=8.5, ha="center", va="top")
        else:
            ax1.text(0.03, 1.04, f"D3: θ = {sudut:.0f}°, cos = {c*100:.0f}% (rendah)", fontsize=8.5)
    ax1.set_xlim(-0.05, 1.55)
    ax1.set_ylim(-0.18, 1.15)
    ax1.set_aspect("equal")
    ax1.axis("off")
    ax1.set_title("Kemiripan = cosinus sudut antar vektor")
    fig.tight_layout()
    simpan(fig, "vek_01_contoh_manual.png")
    plt.close(fig)

    # ---------------- Grafik 2: matriks kemiripan ----------------
    fig, ax = plt.subplots(figsize=(8.6, 7.2))
    S_tampil = [[float("nan") if i == j else S[i][j] * 100 for j in range(n)] for i in range(n)]
    im = ax.imshow(S_tampil, cmap="Blues", vmin=0, vmax=100)
    for a, b, _ in pasangan_jiplak:
        for (i, j) in [(a, b), (b, a)]:
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=WARNA[1], lw=2))
            ax.text(j, i, f"{S[i][j]*100:.0f}", ha="center", va="center", fontsize=6.5,
                    color="white" if S[i][j] > 0.6 else "#191919")
    lbl = [f"S{i+1:02d}" for i in range(n)]
    ax.set_xticks(range(n), lbl, rotation=90, fontsize=7)
    ax.set_yticks(range(n), lbl, fontsize=7)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="kemiripan cosine (%)")
    ax.set_title("Matriks kemiripan 21 dokumen (kotak oranye = pasangan jiplakan)")
    fig.tight_layout()
    simpan(fig, "vek_02_matriks_kemiripan.png", CATATAN_SIMULASI)
    plt.close(fig)

    # ---------------- Grafik 3: sebaran kemiripan ----------------
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.hist(bukan, bins=[2.5 * i for i in range(41)], color=ABU, label=f"pasangan bukan jiplakan ({len(bukan)})")
    for a, b, porsi in pasangan_jiplak:
        p = S[a][b] * 100
        ax.axvline(p, color=WARNA[1], lw=2)
        ax.text(p + 0.8, ax.get_ylim()[1] * 0.75 if porsi > 0.2 else ax.get_ylim()[1] * 0.5,
                f"salin {porsi*100:.0f}%", fontsize=8, rotation=90, va="center")
    for bts in (30, 70):
        ax.axvline(bts, color="#191919", lw=0.8, ls="--")
    ax.text(15, ax.get_ylim()[1] * 0.95, "rendah", ha="center", fontsize=9)
    ax.text(50, ax.get_ylim()[1] * 0.95, "sedang", ha="center", fontsize=9)
    ax.text(85, ax.get_ylim()[1] * 0.95, "tinggi", ha="center", fontsize=9)
    ax.set_xlabel("kemiripan cosine (%)")
    ax.set_ylabel("banyak pasangan dokumen")
    ax.set_xlim(0, 100)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    ax.set_title("Pasangan jiplakan (garis oranye) terpisah dari pasangan biasa")
    fig.tight_layout()
    simpan(fig, "vek_03_sebaran_kemiripan.png", CATATAN_SIMULASI)
    plt.close(fig)

    # ---------------- Grafik 4: porsi salinan ----------------
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.axhspan(0, 30, color="#f2f2f2", lw=0)
    ax.axhspan(70, 100, color="#e8f1fc", lw=0)
    px = [p * 100 for p in porsi_list]
    m_ = [h[0] for h in hasil_porsi]
    s_ = [h[1] for h in hasil_porsi]
    ax.plot(px, m_, marker="o", color=WARNA[0], label="rata-rata 25 percobaan")
    ax.fill_between(px, [a - b for a, b in zip(m_, s_)], [a + b for a, b in zip(m_, s_)],
                    color=WARNA[0], alpha=0.15, lw=0, label="± 1 simpangan baku")
    ax.text(2, 22, "tingkat rendah (< 30%)", fontsize=8, color="#666666")
    ax.text(2, 92, "tingkat tinggi (> 70%)", fontsize=8, color="#666666")
    ax.set_xlabel("persentase kata yang disalin dari dokumen asli")
    ax.set_ylabel("kemiripan cosine (%)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("Makin banyak kata yang disalin, makin besar kemiripan vektor")
    fig.tight_layout()
    simpan(fig, "vek_04_porsi_salinan_vs_kemiripan.png", CATATAN_SIMULASI)
    plt.close(fig)

    # ---------------- Grafik 5: urutan kata ----------------
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar([0, 1], [c_vsm, c_bi], color=[WARNA[0], ABU], width=0.5)
    for i, v in enumerate([c_vsm, c_bi]):
        ax.text(i, v + 2, f"{v:.1f}%", ha="center", fontsize=11, fontweight="bold")
    ax.set_xticks([0, 1], ["VSM (vektor kata)", "kecocokan urutan\n(pasangan kata berurutan)"])
    ax.set_ylabel("kemiripan dokumen asli vs\ndokumen yang urutan katanya diacak (%)")
    ax.set_ylim(0, 115)
    ax.set_title("VSM tidak terpengaruh urutan kata (sesuai jurnal)")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    simpan(fig, "vek_05_pengaruh_urutan_kata.png", CATATAN_SIMULASI)
    plt.close(fig)

    print("\nKesimpulan: dengan mengubah dokumen menjadi vektor TF-IDF, kemiripan dokumen dapat diukur")
    print("dari sudut antar vektor (cosine), sehingga penjiplakan terdeteksi walau urutan kata diubah.")


def main():
    vocab, W, hasil = bagian_a()
    bagian_b(vocab, W, hasil)


if __name__ == "__main__":
    main()
    if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template"):
        plt.show()
