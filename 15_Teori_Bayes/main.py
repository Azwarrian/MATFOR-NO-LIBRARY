# -*- coding: utf-8 -*-
"""
=====================================================================
 UAS MATEMATIKA INFORMATIKA II
 15. TEORI BAYES  (di daftar tugas tertulis "Teori Bayer")
---------------------------------------------------------------------
 Jurnal : Agustin, Y. H., Nuraeni, F., & Putri, A. D. (2024). Implementation
          of Bayes Theorem Algorithm for Web-Based Expert Systems for
          Diagnosis of Human Skin Diseases. Jurnal Teknik Informatika
          (JUTIF), 5(1), 191-199.
 Link   : https://jutif.if.unsoed.ac.id/index.php/jurnal/article/view/1363
 DOI    : https://doi.org/10.52436/1.jutif.2024.5.1.1363
---------------------------------------------------------------------
 Teorema Bayes:
     P(H|E) = P(E|H) x P(H) / P(E),   P(E) = SUM_k P(E|H_k) x P(H_k)
 Prosedur nilai Bayes pada sistem pakar (seperti di jurnal), untuk satu
 penyakit dengan gejala terpilih bernilai P(E|H_i) dari pakar:
     1. jumlahkan nilai gejala                 S = SUM P(E|H_i)
     2. P(H_i) = P(E|H_i) / S
     3. P(E)   = SUM P(H_i) x P(E|H_i)
     4. P(H_i|E) = P(E|H_i) x P(H_i) / P(E)
     5. nilai Bayes = SUM P(E|H_i) x P(H_i|E)
 Studi kasus memakai Teorema Bayes untuk memberi peringkat penyakit
 (asumsi gejala saling bebas / naive Bayes):
     P(penyakit | gejala) ~ P(penyakit) x PROD P(gejala | penyakit)
---------------------------------------------------------------------
 BAGIAN A - contoh hitungan (angka SAMA dengan perhitungan_manual.md)
 BAGIAN B - sistem pakar 14 penyakit x 26 gejala (basis pengetahuan SIMULASI)
 PERINGATAN: program ini hanya latihan matematika, BUKAN alat diagnosis medis.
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
CATATAN_SIMULASI = ("Catatan: basis pengetahuan dan pasien adalah data SIMULASI berkode P01-P14 / G01-G26, "
                    "bukan data jurnal dan bukan alat diagnosis medis.")
EPS = 0.04            # peluang gejala muncul walau bukan gejala penyakit tersebut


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


def argmax(daftar):
    return max(range(len(daftar)), key=daftar.__getitem__)


def rata(daftar):
    return sum(daftar) / len(daftar)


def nilai_bayes_jurnal(nilai, nama=None, cetak=False):
    """Prosedur 5 langkah nilai Bayes (sistem pakar) untuk satu penyakit."""
    e = [float(v) for v in nilai]
    S = sum(e)
    ph = [v / S for v in e]
    pe = sum(p * v for p, v in zip(ph, e))
    phe = [v * p / pe for v, p in zip(e, ph)]
    hasil = sum(v * q for v, q in zip(e, phe))
    if cetak:
        nama = nama or [f"H{i+1}" for i in range(len(e))]
        print(f"   1) S = " + " + ".join(f"{v}" for v in e) + f" = {S:.4f}")
        for n_, v, p in zip(nama, e, ph):
            print(f"   2) P({n_}) = {v} / {S:.4f} = {p:.6f}")
        print("   3) P(E) = " + " + ".join(f"{p:.6f} x {v}" for p, v in zip(ph, e)) + f" = {pe:.6f}")
        for n_, v, p, q in zip(nama, e, ph, phe):
            print(f"   4) P({n_}|E) = {v} x {p:.6f} / {pe:.6f} = {q:.6f}")
        print("   5) nilai Bayes = " + " + ".join(f"{v} x {q:.6f}" for v, q in zip(e, phe))
              + f" = {hasil:.6f}  ({hasil*100:.2f}%)")
    return hasil, ph, phe


# ------------------------------------------------------------------
# BAGIAN A
# ------------------------------------------------------------------
def bagian_a():
    garis("BAGIAN A - CONTOH HITUNGAN (cocokkan dengan perhitungan_manual.md)")
    print("(1) Prosedur nilai Bayes seperti jurnal: pasien memilih gejala G04 (0.9) dan G12 (0.7)")
    nb, ph, phe = nilai_bayes_jurnal([0.9, 0.7], ["G04", "G12"], cetak=True)

    print("\n(2) Teorema Bayes klasik: 3 penyakit, pasien punya gejala G1 dan G2")
    prior = [0.5, 0.3, 0.2]
    pg1 = [0.8, 0.3, 0.6]
    pg2 = [0.7, 0.9, 0.2]
    gabung = [prior[i] * pg1[i] * pg2[i] for i in range(3)]
    PE = sum(gabung)
    post = [g / PE for g in gabung]
    for i in range(3):
        print(f"   P(P{i+1}) x P(G1|P{i+1}) x P(G2|P{i+1}) = {prior[i]} x {pg1[i]} x {pg2[i]} = {gabung[i]:.6f}")
    print(f"   P(E) = " + " + ".join(f"{g:.6f}" for g in gabung) + f" = {PE:.6f}")
    for i in range(3):
        print(f"   P(P{i+1}|G1,G2) = {gabung[i]:.6f} / {PE:.6f} = {post[i]:.6f}")
    print(f"   -> paling mungkin P1 ({post[0]*100:.2f}%)")
    print("\n   Pembaruan bertahap (hanya G1 dulu):")
    g1 = [a * b for a, b in zip(prior, pg1)]
    print(f"   P(G1) = " + " + ".join(f"{a} x {b}" for a, b in zip(prior, pg1)) + f" = {sum(g1):.6f}")
    post1 = [v / sum(g1) for v in g1]
    print("   P(P|G1) = " + ", ".join(f"{v:.6f}" for v in post1))
    g12 = [a * b for a, b in zip(post1, pg2)]
    post12 = [v / sum(g12) for v in g12]
    print("   lalu G2: P(P|G1,G2) = " + ", ".join(f"{v:.6f}" for v in post12) + "  (sama dengan di atas)")
    return dict(nb=nb, ph=ph, phe=phe, prior=prior, post1=post1, post=post)


# ------------------------------------------------------------------
# BAGIAN B
# ------------------------------------------------------------------
def basis_pengetahuan(seed=0, nD=14, nG=26):
    rng = random.Random(seed)
    nilai_pakar = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    P = [[0.0] * nG for _ in range(nD)]
    for d in range(nD):
        k = rng.randrange(3, 7)
        gs = rng.sample(range(nG), k)                    # k gejala berbeda
        for j in gs:
            P[d][j] = rng.choice(nilai_pakar)
    return P


def pasien(rng, P, d):
    prob = [p if p > 0 else EPS for p in P[d]]
    g = [1 if rng.random() < pr else 0 for pr in prob]
    if sum(g) == 0:
        g[argmax(P[d])] = 1
    return g


def log_posterior(P, g, prior):
    lp = []
    for k in range(len(P)):
        s = math.log(prior[k])
        for pkj, gj in zip(P[k], g):
            q = pkj if pkj > 0 else EPS
            s += math.log(q) if gj else math.log(1 - q)
        lp.append(s)
    return lp


def posterior(P, g, prior):
    lp = log_posterior(P, g, prior)
    m = max(lp)
    w = [math.exp(v - m) for v in lp]
    t = sum(w)
    return [v / t for v in w]


def bagian_b(hasil_a):
    garis("BAGIAN B - STUDI KASUS: SISTEM PAKAR 14 PENYAKIT x 26 GEJALA (DATA SIMULASI)")
    P = basis_pengetahuan()
    nD, nG = len(P), len(P[0])
    prior = [1 / nD] * nD
    kode_p = [f"P{i+1:02d}" for i in range(nD)]
    kode_g = [f"G{j+1:02d}" for j in range(nG)]
    n_aturan = sum(1 for b in P for v in b if v > 0)
    print(f"Basis pengetahuan: {nD} penyakit, {nG} gejala, {n_aturan} aturan gejala-penyakit")

    def hitung_cocok(g):
        """Banyak gejala pasien yang termasuk gejala tiap penyakit."""
        return [sum(1 for j in range(nG) if g[j] == 1 and P[k][j] > 0) for k in range(nD)]

    # ---- uji 30 kasus seperti jurnal ----
    rng = random.Random(30)
    benar_bayes = benar_cocok = 0
    for i in range(30):
        d = rng.randrange(nD)
        g = pasien(rng, P, d)
        tebak = argmax(posterior(P, g, prior))
        benar_bayes += int(tebak == d)
        benar_cocok += int(argmax(hitung_cocok(g)) == d)
    print(f"Uji 30 kasus: Teorema Bayes benar {benar_bayes}/30 = {benar_bayes/30*100:.1f}%  "
          f"| hitung gejala cocok {benar_cocok}/30 = {benar_cocok/30*100:.1f}%  (jurnal: 25/30 = 83,3%)")

    # ---- uji 2000 kasus untuk kurva ----
    rng = random.Random(31)
    catat = []
    bingung = [[0] * nD for _ in range(nD)]
    for _ in range(2000):
        d = rng.randrange(nD)
        g = pasien(rng, P, d)
        post = posterior(P, g, prior)
        tb = argmax(post)
        tc = argmax(hitung_cocok(g))
        catat.append((sum(g), tb == d, tc == d, max(post)))
        bingung[d][tb] += 1
    akurasi_b = rata([c[1] for c in catat])
    akurasi_c = rata([c[2] for c in catat])
    print(f"Uji 2000 kasus: Teorema Bayes {akurasi_b*100:.1f}% | hitung gejala cocok {akurasi_c*100:.1f}%")
    kelompok = [(1, 2), (3, 3), (4, 4), (5, 5), (6, 30)]
    label_k = ["1–2", "3", "4", "5", "≥6"]
    acc_k = []
    for (a, b) in kelompok:
        pilih = [c for c in catat if a <= c[0] <= b]
        ab, ac = rata([c[1] for c in pilih]), rata([c[2] for c in pilih])
        acc_k.append((ab, ac, len(pilih)))
        print(f"   {a}-{b} gejala dilaporkan: Bayes {ab*100:5.1f}%  "
              f"cocok {ac*100:5.1f}%  (n = {len(pilih)})")
    yakin_benar = [c[3] for c in catat if c[1]]
    yakin_salah = [c[3] for c in catat if not c[1]]
    print(f"Rata-rata P(penyakit|gejala) tertinggi: saat benar {rata(yakin_benar):.3f}, "
          f"saat salah {rata(yakin_salah):.3f}")

    # ---- satu pasien contoh: pembaruan bertahap ----
    rng = random.Random(7)
    d_contoh = 4
    while True:
        g = pasien(rng, P, d_contoh)
        if sum(g) >= 4 and argmax(posterior(P, g, prior)) == d_contoh:
            break
    urut_gejala = [j for j in range(nG) if g[j] == 1]
    jejak = [prior[:]]
    g_parsial = [0] * nG
    for j in urut_gejala:
        g_parsial[j] = 1
        jejak.append(posterior(P, g_parsial, prior))
    akhir = jejak[-1]
    teratas = sorted(range(nD), key=lambda k: -akhir[k])[:4]
    gej_d = [j for j in range(nG) if g[j] == 1 and P[d_contoh][j] > 0]
    nb_contoh = nilai_bayes_jurnal([P[d_contoh][j] for j in gej_d])[0]
    print(f"Pasien contoh (penyakit sebenarnya {kode_p[d_contoh]}), gejala: "
          f"{[kode_g[j] for j in urut_gejala]}")
    print(f"   P(penyakit|gejala) teratas: " +
          ", ".join(f"{kode_p[k]} {akhir[k]*100:.1f}%" for k in teratas))
    print(f"   nilai Bayes cara jurnal untuk {kode_p[d_contoh]} (gejala "
          f"{[kode_g[j] for j in gej_d]} = {[P[d_contoh][j] for j in gej_d]}) = {nb_contoh:.4f}")

    # ---------------- Grafik 1: contoh manual ----------------
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    x = [0, 1]
    ax[0].bar([v - 0.27 for v in x], [0.9, 0.7], width=0.26, color=ABU, label="P(E|Hᵢ) nilai pakar")
    ax[0].bar(x, hasil_a["ph"], width=0.26, color=WARNA[3], label="P(Hᵢ)")
    ax[0].bar([v + 0.27 for v in x], hasil_a["phe"], width=0.26, color=WARNA[0], label="P(Hᵢ|E)")
    for xx, vals in zip(x, zip([0.9, 0.7], hasil_a["ph"], hasil_a["phe"])):
        for off, v in zip([-0.27, 0, 0.27], vals):
            ax[0].text(xx + off, v + 0.02, f"{v:.4f}", ha="center", fontsize=8)
    ax[0].axhline(hasil_a["nb"], color=WARNA[1], lw=1.5, ls="--")
    ax[0].text(1.45, hasil_a["nb"] + 0.02, f"nilai Bayes = {hasil_a['nb']:.4f}", color="#191919",
               fontsize=9, ha="right")
    ax[0].set_xticks(x, ["G04", "G12"])
    ax[0].set_ylim(0, 1.08)
    ax[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    ax[0].set_title("(1) Prosedur jurnal: 2 gejala")
    ax[0].grid(axis="x", visible=False)
    nama3 = ["P1", "P2", "P3"]
    for k, (vals, lbl, c) in enumerate([(hasil_a["prior"], "prior P(P)", ABU),
                                         (hasil_a["post1"], "setelah G1", WARNA[3]),
                                         (hasil_a["post"], "setelah G1 & G2", WARNA[0])]):
        xs = [i + (k - 1) * 0.27 for i in range(3)]
        ax[1].bar(xs, vals, width=0.26, color=c, label=lbl)
        for xx, v in zip(xs, vals):
            ax[1].text(xx, v + 0.015, f"{v:.3f}", ha="center", fontsize=8)
    ax[1].set_xticks(range(3), nama3)
    ax[1].set_ylim(0, 0.85)
    ax[1].legend(fontsize=8, loc="upper right")
    ax[1].set_title("(2) Teorema Bayes: keyakinan diperbarui oleh gejala")
    ax[1].set_ylabel("peluang")
    ax[1].grid(axis="x", visible=False)
    fig.tight_layout()
    simpan(fig, "bayes_01_contoh_manual.png")
    plt.close(fig)

    # ---------------- Grafik 2: basis pengetahuan ----------------
    fig, ax = plt.subplots(figsize=(13, 5))
    Pm = [[v if v > 0 else float("nan") for v in b] for b in P]
    im = ax.imshow(Pm, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(nD):
        for j in range(nG):
            if P[i][j] > 0:
                ax.text(j, i, f"{P[i][j]:.1f}", ha="center", va="center", fontsize=7,
                        color="white" if P[i][j] > 0.65 else "#191919")
    ax.set_xticks(range(nG), kode_g, fontsize=7, rotation=90)
    ax.set_yticks(range(nD), kode_p, fontsize=8)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01, label="P(gejala | penyakit) dari pakar")
    ax.set_title("Basis pengetahuan: nilai peluang gejala untuk tiap penyakit (kosong = bukan gejalanya)")
    fig.tight_layout()
    simpan(fig, "bayes_02_basis_pengetahuan.png", CATATAN_SIMULASI)
    plt.close(fig)

    # ---------------- Grafik 3: pembaruan posterior ----------------
    fig, ax = plt.subplots(figsize=(10, 4.6))
    langkah = ["awal"] + [f"+{kode_g[j]}" for j in urut_gejala]
    for w_i, k in enumerate(teratas):
        ax.plot(range(len(langkah)), [jj[k] for jj in jejak], marker="o", color=WARNA[w_i],
                label=kode_p[k] + (" (sebenarnya)" if k == d_contoh else ""))
    lain = [k for k in range(nD) if k not in teratas]
    ax.plot(range(len(langkah)), [sum(jj[k] for k in lain) for jj in jejak], marker="o", color=ABU,
            label="10 penyakit lain")
    ax.set_xticks(range(len(langkah)), langkah)
    ax.set_ylabel("P(penyakit | gejala sejauh ini)")
    ax.set_xlabel("gejala yang dilaporkan pasien, satu per satu")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, loc="center right")
    ax.set_title("Setiap gejala baru memperbarui peluang dengan Teorema Bayes")
    fig.tight_layout()
    simpan(fig, "bayes_03_pembaruan_posterior.png", CATATAN_SIMULASI)
    plt.close(fig)

    # ---------------- Grafik 4: akurasi ----------------
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.4, 1]})
    xs = list(range(len(label_k)))
    ax[0].bar([v - 0.2 for v in xs], [a[1] * 100 for a in acc_k], width=0.38, color=ABU,
              label="hitung gejala cocok")
    ax[0].bar([v + 0.2 for v in xs], [a[0] * 100 for a in acc_k], width=0.38, color=WARNA[0],
              label="Teorema Bayes")
    for xx, a in zip(xs, acc_k):
        ax[0].text(xx + 0.2, a[0] * 100 + 1, f"{a[0]*100:.0f}%", ha="center", fontsize=8)
        ax[0].text(xx - 0.2, a[1] * 100 + 1, f"{a[1]*100:.0f}%", ha="center", fontsize=8)
    ax[0].set_xticks(xs, label_k)
    ax[0].set_xlabel("jumlah gejala yang dilaporkan")
    ax[0].set_ylabel("akurasi diagnosis (%)")
    ax[0].set_ylim(0, 110)
    ax[0].legend(loc="upper left", fontsize=8)
    ax[0].set_title("Makin banyak gejala, makin tepat (2000 pasien simulasi)")
    ax[0].grid(axis="x", visible=False)
    bins = [i / 20 for i in range(21)]
    ax[1].hist(yakin_benar, bins=bins, color=WARNA[0], alpha=0.85,
               label=f"diagnosis benar (n = {len(yakin_benar)})", density=True)
    ax[1].hist(yakin_salah, bins=bins, color=WARNA[1], alpha=0.75,
               label=f"diagnosis salah (n = {len(yakin_salah)})", density=True)
    ax[1].set_xlabel("peluang tertinggi P(penyakit | gejala)")
    ax[1].set_ylabel("kepadatan")
    ax[1].legend(fontsize=8, loc="upper left")
    ax[1].set_title("Peluang Bayes = tingkat keyakinan sistem")
    fig.tight_layout()
    simpan(fig, "bayes_04_akurasi.png", CATATAN_SIMULASI)
    plt.close(fig)

    # ---------------- Grafik 5: matriks kebingungan ----------------
    fig, ax = plt.subplots(figsize=(7.5, 6.3))
    persen = [[v / sum(b) * 100 if sum(b) else 0.0 for v in b] for b in bingung]
    im = ax.imshow(persen, cmap="Blues", vmin=0, vmax=100)
    for i in range(nD):
        for j in range(nD):
            if persen[i][j] >= 1:
                ax.text(j, i, f"{persen[i][j]:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if persen[i][j] > 55 else "#191919")
    ax.set_xticks(range(nD), kode_p, rotation=90, fontsize=8)
    ax.set_yticks(range(nD), kode_p, fontsize=8)
    ax.set_xlabel("hasil sistem (Teorema Bayes)")
    ax.set_ylabel("penyakit sebenarnya")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="% kasus per baris")
    ax.set_title(f"Matriks kebingungan, akurasi {akurasi_b*100:.1f}%")
    fig.tight_layout()
    simpan(fig, "bayes_05_matriks_kebingungan.png", CATATAN_SIMULASI)
    plt.close(fig)

    print("\nKesimpulan: Teorema Bayes menggabungkan peluang awal dengan peluang gejala dari pakar,")
    print("sehingga sistem pakar dapat memberi peringkat penyakit yang paling mungkin dari gejala pasien.")


def main():
    hasil = bagian_a()
    bagian_b(hasil)


if __name__ == "__main__":
    main()
    if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template"):
        plt.show()
