# -*- coding: utf-8 -*-
"""
=====================================================================
 UAS MATEMATIKA INFORMATIKA II
 07. PRECISION & RECALL (evaluasi sistem temu kembali informasi)
---------------------------------------------------------------------
 Jurnal : Prabowo, T. T. (2021). Efektivitas Sistem Temu Kembali Informasi
          Perpustakaan Digital Institut Seni Indonesia (ISI) Yogyakarta
          dalam Tinjauan Recall dan Precision. Media Pustakawan, 28(1), 37-48.
 Link   : https://ejournal.perpusnas.go.id/mp/article/view/1087
 DOI    : https://doi.org/10.37014/medpus.v28i1.1087
---------------------------------------------------------------------
 Rumus:
   Precision = dokumen relevan yang terambil / seluruh dokumen yang terambil
             = TP / (TP + FP)
   Recall    = dokumen relevan yang terambil / seluruh dokumen relevan di koleksi
             = TP / (TP + FN)
   F1        = 2 * P * R / (P + R)
   P@k, R@k  = precision / recall pada k dokumen teratas
   AP        = (1/|relevan|) * SUM P@k  (k = posisi dokumen relevan)
   Rata-rata beberapa kata kunci = jumlah nilai / banyak kata kunci
---------------------------------------------------------------------
 BAGIAN A - contoh 1 kata kunci (angka SAMA dengan perhitungan_manual.md)
 BAGIAN B - simulasi perpustakaan digital 10 kata kunci + grafik
 Cara menjalankan : python main.py      (butuh matplotlib saja, TANPA numpy)
=====================================================================
"""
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
CATATAN_SIMULASI = ("Catatan: koleksi dokumen & skor relevansi adalah data SIMULASI untuk ilustrasi, "
                    "bukan data jurnal.")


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


def p_r_f(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def rata(daftar):
    return sum(daftar) / len(daftar)


def linspace(a, b, n):
    h = (b - a) / (n - 1)
    return [a + i * h for i in range(n - 1)] + [float(b)]


def kumulatif(daftar):
    """Jumlah kumulatif: [a, a+b, a+b+c, ...]."""
    hasil, s = [], 0
    for v in daftar:
        s += v
        hasil.append(s)
    return hasil


# ------------------------------------------------------------------
# BAGIAN A
# ------------------------------------------------------------------
def bagian_a():
    garis("BAGIAN A - CONTOH 1 KATA KUNCI (cocokkan dengan perhitungan_manual.md)")
    relevan = [1, 1, 0, 1, 1, 0, 1, 0, 0, 1]               # hasil 10 dokumen teratas (1 = relevan)
    total_relevan = 8                                       # dokumen relevan di seluruh koleksi
    tp = sum(relevan)
    fp = len(relevan) - tp
    fn = total_relevan - tp
    p, r, f = p_r_f(tp, fp, fn)
    print("Urutan hasil (R = relevan, N = tidak):", " ".join("R" if v else "N" for v in relevan))
    print(f"Dokumen terambil = {len(relevan)}, relevan terambil (TP) = {tp}, tidak relevan terambil (FP) = {fp}")
    print(f"Relevan di koleksi = {total_relevan}, relevan yang tidak terambil (FN) = {fn}")
    print(f"Precision = {tp}/{tp+fp} = {p:.4f}   Recall = {tp}/{tp+fn} = {r:.4f}   F1 = {f:.4f}")
    print("\nTabel P@k dan R@k:")
    print(f"{'k':>3} {'dok':>4} {'relevan s.d. k':>15} {'P@k':>8} {'R@k':>8}")
    kum = kumulatif(relevan)
    Pk = [kum[i] / (i + 1) for i in range(len(relevan))]
    Rk = [kum[i] / total_relevan for i in range(len(relevan))]
    for k in range(len(relevan)):
        print(f"{k+1:>3} {'R' if relevan[k] else 'N':>4} {kum[k]:>15d} {Pk[k]:>8.4f} {Rk[k]:>8.4f}")
    P_rel = [Pk[k] for k in range(len(relevan)) if relevan[k] == 1]
    ap = sum(P_rel) / total_relevan
    print(f"Average Precision (AP) = ({' + '.join(f'{v:.4f}' for v in P_rel)}) / {total_relevan}"
          f" = {ap:.4f}")
    titik_r = [round(i * 0.1, 1) for i in range(11)]
    interp = [max([Pk[k] for k in range(len(Rk)) if Rk[k] >= t], default=0.0) for t in titik_r]
    print("Precision terinterpolasi 11 titik recall:")
    print("   " + ", ".join(f"R={t:.1f}:{v:.4f}" for t, v in zip(titik_r, interp)))
    print(f"   rata-rata 11 titik = {rata(interp):.4f}")

    print("\nRata-rata beberapa kata kunci (cara jurnal merangkum 10 kata kunci):")
    contoh = [(0.6, 0.75), (0.9, 0.6), (1.0, 0.9)]
    for i, (pp, rr) in enumerate(contoh):
        print(f"   kata kunci {i+1}: P = {pp:.4f}, R = {rr:.4f}")
    print(f"   rata-rata P = {rata([c[0] for c in contoh]):.4f}, "
          f"rata-rata R = {rata([c[1] for c in contoh]):.4f}")
    return relevan, Pk, Rk, titik_r, interp


# ------------------------------------------------------------------
# BAGIAN B
# ------------------------------------------------------------------
KATA_KUNCI = ["desain interior", "furnitur", "pencahayaan", "tata ruang", "ergonomi",
              "warna ruang", "material", "rumah minimalis", "interior kafe", "interior kantor"]


def simulasi_koleksi(seed=8, n_dok=2000, mu_relevan=3.86):
    """Skor kecocokan dokumen untuk tiap kata kunci: relevan ~ N(mu,1), tidak relevan ~ N(0,1)."""
    rng = random.Random(seed)
    data = []
    for kk in KATA_KUNCI:
        n_rel = rng.randrange(25, 60)
        label = [1] * n_rel + [0] * (n_dok - n_rel)
        skor_rel = [rng.gauss(mu_relevan, 1) for _ in range(n_dok)]
        skor_tak = [rng.gauss(0, 1) for _ in range(n_dok)]
        skor = [a if l == 1 else b for l, a, b in zip(label, skor_rel, skor_tak)]
        data.append((kk, label, skor))
    return data


def evaluasi(label, skor, ambang):
    tp = fp = fn = tn = 0
    for l, s in zip(label, skor):
        if s >= ambang:
            if l == 1:
                tp += 1
            else:
                fp += 1
        elif l == 1:
            fn += 1
        else:
            tn += 1
    p, r, f = p_r_f(tp, fp, fn)
    acc = (tp + tn) / len(label)
    return p, r, f, acc


def kurva_pr(label, skor):
    urut = sorted(range(len(skor)), key=lambda i: -skor[i])
    rel = [label[i] for i in urut]
    kum = kumulatif(rel)
    n_rel = sum(rel)
    P = [kum[i] / (i + 1) for i in range(len(rel))]
    R = [k / n_rel for k in kum]
    ap = sum(P[i] for i in range(len(rel)) if rel[i] == 1) / n_rel
    return P, R, ap


def bagian_b(rel_m, Pk_m, Rk_m, titik_r, interp):
    garis("BAGIAN B - STUDI KASUS: EVALUASI PENCARIAN PERPUSTAKAAN DIGITAL (SIMULASI)")

    # ---- Grafik 1: contoh manual ----
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
    k = list(range(1, len(rel_m) + 1))
    ax[0].plot(k, Pk_m, marker="o", color=WARNA[0], label="P@k (precision)")
    ax[0].plot(k, Rk_m, marker="s", color=WARNA[1], label="R@k (recall)")
    for i, v in enumerate(rel_m):
        ax[0].text(k[i], 1.07, "R" if v else "N", ha="center", fontsize=9,
                   color="#191919" if v else "#c2c2c2", fontweight="bold")
    ax[0].set_ylim(0, 1.15)
    ax[0].set_xticks(k)
    ax[0].set_xlabel("k (jumlah dokumen teratas yang dibaca)")
    ax[0].set_title("Contoh manual: P@k turun, R@k naik")
    ax[0].legend(loc="lower right")
    ax[1].plot(Rk_m, Pk_m, marker="o", color=WARNA[0], label="kurva precision-recall")
    ax[1].step(titik_r, interp, where="post", color=WARNA[1], lw=1.5, label="interpolasi 11 titik")
    ax[1].set_xlabel("recall")
    ax[1].set_ylabel("precision")
    ax[1].set_xlim(0, 1.02)
    ax[1].set_ylim(0, 1.05)
    ax[1].set_title("Kurva precision-recall contoh manual")
    ax[1].legend(loc="lower left")
    simpan(fig, "pr_01_contoh_manual.png")

    data = simulasi_koleksi()
    ambang = 2.98
    print(f"Koleksi simulasi: 2000 dokumen, {len(KATA_KUNCI)} kata kunci bertema desain interior")
    print(f"Sistem mengambil dokumen dengan skor kecocokan >= {ambang}")
    print(f"{'kata kunci':<18} {'relevan':>8} {'terambil':>9} {'P':>8} {'R':>8} {'F1':>8}")
    hasil = []
    for kk, label, skor in data:
        p, r, f, acc = evaluasi(label, skor, ambang)
        hasil.append((p, r, f, acc))
        terambil = sum(1 for s in skor if s >= ambang)
        print(f"{kk:<18} {sum(label):>8d} {terambil:>9d} {p:>8.4f} {r:>8.4f} {f:>8.4f}")
    P_rata, R_rata = rata([h[0] for h in hasil]), rata([h[1] for h in hasil])
    print(f"Rata-rata: Precision = {P_rata*100:.2f}%, Recall = {R_rata*100:.2f}%  "
          "(jurnal: precision 92,37%, recall 80,79%)")

    # ---- Grafik 2: per kata kunci ----
    fig, ax = plt.subplots(figsize=(11, 4.4))
    x = list(range(len(KATA_KUNCI)))
    ax.bar([v - 0.2 for v in x], [h[0] * 100 for h in hasil], width=0.38, color=WARNA[0],
           label=f"Precision (rata-rata {P_rata*100:.1f}%, garis biru)")
    ax.bar([v + 0.2 for v in x], [h[1] * 100 for h in hasil], width=0.38, color=WARNA[1],
           label=f"Recall (rata-rata {R_rata*100:.1f}%, garis oranye)")
    ax.axhline(P_rata * 100, color=WARNA[0], lw=1)
    ax.axhline(R_rata * 100, color=WARNA[1], lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(KATA_KUNCI, rotation=25, ha="right")
    ax.set_ylim(0, 105)
    ax.set_ylabel("%")
    ax.set_title("Precision & recall per kata kunci: sistem tepat, tetapi sebagian dokumen relevan terlewat")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2)
    ax.grid(axis="x", visible=False)
    simpan(fig, "pr_02_per_kata_kunci.png", CATATAN_SIMULASI)

    # ---- Grafik 3: trade-off ambang ----
    ambang_list = linspace(0.5, 5.0, 55)
    PR = []                                     # tiap baris: rata-rata (P, R, F1, akurasi) 10 kata kunci
    for t in ambang_list:
        ev = [evaluasi(l, s, t) for _, l, s in data]
        PR.append([rata([e[i] for e in ev]) for i in range(4)])
    F1 = [baris[2] for baris in PR]
    i_best = max(range(len(F1)), key=F1.__getitem__)
    t_best = ambang_list[i_best]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.plot(ambang_list, [b[0] for b in PR], color=WARNA[0], label="Precision")
    ax.plot(ambang_list, [b[1] for b in PR], color=WARNA[1], label="Recall")
    ax.plot(ambang_list, F1, color=WARNA[2], label="F1")
    ax.axvline(ambang, color="#666666", lw=1)
    ax.text(ambang + 0.05, 0.05, f"ambang sistem {ambang}", fontsize=8, color="#666666")
    ax.axvline(t_best, color=WARNA[2], lw=1)
    ax.text(t_best - 0.05, 0.12, f"F1 maks di {t_best:.2f}", fontsize=8, ha="right", color="#191919")
    ax.set_xlabel("ambang skor kecocokan")
    ax.set_ylabel("nilai rata-rata 10 kata kunci")
    ax.set_title("Trade-off: ambang tinggi = precision naik, recall turun")
    ax.legend(loc="center left")
    simpan(fig, "pr_03_tradeoff_ambang.png", CATATAN_SIMULASI)
    print(f"Ambang dengan F1 rata-rata terbaik = {t_best:.2f} (F1 = {max(F1):.4f})")

    # ---- Grafik 4: kurva PR dua sistem ----
    data_baik = simulasi_koleksi(mu_relevan=4.6)
    fig, ax = plt.subplots(figsize=(7, 5))
    for d, nama, w in ((data, "Sistem saat ini", WARNA[0]), (data_baik, "Sistem diperbaiki", WARNA[1])):
        label = [v for _, l, _ in d for v in l]
        skor = [v for _, _, s in d for v in s]
        P, R, ap = kurva_pr(label, skor)
        ax.plot(R, P, color=w, label=f"{nama} (AP = {ap:.3f})")
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.03)
    ax.set_title("Kurva precision-recall: makin ke kanan-atas makin baik")
    ax.legend(loc="lower left")
    simpan(fig, "pr_04_kurva_pr_dua_sistem.png", CATATAN_SIMULASI)

    # ---- Grafik 5: akurasi menyesatkan ----
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.plot(ambang_list, [b[3] for b in PR], color=WARNA[6], label="Akurasi")
    ax.plot(ambang_list, [b[1] for b in PR], color=WARNA[1], label="Recall")
    ax.set_xlabel("ambang skor kecocokan")
    ax.set_ylabel("nilai")
    ax.set_ylim(0, 1.05)
    ax.set_title("Saat recall anjlok (ambang > 3), akurasi tetap ~98%: akurasi menyesatkan")
    ax.legend(loc="lower left")
    simpan(fig, "pr_05_akurasi_menyesatkan.png", CATATAN_SIMULASI)

    print("\nKesimpulan: precision mengukur ketepatan hasil yang ditampilkan, recall mengukur")
    print("kelengkapan. Keduanya diperlukan karena koleksi perpustakaan sangat tidak seimbang")
    print("(dokumen relevan sedikit), sehingga akurasi biasa tidak informatif.")


def main():
    hasil = bagian_a()
    bagian_b(*hasil)


if __name__ == "__main__":
    main()
    if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template"):
        plt.show()
