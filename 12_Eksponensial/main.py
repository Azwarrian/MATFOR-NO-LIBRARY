# -*- coding: utf-8 -*-
"""
=====================================================================
 UAS MATEMATIKA INFORMATIKA II
 12. EKSPONENSIAL  (Single Exponential Smoothing untuk peramalan penjualan)
---------------------------------------------------------------------
 Jurnal : Reskianto, D., Barata, M. A., & Sahri. (2023). Forecasting Metode
          Single Exponential Smoothing dalam Meramalkan Penjualan Barang.
          Jurnal Informatika Polinema (JIP), 9(4), 435-444.
 Link   : https://jurnal.polinema.ac.id/index.php/jip/article/view/3966
 DOI    : https://doi.org/10.33795/jip.v9i4.1405
---------------------------------------------------------------------
 Rumus:
   F(t+1) = alpha x X(t) + (1 - alpha) x F(t),   F(1) = X(1),  0 < alpha < 1
   Jika diuraikan:
   F(t+1) = alpha X(t) + alpha(1-alpha) X(t-1) + alpha(1-alpha)^2 X(t-2) + ...
   -> bobot data lama meluruh secara EKSPONENSIAL: w_k = alpha (1 - alpha)^k
   Galat  e(t) = X(t) - F(t)   (dihitung mulai t = 2)
   MAD  = rata-rata |e|
   MSE  = rata-rata e^2
   MAPE = rata-rata |e| / X x 100%      (alpha terbaik = MAPE terkecil)
---------------------------------------------------------------------
 BAGIAN A - contoh 8 bulan, alpha = 0.3 (angka SAMA dengan perhitungan_manual.md)
 BAGIAN B - 4 produk, Jan 2019 - Jan 2023 (data simulasi) + grafik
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
CATATAN_SIMULASI = ("Catatan: penjualan bulanan adalah data SIMULASI (Jan 2019 - Jan 2023) yang dibuat "
                    "mirip hasil jurnal, bukan data asli toko.")
ALPHA_LIST = [round(i / 10, 1) for i in range(1, 10)]       # 0.1, 0.2, ..., 0.9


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


def rata(daftar):
    return sum(daftar) / len(daftar)


def ses(x, alpha):
    """F[t] = ramalan untuk periode t (indeks 0), F[n] = ramalan periode berikutnya."""
    F = [0.0] * (len(x) + 1)
    F[0] = float(x[0])
    for t in range(len(x)):
        F[t + 1] = alpha * x[t] + (1 - alpha) * F[t]
    return F


def galat(x, F):
    e = [x[t] - F[t] for t in range(1, len(x))]
    mad = rata([abs(v) for v in e])
    mse = rata([v ** 2 for v in e])
    mape = rata([abs(v) / x[t + 1] for t, v in enumerate(e)]) * 100
    return e, mad, mse, mape


# ------------------------------------------------------------------
# BAGIAN A
# ------------------------------------------------------------------
X_MANUAL = [20, 24, 22, 26, 23, 25, 21, 24]
ALPHA_MANUAL = 0.3


def bagian_a():
    garis("BAGIAN A - SES 8 BULAN, ALPHA = 0.3 (cocokkan dengan perhitungan_manual.md)")
    x = [float(v) for v in X_MANUAL]
    a = ALPHA_MANUAL
    F = ses(x, a)
    print(f"Data penjualan X = {X_MANUAL}, alpha = {a}, F1 = X1 = {x[0]:.0f}")
    print(" t   X(t)   F(t)                                   e = X - F     |e|      e^2     |e|/X")
    for t in range(len(x)):
        if t == 0:
            print(f" 1   {x[0]:4.0f}   {F[0]:.6f} (= X1)")
            continue
        rumus = f"{a}x{x[t-1]:.0f} + {1-a:.1f}x{F[t-1]:.6f}"
        e = x[t] - F[t]
        print(f"{t+1:2d}   {x[t]:4.0f}   {F[t]:.6f} = {rumus:28s}  {e:9.6f}  {abs(e):.6f}  "
              f"{e*e:9.6f}  {abs(e)/x[t]:.6f}")
    n = len(x)
    print(f"Ramalan bulan ke-9: F9 = {a}x{x[-1]:.0f} + {1-a:.1f}x{F[n-1]:.6f} = {F[n]:.6f}")
    e, mad, mse, mape = galat(x, F)
    jum_abs = sum(abs(v) for v in e)
    jum_kuad = sum(v ** 2 for v in e)
    jum_rel = sum(abs(v) / x[t + 1] for t, v in enumerate(e))
    print(f"\nJumlah |e| = {jum_abs:.6f}  -> MAD  = {jum_abs:.6f} / {len(e)} = {mad:.6f}")
    print(f"Jumlah e^2 = {jum_kuad:.6f}  -> MSE  = {jum_kuad:.6f} / {len(e)} = {mse:.6f}")
    print(f"Jumlah |e|/X = {jum_rel:.6f} -> MAPE = {jum_rel:.6f} / "
          f"{len(e)} x 100% = {mape:.4f}%")
    print("\nBobot eksponensial w_k = alpha (1 - alpha)^k untuk alpha = 0.3:")
    w = [a * (1 - a) ** k for k in range(len(x))]
    for k, wk in enumerate(w):
        print(f"   k = {k}: 0.3 x 0.7^{k} = {wk:.6f}   (dikalikan ke X bulan ke-{len(x)-k})")
    sisa = (1 - a) ** len(x)
    print(f"   sisa bobot untuk F1 = 0.7^{len(x)} = {sisa:.6f};  jumlah semua bobot = {sum(w) + sisa:.6f}")
    cek = sum(w[k] * x[len(x) - 1 - k] for k in range(len(x))) + sisa * x[0]
    print(f"   cek: jumlah bobot x data = {cek:.6f} (sama dengan F9)")
    print("\nMAPE untuk alpha lain (data yang sama):")
    for al in ALPHA_LIST:
        print(f"   alpha {al:.1f}: MAPE = {galat(x, ses(x, al))[3]:.4f}%  F9 = {ses(x, al)[-1]:.4f}")
    return x, F, w


# ------------------------------------------------------------------
# BAGIAN B
# ------------------------------------------------------------------
PRODUK = {   # nama: (seed, level rata-rata, sd acak, sd perubahan level)  -> data simulasi
    "Kasur": (2166, 22, 3.6, 1.2),       # seed dipilih agar hasil mirip angka jurnal
    "Lemari": (14536, 19, 3.4, 0.75),
    "Meja": (33268, 21, 3.9, 1.2),
    "Kursi": (4, 30, 4.5, 1.2),
}
JURNAL = {"Kasur": (0.3, 23.65, 3.18, 18.97, 14.68), "Lemari": (0.2, 18.35, 2.90, 12.35, 16.60),
          "Meja": (0.3, 25.80, 3.04, 14.20, 17.44)}
BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]


def data_produk(seed, L, se, sh, n=49):
    rng = random.Random(seed)
    mu, s = [], 0.0
    for _ in range(n):                                   # level berjalan acak (random walk)
        s += rng.gauss(0, sh)
        mu.append(L + s)
    m = rata(mu)
    mu = [v - m + L for v in mu]
    return [max(float(round(v + rng.gauss(0, se))), 1.0) for v in mu]


def bagian_b(x_m, F_m, w_m):
    garis("BAGIAN B - STUDI KASUS: PERAMALAN PENJUALAN 4 PRODUK (DATA SIMULASI)")
    n = 49
    label_bulan = [f"{BULAN[i % 12]} {2019 + i // 12}" for i in range(n + 1)]
    hasil = {}
    for nama, (seed, L, se, sh) in PRODUK.items():
        x = data_produk(seed, L, se, sh, n)
        tabel = []
        for a in ALPHA_LIST:
            F = ses(x, a)
            _, mad, mse, mape = galat(x, F)
            tabel.append((a, mad, mse, mape, F[-1]))
        terbaik = min(range(len(tabel)), key=lambda i: tabel[i][3])
        a_best = tabel[terbaik][0]
        naif = galat(x, [x[0]] + x)[3]                     # ramalan = penjualan bulan lalu
        ma3 = [None] + [rata(x[max(0, t - 3):t]) for t in range(1, n)]
        mape_ma3 = rata([abs(x[t] - ma3[t]) / x[t] for t in range(3, n)]) * 100
        hasil[nama] = dict(x=x, tabel=tabel, a=a_best, F=ses(x, a_best), naif=naif, ma3=mape_ma3,
                           mape_min=min(b[3] for b in tabel))
        j = JURNAL.get(nama)
        tb = tabel[terbaik]
        print(f"{nama:7s}: alpha terbaik {a_best:.1f} | MAD {tb[1]:.2f} MSE {tb[2]:.2f} "
              f"MAPE {tb[3]:.2f}% | ramalan {label_bulan[n]} = {tb[4]:.2f}"
              + (f"   (jurnal: alpha {j[0]}, ramalan {j[1]}, MAPE {j[4]}%)" if j else "   (jurnal: -)"))
    print("\nPerbandingan MAPE dengan metode sederhana:")
    for nama, h in hasil.items():
        print(f"   {nama:7s}: naif (bulan lalu) {h['naif']:.2f}% | rata-rata 3 bulan {h['ma3']:.2f}% | "
              f"SES alpha {h['a']:.1f} {h['mape_min']:.2f}%")

    # ---------------- Grafik 1: contoh manual ----------------
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.2))
    t = list(range(1, len(x_m) + 1))
    ax[0].plot(t, x_m, marker="o", color=ABU, label="penjualan aktual X(t)")
    ax[0].plot(range(1, len(x_m) + 2), F_m, marker="o", color=WARNA[0], label="ramalan F(t), α = 0,3")
    ax[0].scatter([len(x_m) + 1], [F_m[-1]], s=90, color=WARNA[1], zorder=4, label="ramalan bulan ke-9")
    ax[0].annotate(f"F9 = {F_m[-1]:.4f}", (len(x_m) + 1, F_m[-1]), xytext=(-40, -28),
                   textcoords="offset points", fontsize=9)
    ax[0].set_xlabel("bulan ke-t")
    ax[0].set_ylabel("unit terjual")
    ax[0].set_xticks(range(1, len(x_m) + 2))
    ax[0].legend(loc="upper left", fontsize=8)
    ax[0].set_ylim(19, 28)
    ax[0].set_title("Ramalan lebih halus daripada data aktual")
    k = list(range(len(w_m)))
    ax[1].bar(k, w_m, color=WARNA[0], width=0.6)
    for kk, wv in zip(k, w_m):
        ax[1].text(kk, wv + 0.006, f"{wv:.4f}", ha="center", fontsize=8)
    ax[1].set_xticks(k, [f"X{len(x_m)-kk}" for kk in k])
    ax[1].set_xlabel("data yang dipakai untuk F9 (makin ke kanan makin lama)")
    ax[1].set_ylabel("bobot  α(1 − α)^k")
    ax[1].set_title("Bobot data lama meluruh eksponensial (α = 0,3)")
    ax[1].grid(axis="x", visible=False)
    fig.tight_layout()
    simpan(fig, "eks_01_contoh_manual.png")
    plt.close(fig)

    # ---------------- Grafik 2: bobot untuk berbagai alpha ----------------
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    k = list(range(0, 16))
    for a, c in zip([0.1, 0.3, 0.5, 0.9], [WARNA[0], WARNA[1], WARNA[2], WARNA[3]]):
        ax.plot(k, [a * (1 - a) ** kk for kk in k], marker="o", ms=4, color=c, label=f"α = {a}")
    ax.set_xlabel("umur data k (bulan yang lalu)")
    ax.set_ylabel("bobot  α(1 − α)^k")
    ax.legend()
    ax.set_title("α besar = cepat 'melupakan' data lama; α kecil = memakai banyak data (lebih halus)")
    fig.tight_layout()
    simpan(fig, "eks_02_bobot_eksponensial.png")
    plt.close(fig)

    # ---------------- Grafik 3: peramalan 4 produk ----------------
    fig, ax = plt.subplots(2, 2, figsize=(13, 7), sharex=True)
    for a_i, (nama, h) in enumerate(hasil.items()):
        axx = ax.ravel()[a_i]
        axx.plot(range(n), h["x"], color=ABU, lw=1.5, label="aktual")
        axx.plot(range(n + 1), h["F"], color=WARNA[0], label=f"SES α = {h['a']:.1f}")
        axx.scatter([n], [h["F"][-1]], color=WARNA[1], s=60, zorder=4, label=f"ramalan {label_bulan[n]}")
        axx.annotate(f"{h['F'][-1]:.2f}", (n, h["F"][-1]), xytext=(-12, 10), textcoords="offset points",
                     fontsize=9, ha="right")
        axx.set_title(f"{nama}: α terbaik {h['a']:.1f}, MAPE {h['mape_min']:.2f}%")
        axx.set_ylabel("unit / bulan")
        axx.legend(loc="upper left", fontsize=8, ncol=3)
        axx.set_ylim(0, max(h["x"]) * 1.3)
    for axx in ax[1]:
        axx.set_xticks(range(0, n + 1, 6), [label_bulan[i] for i in range(0, n + 1, 6)], rotation=30)
    fig.tight_layout()
    simpan(fig, "eks_03_peramalan_4_produk.png", CATATAN_SIMULASI)
    plt.close(fig)

    # ---------------- Grafik 4: MAPE vs alpha ----------------
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for a_i, (nama, h) in enumerate(hasil.items()):
        mape_list = [b[3] for b in h["tabel"]]
        ax.plot(ALPHA_LIST, mape_list, marker="o", ms=4, color=WARNA[a_i], label=nama)
        i_b = min(range(len(mape_list)), key=mape_list.__getitem__)
        ax.scatter([ALPHA_LIST[i_b]], [mape_list[i_b]], s=140, facecolor="none",
                   edgecolor="#191919", linewidth=1.4, zorder=4)
    ax.set_xlabel("α (konstanta pemulusan)")
    ax.set_ylabel("MAPE (%)")
    ax.set_xticks(ALPHA_LIST)
    ax.legend(ncol=4, loc="upper left")
    ax.set_title("Memilih α: MAPE terkecil (lingkaran hitam) seperti di jurnal")
    fig.tight_layout()
    simpan(fig, "eks_04_mape_vs_alpha.png", CATATAN_SIMULASI)
    plt.close(fig)

    # ---------------- Grafik 5: respons alpha & perbandingan metode ----------------
    rng = random.Random(7)
    langkah = [(20 if i < 20 else 30) + rng.gauss(0, 2.5) for i in range(40)]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.3, 1]})
    ax[0].plot(range(40), langkah, color=ABU, lw=1.5, label="penjualan (naik di bulan 20)")
    for a, c in zip([0.1, 0.3, 0.9], [WARNA[0], WARNA[1], WARNA[2]]):
        ax[0].plot(range(41), ses(langkah, a), color=c, label=f"SES α = {a}")
    ax[0].set_xlabel("bulan")
    ax[0].set_ylabel("unit")
    ax[0].legend(fontsize=8, loc="upper left")
    ax[0].set_title("α kecil: halus tapi lambat; α besar: cepat tapi ikut acak")
    nama_p = list(hasil)
    lebar = 0.26
    for m_i, (kunci, lbl, c) in enumerate([("naif", "naif (bulan lalu)", ABU),
                                           ("ma3", "rata-rata 3 bulan", WARNA[3]),
                                           ("mape_min", "SES α terbaik", WARNA[0])]):
        vals = [hasil[p][kunci] for p in nama_p]
        xs = [i + (m_i - 1) * lebar for i in range(len(nama_p))]
        ax[1].bar(xs, vals, width=lebar - 0.03, color=c, label=lbl)
        for xx, v in zip(xs, vals):
            ax[1].text(xx, v + 0.3, f"{v:.1f}", ha="center", fontsize=7)
    ax[1].set_xticks(range(len(nama_p)), nama_p)
    ax[1].set_ylabel("MAPE (%)")
    ax[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    ax[1].set_title("SES jauh lebih baik dari metode naif,\nsetara atau lebih baik dari rata-rata 3 bulan")
    ax[1].grid(axis="x", visible=False)
    fig.tight_layout()
    simpan(fig, "eks_05_respons_alpha_dan_perbandingan.png", CATATAN_SIMULASI)
    plt.close(fig)

    print("\nKesimpulan: pemulusan eksponensial memberi bobot alpha(1-alpha)^k yang meluruh")
    print("eksponensial, sehingga ramalan mengikuti pola penjualan tetapi tidak ikut naik-turun acak.")


def main():
    x, F, w = bagian_a()
    bagian_b(x, F, w)


if __name__ == "__main__":
    main()
    if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template"):
        plt.show()
