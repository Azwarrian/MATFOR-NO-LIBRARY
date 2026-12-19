# -*- coding: utf-8 -*-
"""
=====================================================================
 UAS MATEMATIKA INFORMATIKA II
 17. BILANGAN DISKRIT  (variabel acak diskrit: distribusi Poisson & antrian)
---------------------------------------------------------------------
 Jurnal : Suryowati, K., Titah JP, M., & Sari, E. P. (2018). Aplikasi Model
          Antrian pada Optimalisasi Pelayanan PT KAI Stasiun Lempuyangan
          Yogyakarta. Epsilon: Jurnal Matematika Murni dan Terapan, 12(1), 11-20.
 Link   : https://ppjp.ulm.ac.id/journals/index.php/epsilon/article/view/201
 DOI    : https://doi.org/10.20527/epsilon.v12i1.201
---------------------------------------------------------------------
 Bilangan/variabel acak DISKRIT = nilainya hanya 0, 1, 2, ... (dapat dicacah),
 misalnya banyak penumpang yang datang ke loket dalam 5 menit.
 Rumus:
   Poisson   : P(X = k) = e^(-lambda) lambda^k / k!,  E[X] = Var[X] = lambda
   Uji chi-kuadrat: chi2 = SUM (O - E)^2 / E,  db = kelompok - 1 - 1
   M/M/1     : rho = lambda/mu, P_n = (1 - rho) rho^n (n = 0,1,2,... diskrit),
               L = rho/(1-rho), Lq = rho^2/(1-rho), W = 1/(mu-lambda), Wq = lambda/(mu(mu-lambda))
   M/M/c     : r = lambda/mu, rho = r/c,
               P0 = [ SUM_{n=0}^{c-1} r^n/n! + r^c / (c! (1-rho)) ]^(-1)
               Lq = P0 r^c rho / (c! (1-rho)^2), Wq = Lq/lambda, W = Wq + 1/mu, L = lambda W
---------------------------------------------------------------------
 BAGIAN A - contoh hitungan (angka SAMA dengan perhitungan_manual.md)
 BAGIAN B - simulasi antrian loket tiket (data SIMULASI) + grafik
 Cara menjalankan : python main.py      (butuh matplotlib saja, TANPA numpy)
=====================================================================
"""
import os
import sys
import math
import random
from bisect import bisect_right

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
CATATAN_SIMULASI = ("Catatan: kedatangan dan pelayanan adalah data SIMULASI (lambda = 36/jam, mu = 40/jam), "
                    "bukan data hasil pengamatan jurnal.")
LAMBDA_JAM = 36.0          # penumpang per jam (= 3 per 5 menit)
MU_JAM = 40.0              # dilayani per jam per loket (rata-rata 1,5 menit)
O_AMATAN = [2, 7, 11, 12, 9, 5, 4]        # frekuensi k = 0,1,2,3,4,5,>=6 dari 50 interval 5 menit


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


def varians(daftar):
    m = rata(daftar)
    return sum((v - m) ** 2 for v in daftar) / len(daftar)


def kumulatif(daftar):
    hasil, s = [], 0.0
    for v in daftar:
        s += v
        hasil.append(s)
    return hasil


def poisson_pmf(k, lam):
    return math.exp(-lam) * lam ** k / math.factorial(k)


def mmc(lam, mu, c):
    r = lam / mu
    rho = r / c
    if rho >= 1:
        return dict(rho=rho, P0=0.0, Lq=math.inf, Wq=math.inf, W=math.inf, L=math.inf)
    jumlah = sum(r ** n / math.factorial(n) for n in range(c))
    ekor = r ** c / (math.factorial(c) * (1 - rho))
    P0 = 1 / (jumlah + ekor)
    Lq = P0 * r ** c * rho / (math.factorial(c) * (1 - rho) ** 2)
    Wq = Lq / lam
    W = Wq + 1 / mu
    L = lam * W
    return dict(rho=rho, P0=P0, Lq=Lq, Wq=Wq, W=W, L=L, r=r, jumlah=jumlah, ekor=ekor)


def pn_mmc(n, lam, mu, c, P0):
    r = lam / mu
    if n < c:
        return P0 * r ** n / math.factorial(n)
    return P0 * r ** n / (math.factorial(c) * c ** (n - c))


# ------------------------------------------------------------------
# BAGIAN A
# ------------------------------------------------------------------
def bagian_a():
    garis("BAGIAN A - CONTOH HITUNGAN (cocokkan dengan perhitungan_manual.md)")
    lam5 = 3.0
    print(f"(1) Distribusi Poisson, lambda = {lam5} penumpang per 5 menit")
    print(f"    e^(-3) = {math.exp(-3):.6f}")
    pmf = []
    for k in range(6):
        p = poisson_pmf(k, lam5)
        pmf.append(p)
        print(f"    P(X = {k}) = e^-3 x 3^{k} / {k}! = {math.exp(-3):.6f} x {3**k} / {math.factorial(k)} = {p:.6f}")
    p6 = 1 - sum(pmf)
    print(f"    P(X >= 6) = 1 - (jumlah P(0..5) = {sum(pmf):.6f}) = {p6:.6f}")
    print(f"    P(X <= 2) = {pmf[0]:.6f} + {pmf[1]:.6f} + {pmf[2]:.6f} = {sum(pmf[:3]):.6f}")
    print(f"    P(X > 4) = 1 - {sum(pmf[:5]):.6f} = {1 - sum(pmf[:5]):.6f}")

    print("\n(2) Uji kecocokan Poisson, 50 interval 5 menit:")
    O = O_AMATAN[:]
    n = sum(O)
    jum_kO = sum(k * o for k, o in enumerate(O))
    lam_hat = jum_kO / n
    print(f"    O = {O} (k = 0..5, >=6), n = {n}, jumlah k x O = {jum_kO} "
          f"(k >= 6 dihitung 6) -> lambda topi = {lam_hat:.4f}")
    p = [poisson_pmf(i, lam_hat) for i in range(6)]
    p.append(1 - sum(p))
    E = [n * v for v in p]
    for i in range(7):
        print(f"    k = {i if i < 6 else '>=6'}: p = {p[i]:.6f}, E = 50 x p = {E[i]:.4f}, O = {O[i]}")
    kelompok = [[0, 1], [2], [3], [4], [5, 6]]
    nama_k = ["0-1", "2", "3", "4", ">=5"]
    chi2 = 0.0
    Og, Eg = [], []
    for nm, g in zip(nama_k, kelompok):
        o, e = sum(O[i] for i in g), sum(E[i] for i in g)
        suku = (o - e) ** 2 / e
        chi2 += suku
        Og.append(o)
        Eg.append(e)
        print(f"    kelompok {nm:>3s}: O = {o:2d}, E = {e:.4f}, (O-E)^2/E = ({o} - {e:.4f})^2 / {e:.4f} = {suku:.6f}")
    db = len(kelompok) - 1 - 1
    print(f"    chi-kuadrat = {chi2:.6f}, db = {len(kelompok)} - 1 - 1 = {db}, nilai kritis 5% = 7.815")
    print(f"    -> {chi2:.4f} < 7.815, data cocok dengan distribusi Poisson")

    print(f"\n(3) Antrian loket: lambda = {LAMBDA_JAM:.0f}/jam, mu = {MU_JAM:.0f}/jam")
    lam, mu = LAMBDA_JAM, MU_JAM
    rho = lam / mu
    print(f"    M/M/1: rho = {lam:.0f}/{mu:.0f} = {rho:.2f}")
    print(f"           P0 = 1 - rho = {1-rho:.2f}; P1 = (1-rho) rho = {(1-rho)*rho:.4f}; "
          f"P2 = (1-rho) rho^2 = {(1-rho)*rho**2:.4f}")
    print(f"           L = rho/(1-rho) = {rho/(1-rho):.4f}; Lq = rho^2/(1-rho) = {rho**2/(1-rho):.4f}")
    print(f"           W = 1/(mu-lambda) = 1/{mu-lam:.0f} = {1/(mu-lam):.4f} jam = {60/(mu-lam):.2f} menit")
    print(f"           Wq = lambda/(mu(mu-lambda)) = {lam:.0f}/({mu:.0f}x{mu-lam:.0f}) = {lam/(mu*(mu-lam)):.4f} jam"
          f" = {60*lam/(mu*(mu-lam)):.2f} menit")
    h2 = mmc(lam, mu, 2)
    print(f"    M/M/2: r = lambda/mu = {h2['r']:.2f}, rho = r/2 = {h2['rho']:.2f}")
    print(f"           P0 = [1 + {h2['r']:.2f} + {h2['r']:.2f}^2/(2! x (1-{h2['rho']:.2f}))]^-1 = "
          f"[{h2['jumlah']:.6f} + {h2['ekor']:.6f}]^-1 = {h2['P0']:.6f}")
    print(f"           Lq = P0 r^2 rho / (2! (1-rho)^2) = {h2['P0']:.6f} x {h2['r']**2:.4f} x {h2['rho']:.2f} / "
          f"(2 x {(1-h2['rho'])**2:.4f}) = {h2['Lq']:.6f}")
    print(f"           Wq = Lq/lambda = {h2['Wq']:.6f} jam = {h2['Wq']*60:.4f} menit")
    print(f"           W = Wq + 1/mu = {h2['W']:.6f} jam = {h2['W']*60:.4f} menit")
    print(f"           L = lambda W = {h2['L']:.6f}")
    return dict(pmf=pmf + [p6], O=O, E=E, Og=Og, Eg=Eg, nama_k=nama_k, chi2=chi2, lam_hat=lam_hat)


# ------------------------------------------------------------------
# BAGIAN B
# ------------------------------------------------------------------
def simulasi(lam, mu, c, jam, seed):
    """Simulasi antrian FIFO dengan c loket. Waktu dalam jam."""
    rng = random.Random(seed)
    n = int(lam * jam * 1.2) + 100
    jeda = [rng.expovariate(lam) for _ in range(n)]        # selang antar-kedatangan ~ Eksponensial
    datang = [t for t in kumulatif(jeda) if t < jam]
    layan = [rng.expovariate(mu) for _ in datang]          # lama pelayanan ~ Eksponensial
    bebas = [0.0] * c                                      # kapan tiap loket bebas
    mulai = []
    for t, s in zip(datang, layan):
        j = min(range(c), key=bebas.__getitem__)           # loket yang paling cepat bebas
        m = max(t, bebas[j])
        mulai.append(m)
        bebas[j] = m + s
    selesai = [m + s for m, s in zip(mulai, layan)]
    return datang, mulai, selesai


def jumlah_dalam_sistem(datang, selesai, t_grid):
    d, s = sorted(datang), sorted(selesai)
    return [bisect_right(d, t) - bisect_right(s, t) for t in t_grid]


def bagian_b(hasil_a):
    garis("BAGIAN B - STUDI KASUS: LOKET TIKET STASIUN (DATA SIMULASI)")
    lam, mu = LAMBDA_JAM, MU_JAM
    JAM = 10000
    hasil = {}
    for c in (1, 2, 3):
        d, m, s = simulasi(lam, mu, c, JAM, seed=c)
        wq = rata([b - a for a, b in zip(d, m)]) * 60
        w = rata([b - a for a, b in zip(d, s)]) * 60
        teori = mmc(lam, mu, c)
        hasil[c] = dict(d=d, m=m, s=s, wq=wq, w=w, teori=teori)
        print(f"   {c} loket: Wq simulasi {wq:6.2f} menit (teori {teori['Wq']*60:6.2f}) | "
              f"W simulasi {w:6.2f} menit (teori {teori['W']*60:6.2f}) | rho = {teori['rho']:.2f}")
    # cek kedatangan per 5 menit = Poisson
    d1 = hasil[1]["d"]
    hitung = [0] * (JAM * 12)
    for t in d1:
        hitung[int(t * 12)] += 1
    print(f"   Kedatangan per 5 menit (simulasi {len(hitung)} interval): rata-rata {rata(hitung):.4f}, "
          f"varians {varians(hitung):.4f} (Poisson: keduanya = 3)")
    # biaya
    BIAYA_LOKET = 50_000
    BIAYA_TUNGGU = 30_000
    biaya = {}
    for c in (1, 2, 3, 4):
        t = mmc(lam, mu, c)
        biaya[c] = (c * BIAYA_LOKET, BIAYA_TUNGGU * t["L"], c * BIAYA_LOKET + BIAYA_TUNGGU * t["L"])
        print(f"   biaya per jam {c} loket: loket Rp{biaya[c][0]:,.0f} + menunggu Rp{biaya[c][1]:,.0f} "
              f"= Rp{biaya[c][2]:,.0f}".replace(",", "."))
    c_opt = min(biaya, key=lambda c: biaya[c][2])
    print(f"   -> jumlah loket optimal = {c_opt} (sama dengan kesimpulan jurnal: M/M/2)")

    # ---------------- Grafik 1: PMF Poisson ----------------
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.2))
    kk = list(range(0, 12))
    pk = [poisson_pmf(k, 3.0) for k in kk]
    warna = [WARNA[0] if k <= 2 else ABU for k in kk]
    ax[0].bar(kk, pk, color=warna, width=0.7)
    for k, v in zip(kk[:7], pk[:7]):
        ax[0].text(k, v + 0.005, f"{v:.4f}", ha="center", fontsize=8)
    ax[0].set_xticks(kk)
    ax[0].set_xlabel("banyak penumpang datang dalam 5 menit (k)")
    ax[0].set_ylabel("P(X = k)")
    ax[0].set_title(f"Poisson λ = 3: P(X ≤ 2) = {sum(pk[:3]):.4f} (biru)")
    ax[0].grid(axis="x", visible=False)
    ax[1].step(kk, kumulatif(pk), where="post", color=WARNA[0])
    ax[1].scatter(kk, kumulatif(pk), color=WARNA[0], s=18, zorder=3)
    ax[1].set_xticks(kk)
    ax[1].set_ylim(0, 1.05)
    ax[1].set_xlabel("k")
    ax[1].set_ylabel("P(X ≤ k)")
    ax[1].set_title("Fungsi distribusi kumulatif (bertangga karena diskrit)")
    fig.tight_layout()
    simpan(fig, "disk_01_distribusi_poisson.png")
    plt.close(fig)

    # ---------------- Grafik 2: uji kecocokan ----------------
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.2))
    x = list(range(len(hasil_a["nama_k"])))
    ax[0].bar([v - 0.2 for v in x], hasil_a["Og"], width=0.38, color=ABU, label="O (amatan)")
    ax[0].bar([v + 0.2 for v in x], hasil_a["Eg"], width=0.38, color=WARNA[0], label="E (Poisson λ = 3)")
    ax[0].set_xticks(x, hasil_a["nama_k"])
    ax[0].set_xlabel("banyak kedatangan per 5 menit (dikelompokkan)")
    ax[0].set_ylabel("frekuensi (dari 50 interval)")
    ax[0].legend(fontsize=8, loc="upper right")
    ax[0].set_title(f"Contoh manual: χ² = {hasil_a['chi2']:.4f} < 7,815 → Poisson")
    ax[0].grid(axis="x", visible=False)
    kk = list(range(0, 13))
    frek = [0] * 13
    for h in hitung:
        frek[min(h, 12)] += 1
    frek = [f / len(hitung) for f in frek]
    ax[1].bar([k - 0.2 for k in kk], frek, width=0.38, color=ABU, label=f"simulasi ({len(hitung)} interval)")
    ax[1].bar([k + 0.2 for k in kk], [poisson_pmf(k, 3.0) for k in kk], width=0.38, color=WARNA[0],
              label="rumus Poisson")
    ax[1].set_xticks(kk)
    ax[1].set_xlabel("banyak kedatangan per 5 menit")
    ax[1].set_ylabel("peluang")
    ax[1].legend(fontsize=8)
    ax[1].set_title(f"Rata-rata {rata(hitung):.3f} ≈ varians {varians(hitung):.3f} ≈ λ = 3")
    ax[1].grid(axis="x", visible=False)
    fig.tight_layout()
    simpan(fig, "disk_02_uji_kecocokan_poisson.png", CATATAN_SIMULASI)
    plt.close(fig)

    # ---------------- Grafik 3: jumlah orang dalam sistem ----------------
    fig, ax = plt.subplots(figsize=(12, 4.2))
    t_grid = [100 + 4 * i / 1999 for i in range(2000)]          # jendela 4 jam
    for c, w in [(1, WARNA[1]), (2, WARNA[0])]:
        n_sys = jumlah_dalam_sistem(hasil[c]["d"], hasil[c]["s"], t_grid)
        ax.step([(t - 100) * 60 for t in t_grid], n_sys, where="post", color=w, lw=1.3,
                label=f"{c} loket (M/M/{c}), rata-rata teori L = {hasil[c]['teori']['L']:.2f}")
    ax.set_xlabel("menit")
    ax.set_ylabel("orang di loket (antre + dilayani)")
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    ax.set_title("Banyak orang dalam sistem (bilangan bulat 0, 1, 2, ...) selama 4 jam ramai")
    fig.tight_layout()
    simpan(fig, "disk_03_orang_dalam_sistem.png", CATATAN_SIMULASI)
    plt.close(fig)

    # ---------------- Grafik 4: kinerja ----------------
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    cs = [1, 2, 3]
    x = [0, 1, 2]
    ax[0].bar([v - 0.2 for v in x], [hasil[c]["teori"]["Wq"] * 60 for c in cs], width=0.38, color=WARNA[0],
              label="teori")
    ax[0].bar([v + 0.2 for v in x], [hasil[c]["wq"] for c in cs], width=0.38, color=ABU,
              label=f"simulasi {JAM} jam")
    for xx, c in zip(x, cs):
        ax[0].text(xx - 0.2, hasil[c]["teori"]["Wq"] * 60 + 0.3, f"{hasil[c]['teori']['Wq']*60:.2f}",
                   ha="center", fontsize=8)
        ax[0].text(xx + 0.2, hasil[c]["wq"] + 0.3, f"{hasil[c]['wq']:.2f}", ha="center", fontsize=8)
    ax[0].set_xticks(x, ["1 loket\n(M/M/1)", "2 loket\n(M/M/2)", "3 loket\n(M/M/3)"])
    ax[0].set_ylabel("rata-rata waktu antre Wq (menit)")
    ax[0].legend(fontsize=8)
    ax[0].set_title("Menambah 1 loket: antre 13,5 menit → 0,4 menit")
    ax[0].grid(axis="x", visible=False)
    n = list(range(0, 16))
    p1 = [(1 - lam / mu) * (lam / mu) ** k for k in n]
    t2 = mmc(lam, mu, 2)
    p2 = [pn_mmc(k, lam, mu, 2, t2["P0"]) for k in n]
    ax[1].bar([k - 0.2 for k in n], p1, width=0.38, color=WARNA[1], label="M/M/1: Pₙ = (1−ρ)ρⁿ")
    ax[1].bar([k + 0.2 for k in n], p2, width=0.38, color=WARNA[0], label="M/M/2")
    ax[1].set_xticks(n)
    ax[1].set_xlabel("n = banyak orang dalam sistem")
    ax[1].set_ylabel("Pₙ")
    ax[1].legend(fontsize=8)
    ax[1].set_title("Distribusi diskrit banyak orang dalam sistem")
    ax[1].grid(axis="x", visible=False)
    fig.tight_layout()
    simpan(fig, "disk_04_kinerja_antrian.png", CATATAN_SIMULASI)
    plt.close(fig)

    # ---------------- Grafik 5: biaya ----------------
    fig, ax = plt.subplots(figsize=(9, 4.4))
    cs = list(biaya)
    b_l = [biaya[c][0] / 1000 for c in cs]
    b_t = [biaya[c][1] / 1000 for c in cs]
    ax.bar(cs, b_l, color=ABU, width=0.55, label="biaya petugas loket", edgecolor="white", linewidth=2)
    ax.bar(cs, b_t, bottom=b_l, color=WARNA[1], width=0.55, label="biaya waktu menunggu pelanggan",
           edgecolor="white", linewidth=2)
    for c, a, b in zip(cs, b_l, b_t):
        ax.text(c, a + b + 5, f"Rp{(a+b):.0f} rb", ha="center", fontsize=9,
                fontweight="bold" if c == c_opt else "normal")
    ax.set_xticks(cs, [f"{c} loket" for c in cs])
    ax.set_ylabel("biaya per jam (ribu rupiah)")
    ax.legend(fontsize=8, loc="upper center")
    ax.set_title(f"Total biaya terkecil pada {c_opt} loket (M/M/{c_opt}), sesuai kesimpulan jurnal")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    simpan(fig, "disk_05_jumlah_loket_optimal.png",
           "Catatan: biaya petugas Rp50.000/jam per loket dan biaya menunggu Rp30.000/jam per orang adalah asumsi.")
    plt.close(fig)

    print("\nKesimpulan: banyak kedatangan per interval adalah variabel acak diskrit berdistribusi Poisson;")
    print("dengan model antrian M/M/c dapat dihitung jumlah loket yang paling efisien.")


def main():
    hasil = bagian_a()
    bagian_b(hasil)


if __name__ == "__main__":
    main()
    if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template"):
        plt.show()
