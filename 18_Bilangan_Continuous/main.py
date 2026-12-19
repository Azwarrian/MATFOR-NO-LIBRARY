# -*- coding: utf-8 -*-
"""
=====================================================================
 UAS MATEMATIKA INFORMATIKA II
 18. BILANGAN CONTINUOUS  (variabel acak kontinu: PERT & distribusi normal)
---------------------------------------------------------------------
 Jurnal : Mardiani, G. T. (2018). Analisis Estimasi Waktu Penyelesaian
          Proyek Perangkat Lunak Menggunakan Metode PERT. @is The Best:
          Accounting Information Systems and Information Technology Business
          Enterprise, 3(2), 115-122.
 Link   : https://ojs.unikom.ac.id/index.php/aisthebest/article/view/1523
 DOI    : https://doi.org/10.34010/aisthebest.v3i2.1523
---------------------------------------------------------------------
 Bilangan/variabel acak KONTINU = bisa bernilai berapa saja dalam suatu
 selang (misalnya durasi 6,37 minggu). Peluang dihitung dari LUAS di bawah
 kurva fungsi kepadatan, bukan dari satu titik.
 Rumus PERT (tiga estimasi a = optimis, m = paling mungkin, b = pesimis):
   te = (a + 4m + b) / 6          sigma = (b - a) / 6,  varians = sigma^2
   Durasi proyek T = jumlah te di jalur kritis,  var(T) = jumlah varians jalur kritis
   T ~ Normal (teorema limit pusat)  ->  Z = (Td - TE) / sigma_T,  P(T <= Td) = Phi(Z)
   Phi(z) = 0.5 x [1 + erf(z / sqrt(2))]
---------------------------------------------------------------------
 BAGIAN A - proyek 5 aktivitas (angka SAMA dengan perhitungan_manual.md)
 BAGIAN B - proyek perangkat lunak 11 aktivitas + simulasi Monte Carlo
 Cara menjalankan : python main.py      (butuh matplotlib saja, TANPA numpy)
=====================================================================
"""
import os
import sys
import math
import random

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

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
CATATAN_SIMULASI = ("Catatan: aktivitas dan estimasi waktu proyek perangkat lunak adalah data SIMULASI, "
                    "bukan data proyek di jurnal.")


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


def phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def pdf_normal(x, mu, s):
    return math.exp(-0.5 * ((x - mu) / s) ** 2) / (s * math.sqrt(2 * math.pi))


def linspace(a, b, n):
    h = (b - a) / (n - 1)
    return [a + i * h for i in range(n - 1)] + [float(b)]


def z_dari_p(p):
    """Invers Phi dengan bisection (cukup untuk 6 desimal)."""
    lo, hi = -10.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if phi(mid) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def analisis_pert(akt):
    """akt: dict kode -> (nama, a, m, b, [pendahulu]) berurutan topologis."""
    kode = list(akt)
    te = {k: (akt[k][1] + 4 * akt[k][2] + akt[k][3]) / 6 for k in kode}
    var = {k: ((akt[k][3] - akt[k][1]) / 6) ** 2 for k in kode}
    ES, EF = {}, {}
    for k in kode:
        ES[k] = max([EF[p] for p in akt[k][4]], default=0.0)
        EF[k] = ES[k] + te[k]
    TE = max(EF.values())
    LS, LF = {}, {}
    for k in reversed(kode):
        penerus = [j for j in kode if k in akt[j][4]]
        LF[k] = min([LS[j] for j in penerus], default=TE)
        LS[k] = LF[k] - te[k]
    slack = {k: LS[k] - ES[k] for k in kode}
    kritis = [k for k in kode if abs(slack[k]) < 1e-9]
    var_T = sum(var[k] for k in kritis)
    return dict(kode=kode, te=te, var=var, ES=ES, EF=EF, LS=LS, LF=LF, slack=slack, kritis=kritis,
                TE=TE, var_T=var_T, sd_T=math.sqrt(var_T))


def beta_param(a, m, b):
    """Parameter Beta di [a, b] dengan rata-rata te dan simpangan baku (b - a)/6 (cocok rumus PERT)."""
    te = (a + 4 * m + b) / 6
    mu = (te - a) / (b - a)
    v = 1 / 36
    k = mu * (1 - mu) / v - 1
    return mu * k, (1 - mu) * k


def simulasi_proyek(akt, n, seed):
    rng = random.Random(seed)
    kode = list(akt)
    dur = {}
    for k in kode:
        _, a, m, b, _ = akt[k]
        al, be = beta_param(a, m, b)
        dur[k] = [a + (b - a) * rng.betavariate(al, be) for _ in range(n)]
    EF = {}
    for k in kode:
        ES = [0.0] * n
        for p in akt[k][4]:
            ES = [max(e, f) for e, f in zip(ES, EF[p])]
        EF[k] = [e + d for e, d in zip(ES, dur[k])]
    T = [max(EF[k][i] for k in kode) for i in range(n)]
    # indeks kritis: aktivitas yang berada di jalur terpanjang (telusuri mundur)
    kritis_hit = {k: 0 for k in kode}
    akhir = [k for k in kode if not any(k in akt[j][4] for j in kode)]
    for i in range(n):
        k = max(akhir, key=lambda z: EF[z][i])
        while True:
            kritis_hit[k] += 1
            pred = akt[k][4]
            if not pred:
                break
            k = max(pred, key=lambda z: EF[z][i])
    return T, {k: v / n for k, v in kritis_hit.items()}


# ------------------------------------------------------------------
# BAGIAN A
# ------------------------------------------------------------------
AKT_A = {
    "A": ("Aktivitas A", 1, 4, 7, []),
    "B": ("Aktivitas B", 3, 6, 9, ["A"]),
    "C": ("Aktivitas C", 8, 11, 14, ["B"]),
    "D": ("Aktivitas D", 4, 7, 10, ["B"]),
    "E": ("Aktivitas E", 4, 7, 10, ["C", "D"]),
}


def bagian_a():
    garis("BAGIAN A - PERT PROYEK 5 AKTIVITAS (cocokkan dengan perhitungan_manual.md)")
    h = analisis_pert(AKT_A)
    print(" Akt  a   m   b   te = (a+4m+b)/6        varians = ((b-a)/6)^2   ES    EF    LS    LF  slack")
    for k in h["kode"]:
        _, a, m, b, pred = AKT_A[k]
        print(f"  {k}  {a:2d}  {m:2d}  {b:2d}   ({a}+{4*m}+{b})/6 = {h['te'][k]:5.2f}      "
              f"(({b}-{a})/6)^2 = {h['var'][k]:.4f}     {h['ES'][k]:4.1f}  {h['EF'][k]:4.1f}  "
              f"{h['LS'][k]:4.1f}  {h['LF'][k]:4.1f}  {h['slack'][k]:4.1f}")
    print(f"Jalur kritis: {' - '.join(h['kritis'])}, TE = {h['TE']:.2f} minggu")
    rincian_var = " + ".join(f"{h['var'][k]:.0f}" for k in h["kritis"])
    print(f"Varians proyek = {rincian_var} = {h['var_T']:.2f}, "
          f"sigma = {h['sd_T']:.4f}")
    Td = 31
    z = (Td - h["TE"]) / h["sd_T"]
    print(f"P(T <= {Td}): Z = ({Td} - {h['TE']:.0f}) / {h['sd_T']:.0f} = {z:.2f} -> Phi({z:.2f}) = {phi(z):.6f}")
    z1, z2 = (26 - h["TE"]) / h["sd_T"], (30 - h["TE"]) / h["sd_T"]
    print(f"P(26 <= T <= 30): Z1 = {z1:.2f}, Z2 = {z2:.2f} -> Phi({z2:.2f}) - Phi({z1:.2f}) = "
          f"{phi(z2):.6f} - {phi(z1):.6f} = {phi(z2) - phi(z1):.6f}")
    print(f"P(T <= 28) = Phi(0) = {phi(0):.4f}  (peluang tepat waktu jika target = TE hanya 50%)")
    z95 = z_dari_p(0.95)
    print(f"Target dengan keyakinan 95%: T = TE + Z x sigma = {h['TE']:.0f} + {z95:.4f} x {h['sd_T']:.0f} = "
          f"{h['TE'] + z95 * h['sd_T']:.4f} minggu")
    return h


# ------------------------------------------------------------------
# BAGIAN B
# ------------------------------------------------------------------
AKT_B = {
    "A": ("Analisis kebutuhan", 3, 5, 10, []),
    "B": ("Desain sistem", 4, 6, 12, ["A"]),
    "C": ("Desain basis data", 2, 4, 8, ["A"]),
    "D": ("Desain UI/UX", 3, 5, 9, ["B"]),
    "E": ("Coding backend", 10, 15, 26, ["B", "C"]),
    "F": ("Coding frontend", 8, 12, 20, ["D"]),
    "G": ("Integrasi API", 3, 5, 10, ["E", "F"]),
    "H": ("Pengujian", 4, 7, 14, ["G"]),
    "I": ("Perbaikan bug", 2, 4, 9, ["H"]),
    "J": ("Dokumentasi", 3, 5, 8, ["E"]),
    "K": ("Deployment & pelatihan", 1, 2, 4, ["I", "J"]),
}
TARGET_B = 54


def gambar_jaringan(ax, akt, h, pos):
    for k, (x, y) in pos.items():
        krit = k in h["kritis"]
        kotak = FancyBboxPatch((x - 0.32, y - 0.22), 0.64, 0.44, boxstyle="round,pad=0.02",
                               fc="#e8f1fc" if krit else "white", ec=WARNA[1] if krit else ABU, lw=2, zorder=3)
        ax.add_patch(kotak)
        ax.text(x, y + 0.07, k, ha="center", va="center", fontsize=11, fontweight="bold", zorder=4)
        ax.text(x, y - 0.1, f"te={h['te'][k]:.0f}", ha="center", va="center", fontsize=8, zorder=4)
    for k in akt:
        for p in akt[k][4]:
            (x1, y1), (x2, y2) = pos[p], pos[k]
            krit = p in h["kritis"] and k in h["kritis"] and abs(h["EF"][p] - h["ES"][k]) < 1e-9
            ax.add_patch(FancyArrowPatch((x1 + 0.33, y1), (x2 - 0.33, y2), arrowstyle="-|>", mutation_scale=12,
                                         color=WARNA[1] if krit else "#999999", lw=2 if krit else 1.2, zorder=2))
    ax.set_aspect("equal")
    ax.axis("off")


def bagian_b(hA):
    garis("BAGIAN B - STUDI KASUS: PROYEK PERANGKAT LUNAK 11 AKTIVITAS (DATA SIMULASI)")
    h = analisis_pert(AKT_B)
    for k in h["kode"]:
        nama, a, m, b, pred = AKT_B[k]
        print(f"   {k} {nama:24s} a={a:2d} m={m:2d} b={b:2d}  te={h['te'][k]:6.3f}  var={h['var'][k]:.3f}  "
              f"ES={h['ES'][k]:6.2f}  slack={h['slack'][k]:5.2f}")
    print(f"Jalur kritis: {' - '.join(h['kritis'])}; TE = {h['TE']:.3f} hari, sigma = {h['sd_T']:.3f} hari")
    z = (TARGET_B - h["TE"]) / h["sd_T"]
    print(f"P(selesai <= {TARGET_B} hari) = Phi(({TARGET_B} - {h['TE']:.3f}) / {h['sd_T']:.3f}) = Phi({z:.3f}) = "
          f"{phi(z):.4f}")
    N = 20000
    T, indeks_kritis = simulasi_proyek(AKT_B, N, seed=18)
    p_mc = sum(1 for t in T if t <= TARGET_B) / N
    T_rata = sum(T) / N
    T_sd = math.sqrt(sum((t - T_rata) ** 2 for t in T) / N)
    print(f"Monte Carlo {N} kali (durasi aktivitas ~ Beta kontinu): rata-rata {T_rata:.3f} hari, "
          f"simpangan baku {T_sd:.3f}, P(T <= {TARGET_B}) = {p_mc:.4f}")
    print("Indeks kritis (berapa % simulasi aktivitas berada di jalur terpanjang):")
    print("   " + ", ".join(f"{k} {v*100:.0f}%" for k, v in indeks_kritis.items()))

    # ---------------- Grafik 1: contoh manual ----------------
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.05, 1]})
    posA = {"A": (0, 0), "B": (1.2, 0), "C": (2.4, 0.55), "D": (2.4, -0.55), "E": (3.6, 0)}
    gambar_jaringan(ax[0], AKT_A, hA, posA)
    ax[0].set_xlim(-0.5, 4.1)
    ax[0].set_ylim(-1.0, 1.0)
    ax[0].set_title(f"Jaringan proyek: jalur kritis A–B–C–E = {hA['TE']:.0f} minggu (oranye)")
    x = linspace(20, 36, 400)
    y = [pdf_normal(v, hA["TE"], hA["sd_T"]) for v in x]
    ax[1].plot(x, y, color=WARNA[0])
    xs = [v for v in x if v <= 31]
    ax[1].fill_between(xs, [pdf_normal(v, hA["TE"], hA["sd_T"]) for v in xs], color=WARNA[0], alpha=0.25,
                       label=f"P(T ≤ 31) = Φ(1,5) = {phi(1.5):.4f}")
    ax[1].axvline(hA["TE"], color="#666666", lw=0.8, ls="--")
    ax[1].text(hA["TE"] - 0.2, 0.205, "TE = 28", ha="right", fontsize=8, color="#666666")
    ax[1].set_xlabel("durasi proyek T (minggu) — kontinu")
    ax[1].set_ylabel("kepadatan peluang f(T)")
    ax[1].set_ylim(0, 0.23)
    ax[1].legend(loc="upper right", fontsize=8)
    ax[1].set_title("T ~ Normal(28; 2²): peluang = luas di bawah kurva")
    fig.tight_layout()
    simpan(fig, "kont_01_contoh_manual.png")
    plt.close(fig)

    # ---------------- Grafik 2: distribusi aktivitas ----------------
    fig, ax = plt.subplots(figsize=(10, 4.4))
    for w, k in zip([WARNA[0], WARNA[1], WARNA[2], WARNA[3]], ["E", "F", "H", "A"]):
        nama, a, m, b, _ = AKT_B[k]
        al, be = beta_param(a, m, b)
        xx = linspace(a, b, 300)
        B = math.gamma(al) * math.gamma(be) / math.gamma(al + be)
        f = [((v - a) / (b - a)) ** (al - 1) * (1 - (v - a) / (b - a)) ** (be - 1) / B / (b - a) for v in xx]
        ax.plot(xx, f, color=w, label=f"{k} {nama} (a={a}, m={m}, b={b}, te={h['te'][k]:.2f})")
        ax.axvline(h["te"][k], color=w, lw=0.8, ls=":")
    ax.set_xlabel("durasi aktivitas (hari)")
    ax.set_ylabel("kepadatan peluang")
    ax.legend(fontsize=8)
    ax.set_title("Durasi aktivitas = variabel acak kontinu (Beta/PERT), condong ke kanan (risiko terlambat)")
    fig.tight_layout()
    simpan(fig, "kont_02_distribusi_durasi_aktivitas.png", CATATAN_SIMULASI)
    plt.close(fig)

    # ---------------- Grafik 3: Gantt ----------------
    fig, ax = plt.subplots(figsize=(12, 5))
    kode = h["kode"]
    for i, k in enumerate(kode):
        krit = k in h["kritis"]
        ax.barh(i, h["te"][k], left=h["ES"][k], color=WARNA[1] if krit else WARNA[0], height=0.55)
        if h["slack"][k] > 1e-9:
            ax.barh(i, h["slack"][k], left=h["EF"][k], color="none", edgecolor=ABU, hatch="///", height=0.55)
        ax.text(h["ES"][k] + 0.3, i, f"{h['te'][k]:.1f}", va="center", fontsize=8, color="white")
    ax.set_yticks(range(len(kode)), [f"{k} {AKT_B[k][0]}" for k in kode], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("hari")
    ax.axvline(h["TE"], color="#191919", lw=0.8, ls="--")
    ax.text(h["TE"] + 0.3, -0.6, f"TE = {h['TE']:.2f} hari", fontsize=8)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=WARNA[1], label="aktivitas kritis"), Patch(color=WARNA[0], label="tidak kritis"),
                       Patch(facecolor="none", edgecolor=ABU, hatch="///", label="slack (waktu longgar)")],
              loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=8)
    ax.set_title("Jadwal PERT (Gantt): jalur kritis menentukan durasi proyek")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    simpan(fig, "kont_03_gantt_pert.png", CATATAN_SIMULASI)
    plt.close(fig)

    # ---------------- Grafik 4: Monte Carlo ----------------
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    ax[0].hist(T, bins=60, density=True, color=ABU, label=f"Monte Carlo ({N} proyek)")
    xx = linspace(min(T), max(T), 300)
    ax[0].plot(xx, [pdf_normal(v, h["TE"], h["sd_T"]) for v in xx], color=WARNA[0],
               label=f"Normal PERT ({h['TE']:.1f}; {h['sd_T']:.2f}²)")
    ax[0].axvline(TARGET_B, color=WARNA[1], lw=1.2, ls="--")
    ax[0].text(TARGET_B + 0.3, ax[0].get_ylim()[1] * 0.9, f"target {TARGET_B} hari", fontsize=8, color="#191919")
    ax[0].set_xlabel("durasi proyek (hari)")
    ax[0].set_ylabel("kepadatan")
    ax[0].legend(fontsize=8, loc="upper left")
    ax[0].set_title("Durasi proyek mendekati distribusi normal")
    kk = h["kode"]
    vals = [indeks_kritis[k] * 100 for k in kk]
    ax[1].barh(range(len(kk)), vals, color=[WARNA[1] if k in h["kritis"] else WARNA[0] for k in kk], height=0.6)
    for i, v in enumerate(vals):
        ax[1].text(v + 1, i, f"{v:.0f}%", va="center", fontsize=8)
    ax[1].set_yticks(range(len(kk)), [f"{k} {AKT_B[k][0]}" for k in kk], fontsize=8)
    ax[1].invert_yaxis()
    ax[1].set_xlim(0, 115)
    ax[1].set_xlabel("% simulasi aktivitas berada di jalur kritis")
    ax[1].set_title("Indeks kritis (oranye = jalur kritis PERT)")
    ax[1].grid(axis="y", visible=False)
    fig.tight_layout()
    simpan(fig, "kont_04_simulasi_monte_carlo.png", CATATAN_SIMULASI)
    plt.close(fig)

    # ---------------- Grafik 5: peluang vs target ----------------
    fig, ax = plt.subplots(figsize=(10, 4.4))
    target = linspace(h["TE"] - 4 * h["sd_T"], h["TE"] + 4 * h["sd_T"], 300)
    ax.plot(target, [phi((t - h["TE"]) / h["sd_T"]) * 100 for t in target], color=WARNA[0], label="rumus PERT Φ(Z)")
    Ts = sorted(T)
    ax.plot(Ts, [(i + 1) / len(Ts) * 100 for i in range(len(Ts))], color=WARNA[1], lw=1.5, ls="--",
            label="Monte Carlo")
    for p, geser in ((0.5, (8, -12)), (0.9, (-100, 2)), (0.95, (10, -12))):
        t_p = h["TE"] + z_dari_p(p) * h["sd_T"]
        ax.scatter([t_p], [p * 100], color="#191919", zorder=4, s=20)
        ax.annotate(f"{p*100:.0f}% → {t_p:.1f} hari", (t_p, p * 100), xytext=geser,
                    textcoords="offset points", fontsize=8)
    ax.set_xlabel("target selesai (hari)")
    ax.set_ylabel("peluang selesai tepat waktu (%)")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Menentukan target realistis: makin longgar target, makin besar peluang tepat waktu")
    fig.tight_layout()
    simpan(fig, "kont_05_peluang_vs_target.png", CATATAN_SIMULASI)
    plt.close(fig)

    print("\nKesimpulan: durasi aktivitas dan proyek adalah variabel acak kontinu; dengan PERT dan")
    print("distribusi normal, peluang proyek selesai sebelum tenggat dapat dihitung, bukan ditebak.")


def main():
    hA = bagian_a()
    bagian_b(hA)


if __name__ == "__main__":
    main()
    if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template"):
        plt.show()
