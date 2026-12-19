# -*- coding: utf-8 -*-
"""
=====================================================================
 UAS MATEMATIKA INFORMATIKA II
 09. HNSW (Hierarchical Navigable Small World graphs)
---------------------------------------------------------------------
 Jurnal : Malkov, Yu. A., & Yashunin, D. A. (2020). Efficient and Robust
          Approximate Nearest Neighbor Search Using Hierarchical Navigable
          Small World Graphs. IEEE Transactions on Pattern Analysis and
          Machine Intelligence, 42(4), 824-836.
 DOI    : https://doi.org/10.1109/TPAMI.2018.2889473
 Versi terbuka (gratis): https://arxiv.org/abs/1603.09320
---------------------------------------------------------------------
 Ide & rumus:
   * Tiap elemen mendapat lapisan maksimum  l = floor(-ln(U) * mL),
     U ~ Uniform(0,1), mL = 1/ln(M)  ->  P(l >= k) = M^(-k) (meluruh eksponensial)
   * Lapisan atas berisi sedikit titik dengan sambungan jarak jauh,
     lapisan 0 berisi semua titik dengan sambungan jarak dekat.
   * Pencarian: mulai dari entry point di lapisan teratas, greedy ke tetangga
     yang lebih dekat (ef = 1), turun lapisan, lalu di lapisan 0 pakai
     beam search dengan daftar kandidat sebesar ef.
   * Tetangga dipilih dengan heuristik Algoritma 4 paper: kandidat e diambil
     hanya bila e lebih dekat ke titik baru daripada ke tetangga yang sudah
     terpilih (sambungan menyebar ke banyak arah).
   * Jarak yang dipakai: jarak Euclid kuadrat d(a,b) = SUM (a_i - b_i)^2
     (urutan sama dengan jarak Euclid biasa, tetapi tanpa akar -> mudah dihitung manual)
---------------------------------------------------------------------
 BAGIAN A - graf kecil 8 titik & 1 pencarian (angka SAMA dengan perhitungan_manual.md)
 BAGIAN B - pencarian vektor (data simulasi) : jumlah hitung jarak, recall, lapisan
 Cara menjalankan : python main.py      (butuh matplotlib saja, TANPA numpy)
=====================================================================
"""
import os
import sys
import heapq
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
CATATAN_SIMULASI = "Catatan: vektor adalah data SIMULASI (mirip vektor embedding), bukan dataset jurnal."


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


def jarak_kuadrat(a, b):
    """d(a,b) = SUM (a_i - b_i)^2."""
    return sum([(x - y) * (x - y) for x, y in zip(a, b)])


class HNSW:
    """Implementasi HNSW (Algoritma 1, 2, 4 dan 5 di paper Malkov & Yashunin)."""

    def __init__(self, dim, M=8, ef_construction=64, seed=0):
        self.dim = dim
        self.M = M
        self.M0 = 2 * M                       # maks tetangga di lapisan 0
        self.efc = ef_construction
        self.mL = 1.0 / math.log(M)
        self.rng = random.Random(seed)
        self.X = []                           # vektor yang sudah dimasukkan (list of list)
        self.n = 0
        self.links = []                       # links[i][lapisan] = daftar tetangga
        self.level = []
        self.entry = None
        self.top = -1
        self.hitung_jarak = 0                 # penghitung banyaknya perhitungan jarak

    def jarak(self, q, idx):
        self.hitung_jarak += len(idx)
        X = self.X
        return [jarak_kuadrat(X[i], q) for i in idx]

    def search_layer(self, q, entry_points, ef, lc, jejak=None):
        """Algoritma 2 di paper: SEARCH-LAYER."""
        d_ep = self.jarak(q, entry_points)
        visited = set(entry_points)
        C = [(d, e) for d, e in zip(d_ep, entry_points)]        # kandidat (min-heap)
        heapq.heapify(C)
        W = [(-d, e) for d, e in zip(d_ep, entry_points)]       # hasil (max-heap via negatif)
        heapq.heapify(W)
        while C:
            dc, c = heapq.heappop(C)
            if dc > -W[0][0]:
                break
            tetangga = [e for e in self.links[c][lc] if e not in visited]
            if not tetangga:
                if jejak is not None:
                    jejak.append((lc, c, dc, []))
                continue
            visited.update(tetangga)
            d_t = self.jarak(q, tetangga)
            if jejak is not None:
                jejak.append((lc, c, dc, list(zip(tetangga, d_t))))
            for e, de in zip(tetangga, d_t):
                if len(W) < ef or de < -W[0][0]:
                    heapq.heappush(C, (de, e))
                    heapq.heappush(W, (-de, e))
                    if len(W) > ef:
                        heapq.heappop(W)
        return sorted((-d, e) for d, e in W)                    # (jarak, id) terurut

    def pilih_tetangga(self, kandidat, M):
        """Algoritma 4 di paper (SELECT-NEIGHBORS-HEURISTIC): kandidat (jarak, id) terurut naik.
        Ambil e hanya bila e lebih dekat ke q daripada ke tetangga yang sudah dipilih,
        sehingga sambungan menyebar ke berbagai arah (penting untuk data berkelompok)."""
        hasil, buang = [], []
        for d, e in kandidat:
            if len(hasil) >= M:
                break
            if hasil:
                d_ke_hasil = self.jarak(self.X[e], hasil)
                if any(dh < d for dh in d_ke_hasil):
                    buang.append(e)
                    continue
            hasil.append(e)
        for e in buang:                                        # keepPrunedConnections
            if len(hasil) >= M:
                break
            hasil.append(e)
        return hasil

    def insert(self, x, level=None):
        i = self.n
        self.X.append(list(x))
        self.n += 1
        if level is None:
            level = int(-math.log(1.0 - self.rng.random()) * self.mL)
        self.level.append(level)
        self.links.append([[] for _ in range(level + 1)])
        if self.entry is None:
            self.entry, self.top = i, level
            return
        ep = [self.entry]
        for lc in range(self.top, level, -1):                  # fase 1: turun greedy (ef = 1)
            W = self.search_layer(x, ep, 1, lc)
            ep = [W[0][1]]
        for lc in range(min(self.top, level), -1, -1):         # fase 2: sambungkan
            W = self.search_layer(x, ep, self.efc, lc)
            mmax = self.M0 if lc == 0 else self.M
            tetangga = self.pilih_tetangga(W, self.M)
            self.links[i][lc] = list(tetangga)
            for e in tetangga:
                self.links[e][lc].append(i)
                if len(self.links[e][lc]) > mmax:                # pangkas dengan heuristik yang sama
                    cand = self.links[e][lc]
                    d = self.jarak(self.X[e], cand)
                    urut = sorted(zip(d, cand))
                    self.links[e][lc] = self.pilih_tetangga(urut, mmax)
            ep = [e for _, e in W]
        if level > self.top:
            self.entry, self.top = i, level

    def knn(self, q, k=10, ef=50, jejak=None):
        ep = [self.entry]
        for lc in range(self.top, 0, -1):
            W = self.search_layer(q, ep, 1, lc, jejak)
            ep = [W[0][1]]
        W = self.search_layer(q, ep, max(ef, k), 0, jejak)
        return W[:k]


# ------------------------------------------------------------------
# BAGIAN A
# ------------------------------------------------------------------
NAMA = "ABCDEFGH"
TITIK = [[2.0, 8.0], [4.0, 9.0], [7.0, 8.0], [9.0, 6.0], [8.0, 2.0], [5.0, 3.0], [2.0, 4.0], [5.0, 6.0]]
LEVEL = [2, 0, 1, 0, 1, 0, 0, 0]
QUERY = [6.0, 2.0]


def bagian_a():
    garis("BAGIAN A - GRAF HNSW KECIL & SATU PENCARIAN (cocokkan dengan perhitungan_manual.md)")
    print("Rumus lapisan: l = floor(-ln(U) * mL), mL = 1/ln(M). Contoh M = 2 -> mL = 1/ln2 = "
          f"{1/math.log(2):.4f}")
    for U in (0.9, 0.4, 0.2, 0.1):
        print(f"   U = {U}: -ln({U}) * {1/math.log(2):.4f} = {-math.log(U)/math.log(2):.4f} -> l = "
              f"{int(-math.log(U)/math.log(2))}")
    h = HNSW(dim=2, M=2, ef_construction=4)
    for i, (p, l) in enumerate(zip(TITIK, LEVEL)):
        h.insert(p, level=l)
    print("\nTitik (dimasukkan berurutan) dan lapisan maksimumnya:")
    for i in range(len(TITIK)):
        print(f"   {NAMA[i]} = ({TITIK[i][0]:.0f}, {TITIK[i][1]:.0f}), lapisan {LEVEL[i]}")
    print(f"Entry point = {NAMA[h.entry]}, lapisan teratas = {h.top}  (M = 2, M0 = 4, efConstruction = 4)")
    print("\nGraf hasil konstruksi (daftar tetangga per lapisan):")
    for lc in range(h.top, -1, -1):
        isi = [f"{NAMA[i]}:{''.join(NAMA[e] for e in sorted(h.links[i][lc]))}"
               for i in range(len(TITIK)) if h.level[i] >= lc]
        print(f"   lapisan {lc}: " + "  ".join(isi))

    print(f"\nCari 1 tetangga terdekat dari q = ({QUERY[0]:.0f}, {QUERY[1]:.0f}) dengan ef = 2 di lapisan 0")
    h.hitung_jarak = 0
    jejak = []
    hasil = h.knn(QUERY, k=1, ef=2, jejak=jejak)
    print(f"   jarak kuadrat entry point {NAMA[h.entry]}: "
          f"({QUERY[0]:.0f}-{TITIK[h.entry][0]:.0f})^2 + ({QUERY[1]:.0f}-{TITIK[h.entry][1]:.0f})^2 = "
          f"{jarak_kuadrat(QUERY, TITIK[h.entry]):.0f}")
    for lc, c, dc, cek in jejak:
        teks = ", ".join(f"{NAMA[e]}={d:.0f}" for e, d in cek) if cek else "(tidak ada tetangga baru)"
        print(f"   lapisan {lc}: kunjungi {NAMA[c]} (d={dc:.0f}) -> hitung tetangga: {teks}")
    print(f"   HASIL: titik terdekat = {NAMA[hasil[0][1]]} dengan jarak kuadrat {hasil[0][0]:.0f}")
    print(f"   Jumlah perhitungan jarak HNSW = {h.hitung_jarak} (brute force = {len(TITIK)})")
    d_semua = [jarak_kuadrat(t, QUERY) for t in TITIK]
    terdekat = min(range(len(d_semua)), key=d_semua.__getitem__)
    print("   Cek brute force:", ", ".join(f"{NAMA[i]}={d_semua[i]:.0f}" for i in range(len(TITIK))),
          f"-> terdekat {NAMA[terdekat]}")
    return h, jejak, hasil


# ------------------------------------------------------------------
# BAGIAN B
# ------------------------------------------------------------------
def data_embedding(n, dim, seed=1, n_klaster=40):
    rng = random.Random(seed)
    pusat = [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(n_klaster)]
    lab = [rng.randrange(n_klaster) for _ in range(n)]
    return [[p + 0.6 * rng.gauss(0, 1) for p in pusat[l]] for l in lab]


def k_terdekat_brute(X, q, k=10):
    """Brute force: hitung jarak q ke SEMUA vektor lalu ambil k terkecil."""
    d = [jarak_kuadrat(x, q) for x in X]
    return heapq.nsmallest(k, range(len(X)), key=d.__getitem__)


def gambar_graf(ax, h, lc, warna, jejak=None, judul=""):
    idx = [i for i in range(h.n) if h.level[i] >= lc]
    for i in idx:
        for e in h.links[i][lc]:
            ax.plot([h.X[i][0], h.X[e][0]], [h.X[i][1], h.X[e][1]], color="#c2c2c2", lw=0.6, zorder=1)
    ax.scatter([p[0] for p in h.X], [p[1] for p in h.X], s=4, color="#e7e7e7", zorder=0)
    ax.scatter([h.X[i][0] for i in idx], [h.X[i][1] for i in idx], s=14 if lc == 0 else 30, color=warna,
               zorder=2, edgecolor="white", linewidth=0.5)
    if jejak:
        jalur = [c for l_, c, _, _ in jejak if l_ == lc]
        ax.plot([h.X[c][0] for c in jalur], [h.X[c][1] for c in jalur], color=WARNA[7], lw=2, marker="o",
                ms=4, zorder=3)
    ax.set_title(judul)
    ax.set_xticks([])
    ax.set_yticks([])


def bagian_b(h_kecil, jejak_kecil, hasil_kecil):
    garis("BAGIAN B - STUDI KASUS: PENCARIAN VEKTOR CEPAT (DATA SIMULASI)")

    # ---- Grafik 1: graf manual ----
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.4))
    for k, lc in enumerate((2, 1, 0)):
        a_ = ax[k]
        idx = [i for i in range(h_kecil.n) if h_kecil.level[i] >= lc]
        for i in idx:
            for e in h_kecil.links[i][lc]:
                a_.plot([TITIK[i][0], TITIK[e][0]], [TITIK[i][1], TITIK[e][1]], color="#c2c2c2", lw=1.2,
                        zorder=1)
        a_.scatter([t[0] for t in TITIK], [t[1] for t in TITIK], s=40, color="#e7e7e7", zorder=1)
        a_.scatter([TITIK[i][0] for i in idx], [TITIK[i][1] for i in idx], s=160, color=WARNA[0], zorder=2,
                   edgecolor="white", lw=2)
        for i in range(len(TITIK)):
            a_.text(TITIK[i][0], TITIK[i][1] + 0.55, NAMA[i], ha="center", fontsize=10, fontweight="bold",
                    color="#191919" if i in idx else "#c2c2c2")
        jalur = [c for l_, c, _, _ in jejak_kecil if l_ == lc]
        if jalur:
            a_.plot([TITIK[c][0] for c in jalur], [TITIK[c][1] for c in jalur], color=WARNA[7], lw=2.5,
                    zorder=3)
        a_.scatter(*QUERY, marker="*", s=260, color=WARNA[1], zorder=4, label="query q")
        a_.set_xlim(0, 11)
        a_.set_ylim(0, 11)
        a_.set_aspect("equal")
        a_.set_title(f"Lapisan {lc}" + (" (entry point A)" if lc == 2 else ""))
    ax[0].legend(loc="lower right")
    simpan(fig, "hnsw_01_graf_contoh_manual.png")

    # ---- Graf 2D untuk visualisasi lapisan ----
    rng = random.Random(3)
    P2 = [[rng.random(), rng.random()] for _ in range(400)]
    h2 = HNSW(dim=2, M=5, ef_construction=40, seed=2)
    for p in P2:
        h2.insert(p)
    q2 = [0.82, 0.18]
    jj = []
    h2.knn(q2, k=1, ef=10, jejak=jj)
    lapisan = [l for l in range(max(h2.level), -1, -1) if sum(1 for l_ in h2.level if l_ >= l) >= 8][:3]
    print(f"Graf 2D: 400 titik, lapisan teratas = {h2.top}; ditampilkan lapisan {lapisan}")
    fig, ax = plt.subplots(1, len(lapisan), figsize=(4.6 * len(lapisan), 4.6), squeeze=False)
    ax = ax[0]
    for k, lc in enumerate(lapisan):
        n_lap = sum(1 for l_ in h2.level if l_ >= lc)
        gambar_graf(ax[k], h2, lc, WARNA[0], jj, f"Lapisan {lc}: {n_lap} titik")
        ax[k].scatter(*q2, marker="*", s=220, color=WARNA[1], zorder=5)
    simpan(fig, "hnsw_02_lapisan_dan_jalur_pencarian.png", CATATAN_SIMULASI)

    # ---- Data besar: jumlah hitung jarak vs N ----
    dim, N = 32, 4000
    X = data_embedding(N, dim)
    Q = data_embedding(100, dim, seed=99)
    h = HNSW(dim=dim, M=8, ef_construction=64, seed=5)
    titik_cek = [250, 500, 1000, 2000, 4000]
    stat = []
    for i in range(N):
        h.insert(X[i])
        if i + 1 in titik_cek:
            n = i + 1
            h.hitung_jarak = 0
            benar = 0
            for q in Q:
                hasil = h.knn(q, k=10, ef=40)
                top = set(k_terdekat_brute(X[:n], q, 10))
                benar += len(top & {e for _, e in hasil})
            stat.append((n, h.hitung_jarak / len(Q), benar / (10 * len(Q))))
            print(f"   N = {n:5d}: rata-rata hitung jarak/query = {stat[-1][1]:7.1f} "
                  f"(brute force {n}), recall@10 = {stat[-1][2]*100:.1f}%")

    # ---- recall vs ef ----
    efs = [10, 20, 40, 80, 160]
    d_true_all = [k_terdekat_brute(X, q, 10) for q in Q]
    rek = []
    for ef in efs:
        h.hitung_jarak = 0
        benar = 0
        for q, top in zip(Q, d_true_all):
            hasil = h.knn(q, k=10, ef=ef)
            benar += len(set(top) & {e for _, e in hasil})
        rek.append((ef, benar / (10 * len(Q)), h.hitung_jarak / len(Q)))
        print(f"   ef = {ef:3d}: recall@10 = {rek[-1][1]*100:5.1f}%, hitung jarak/query = {rek[-1][2]:7.1f}")

    level = h.level
    print(f"Sebaran lapisan (N={N}, M=8): " + ", ".join(f"l={l}: {level.count(l)}"
                                                       for l in range(max(level) + 1)))

    # ---- Grafik 3: hitung jarak vs N ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ax.plot([s[0] for s in stat], [s[0] for s in stat], marker="o", color=WARNA[1], label="Brute force (= N)")
    ax.plot([s[0] for s in stat], [s[1] for s in stat], marker="o", color=WARNA[0], label="HNSW (ef = 40)")
    for n, d, r in stat:
        ax.annotate(f"recall {r*100:.0f}%", (n, d), xytext=(0, -14), textcoords="offset points",
                    ha="center", fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(titik_cek)
    ax.set_xticklabels([str(t) for t in titik_cek])
    ax.set_yticks([100, 300, 1000, 4000])
    ax.set_yticklabels(["100", "300", "1000", "4000"])
    ax.minorticks_off()
    ax.set_xlabel("jumlah vektor di database N")
    ax.set_ylabel("perhitungan jarak per query")
    ax.set_title("HNSW: biaya pencarian tumbuh jauh lebih lambat daripada N")
    ax.legend(loc="upper left")
    simpan(fig, "hnsw_03_hitung_jarak_vs_N.png", CATATAN_SIMULASI)

    # ---- Grafik 4: recall vs ef ----
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    ax[0].plot([r[0] for r in rek], [r[1] * 100 for r in rek], marker="o", color=WARNA[0])
    ax[0].set_xscale("log", base=2)
    ax[0].set_xticks(efs)
    ax[0].set_xticklabels(efs)
    ax[0].set_xlabel("ef (ukuran daftar kandidat)")
    ax[0].set_ylabel("recall@10 (%)")
    ax[0].set_title("ef besar = hasil makin tepat")
    ax[1].plot([r[2] for r in rek], [r[1] * 100 for r in rek], marker="o", color=WARNA[0], label="HNSW")
    ax[1].scatter([N], [100], color=WARNA[1], s=60, zorder=5, label="brute force")
    for ef, r, d in rek:
        ax[1].annotate(f"ef={ef:.0f}", (d, r * 100), xytext=(6, -12), textcoords="offset points", fontsize=8)
    ax[1].set_xscale("log")
    ax[1].set_xticks([100, 300, 1000, 4000])
    ax[1].set_xticklabels(["100", "300", "1000", "4000"])
    ax[1].minorticks_off()
    ax[1].set_xlabel("perhitungan jarak per query")
    ax[1].set_ylabel("recall@10 (%)")
    ax[1].set_title("Trade-off kecepatan vs ketepatan")
    ax[1].legend(loc="lower right")
    simpan(fig, "hnsw_04_recall_vs_ef.png", CATATAN_SIMULASI)

    # ---- Grafik 5: sebaran lapisan ----
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ls = list(range(max(level) + 1))
    nyata = [sum(1 for v in level if v >= l) for l in ls]
    teori = [N * 8.0 ** (-l) for l in ls]
    ax.bar([l - 0.18 for l in ls], nyata, width=0.36, color=WARNA[0], label="nyata: jumlah titik di lapisan >= l")
    ax.bar([l + 0.18 for l in ls], teori, width=0.36, color="#c2c2c2", label="teori: N x M^(-l)")
    ax.set_yscale("log")
    ax.set_xticks(ls)
    ax.set_xlabel("lapisan l")
    ax.set_ylabel("jumlah titik (log)")
    ax.set_title("Jumlah titik per lapisan meluruh eksponensial (mirip skip list)")
    ax.legend(fontsize=8)
    ax.grid(axis="x", visible=False)
    simpan(fig, "hnsw_05_sebaran_lapisan.png", CATATAN_SIMULASI)

    print("\nKesimpulan: HNSW hanya menghitung jarak ke sebagian kecil vektor, sehingga pencarian")
    print("tetangga terdekat (misalnya di vector database / sistem rekomendasi) tetap cepat walau")
    print("datanya jutaan, dengan recall yang bisa diatur lewat parameter ef.")


def main():
    hasil = bagian_a()
    bagian_b(*hasil)


if __name__ == "__main__":
    main()
    if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template"):
        plt.show()
