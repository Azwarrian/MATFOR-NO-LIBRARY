# MATFOR-NO-LIBRARY
Main.py tanpa Numpy

Versi **tanpa numpy** dari 25 program UAS Matematika Informatika II (repo asal:
[Azwarrian/MATFOR2](https://github.com/Azwarrian/MATFOR2)). Semua hitungan ditulis ulang dengan
**Python murni** (`list`, `math`, `cmath`, `random`, `bisect`, `heapq`); **matplotlib** hanya dipakai
untuk menggambar grafik.

Setiap folder berisi:

| File | Isi |
|---|---|
| `main.py` | Program tanpa numpy: BAGIAN A (contoh kecil = perhitungan manual) + BAGIAN B (studi kasus + grafik) |
| `output_program.txt` | Salinan teks keluaran `main.py` |
| `grafik/` | Grafik PNG hasil `main.py` |

Penjelasan jurnal (`README.md`) dan langkah hitung tangan (`perhitungan_manual.md`) tiap algoritma
tetap ada di repo [MATFOR2](https://github.com/Azwarrian/MATFOR2); angka BAGIAN A di sini sama dengan manual itu.

## Cara menjalankan

```bash
pip install -r requirements.txt        # hanya matplotlib
python run_all.py                      # jalankan ke-25 program (±1,5 menit), grafik & output tersimpan
python run_all.py 05 24                # hanya folder yang diawali 05 dan 24
cd 15_Teori_Bayes && python main.py    # atau satu folder saja (grafik juga tampil di layar)
```

## Pengganti numpy

| numpy | Pengganti (Python murni) |
|---|---|
| `np.array`, operasi vektor/matriks | `list` / list-of-list + list comprehension, `sum`, `zip` |
| `np.linalg.solve`, `inv`, `det` | Eliminasi Gauss / Gauss-Jordan dengan pivot parsial |
| `np.linalg.eigh`, `eig` | Metode Jacobi (matriks simetris), QR bergeser, metode pangkat, rumus Cardano |
| `np.linalg.cholesky` | Dekomposisi Cholesky manual |
| `np.fft.fft`, `ifft`, `fft2` | FFT radix-2 (Cooley-Tukey) dan DFT dari definisi dengan `cmath` |
| `np.random.default_rng(seed)` | `random.Random(seed)`: `random`, `uniform`, `gauss`, `randrange`, `sample`, `choices`, `shuffle`, `expovariate`, `betavariate`, `gammavariate` |
| `rng.multivariate_normal` | `mean + L·z` (L = Cholesky kovarians, z ~ normal baku) |
| `np.quantile`, `percentile`, `argsort` | Fungsi kuantil (interpolasi linear), `sorted`, `bisect`, `heapq` |
| `np.meshgrid` + grafik kontur/permukaan | Grid list-of-list; `contourf`/`imshow`/`plot_trisurf` matplotlib |

## Daftar algoritma dan jurnal

| No | Folder | Jurnal | Link |
|---|---|---|---|
| 1 | `01_Fuzzy_Gaussian_Mixture_Model` | Xu dkk. (2019), segmentasi citra multispektral dengan fuzzy clustering + Tsallis entropy + GMM, *Remote Sensing* | https://www.mdpi.com/2072-4292/11/23/2772 |
| 2 | `02_Gaussian_Mixture_Model` | Raditya dkk. (2022), segmentasi harga rumah dengan GMM, *Jurnal RESTI* | https://jurnal.iaii.or.id/index.php/RESTI/article/view/4459 |
| 3 | `03_PCA` | Pratiwi & Harjoko (2013), pengenalan wajah dengan PCA, *IJEIS* | https://journal.ugm.ac.id/ijeis/article/view/3892 |
| 4 | `04_FCM` | Dani dkk. (2022), Fuzzy C-Means pengelompokan kabupaten/kota Jawa Timur, *JASIE* | https://jurnal.unmuhjember.ac.id/index.php/JASIE/article/view/18822 |
| 5 | `05_FFT` | Suroqoh & Hariyono (2026), identifikasi suara dengan FFT, *Transmisi* | https://ejournal.undip.ac.id/index.php/transmisi/article/view/74120 |
| 6 | `06_DFT` | Solikhin dkk. (2022), watermarking dengan DCT dan DFT, *Jurnal Sistem Cerdas* | https://apic.id/jurnal/index.php/jsc/article/view/192 |
| 7 | `07_Precision_Recall` | Prabowo (2021), recall & precision sistem temu kembali perpustakaan ISI Yogyakarta, *Media Pustakawan* | https://ejournal.perpusnas.go.id/mp/article/view/1087 |
| 8 | `08_NDFI_NDVI` | Denih dkk. (2024), perubahan lahan hijau Kota Bogor dengan NDVI Landsat 8, *JTIIK* | https://doi.org/10.25126/jtiik.1168771 |
| 9 | `09_HNSW` | Malkov & Yashunin (2020), pencarian tetangga terdekat dengan HNSW, *IEEE TPAMI* | https://arxiv.org/abs/1603.09320 |
| 10 | `10_MMR` | Mustaqhfiri dkk. (2011), peringkasan berita otomatis dengan MMR, *MATICS* | https://ejournal.uin-malang.ac.id/index.php/saintek/article/view/1578 |
| 11 | `11_Logaritma` | Adhinata dkk. (2020), peningkatan kualitas citra digital gelap, *E-Komtek* | https://jurnal.politeknik-kebumen.ac.id/E-KOMTEK/article/view/373 |
| 12 | `12_Eksponensial` | Reskianto dkk. (2023), Single Exponential Smoothing peramalan penjualan, *JIP* | https://jurnal.polinema.ac.id/index.php/jip/article/view/3966 |
| 13 | `13_Matrix_Chain_Multiplication` | Thota dkk. (2025), optimasi matrix chain multiplication + Strassen, *F1000Research* | https://f1000research.com/articles/14-341 |
| 14 | `14_Kombinatorial` | Ritonga dkk. (2025), kombinatorik untuk keamanan password, *Katalis Pendidikan* | https://journal.lpkd.or.id/index.php/Katalis/article/view/1463 |
| 15 | `15_Teori_Bayes` | Agustin dkk. (2024), Teorema Bayes untuk sistem pakar penyakit kulit, *JUTIF* | https://jutif.if.unsoed.ac.id/index.php/jurnal/article/view/1363 |
| 16 | `16_Teori_Markov` | Permatasari & Tarigan (2024), rantai Markov perpindahan merek platform streaming, *Jurnal SainTek* | https://jurnal.ut.ac.id/index.php/saintek/article/view/10038 |
| 17 | `17_Bilangan_Diskrit` | Suryowati dkk. (2018), model antrian (Poisson) loket PT KAI Lempuyangan, *Epsilon* | https://ppjp.ulm.ac.id/journals/index.php/epsilon/article/view/201 |
| 18 | `18_Bilangan_Continuous` | Mardiani (2018), estimasi waktu proyek perangkat lunak dengan PERT, *@is The Best* | https://ojs.unikom.ac.id/index.php/aisthebest/article/view/1523 |
| 19 | `19_Matriks` | Sholahudin & Asmunin (2020), Hill cipher untuk citra berwarna, *JINACS* | https://ejournal.unesa.ac.id/index.php/jinacs/article/view/36670 |
| 20 | `20_Eigen` | Iflakhah & Hafiyusholeh (2021), AHP (nilai/vektor eigen) seleksi beasiswa Bidikmisi, *AXIOM* | https://jurnal.uinsu.ac.id/index.php/axiom/article/view/8837 |
| 21 | `21_Strassen` | Fawzi dkk. (2022), AlphaTensor: algoritma perkalian matriks lebih cepat, *Nature* | https://pmc.ncbi.nlm.nih.gov/articles/PMC9534758/ |
| 22 | `22_Vektor` | Cuaca dkk. (2018), Vector Space Model untuk kemiripan dokumen, *JIKSI* | https://journal.untar.ac.id/index.php/jiksi/article/view/2592 |
| 23 | `23_Eliminasi_Gauss` | Yusuf dkk. (2024), aplikasi eliminasi Gauss dengan substitusi balik, *Jurnal Ilmiah FIFO* | https://publikasi.mercubuana.ac.id/index.php/fifo/article/view/26043 |
| 24 | `24_Log_Likelihood` | Mukhlis dkk. (2026), regresi logistik biner (MLE) ketepatan waktu kehadiran, *Epsilon* | https://ppjp.ulm.ac.id/journals/index.php/epsilon/article/view/19847 |
| 25 | `25_Log_Multivariate` | Patil & Kale (2023), Gaussian univariat & multivariat untuk deteksi anomali, *IJACSA* | https://thesai.org/Publications/ViewPaper?Volume=14&Issue=3&Code=IJACSA&SerialNo=82 |

## Perbedaan dengan versi numpy (MATFOR2)

- **BAGIAN A sama persis** dengan `output_program.txt` di MATFOR2 (jadi tetap cocok dengan
  `perhitungan_manual.md`). Hanya 3 baris yang berbeda dan tidak memengaruhi hitungan manual:
  - `05_FFT`: baris cek galat pembulatan FFT vs DFT `1.21e-14` (versi numpy `1.25e-14`).
  - `20_Eigen`: sisa cek akar kubik `1.78e-15` (versi numpy `8.88e-15`).
  - `23_Eliminasi_Gauss`: label pembanding determinan menjadi `(cek ekspansi kofaktor: -8.0000)`
    (sebelumnya `(numpy: -8.0000)`).
- **BAGIAN B (data simulasi)** memakai `random.Random(seed)`, bukan `np.random.default_rng(seed)`.
  Deret angka acaknya berbeda, sehingga angka studi kasus sedikit bergeser, tetapi kesimpulan dan
  bentuk grafiknya tetap sama.
- **Seed dipilih ulang** agar hasil simulasi tetap mirip angka jurnal: `12_Eksponensial` (seed tiap
  produk), `22_Vektor` (seed 27 agar contoh penjiplakan terpisah jelas), `24_Log_Likelihood`
  (seed 15181: uji G p = 0,0027; "menunda persiapan" OR 0,147, p = 0,030).
- **Ukuran diperkecil** agar Python murni tetap cepat: `13_Matrix_Chain_Multiplication` (dimensi
  rantai p = [10, 500, 10, 500, 10]) dan `21_Strassen` (n = 64, 128, 256).
- **Pembanding baru** pengganti fungsi numpy: `06_DFT` dicek terhadap FFT radix-2, `21_Strassen`
  terhadap perkalian matriks biasa, `23_Eliminasi_Gauss` terhadap Gauss-Jordan (pengganti
  `np.linalg.solve`). `08_NDFI_NDVI` menghaluskan medan acak dengan konvolusi Gauss terpisah
  (pengganti filter FFT 2D).
- Waktu eksekusi pada grafik folder 05, 13, 21, 23 kini mengukur Python murni, sehingga angkanya
  lebih besar daripada versi numpy dan bergantung pada komputer yang menjalankan.
- Data studi kasus adalah **SIMULASI** (diberi catatan di bawah grafik); folder 15 adalah latihan
  matematika, bukan alat diagnosis medis.
