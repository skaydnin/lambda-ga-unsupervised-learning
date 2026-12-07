# Unsupervised Learning on λ-Ga Experimental Data

PCA dan K-Means pada kurva FB asymmetry vs waktu dari 21 run eksperimen (0,2649–10 K; 150 G). Analisis utama b5; b1 dan b3 digunakan sebagai uji sensitivitas, bukan sampel tambahan.

## Cara menjalankan
1. Letakkan file asli `lambda-Ga_forBRIN.zip` di folder ini (tidak disertakan karena izin publikasi dataset belum dikonfirmasi).
2. Jalankan `python -m pip install -r requirements.txt`.
3. Jalankan `python analysis.py --data lambda-Ga_forBRIN.zip`.

Output: `plots/` (6 plot) dan `results/` (skor PCA, cluster, silhouette, serta sensitivitas binning dan jendela waktu).

## Metode
- Satu baris matriks = satu run; satu fitur = asimetri terukur pada waktu bersama hingga 8 µs. Kolom Fit, suhu, nomor run, dan medan magnet tidak menjadi fitur. Error tidak menjadi fitur; bobot bersama per waktu = 1/median(error). Buang nilai error tidak valid (termasuk 1000). PCA melakukan mean-centering terhadap matriks berbobot. Tidak ada imputasi atau z-score per waktu.
- K-Means dilatih langsung pada matriks berbobot yang sama (bukan hanya dua PC). Pilih k dari 2–5 menurut silhouette tertinggi; `random_state=42`, `n_init=30`. Plot cluster menggunakan koordinat PCA untuk visualisasi.
- b5 memberikan 21 × 99 fitur, waktu 0,128–7,968 µs. Hasil b1/b3 diperiksa terpisah menggunakan run ID yang sama. Jendela awal dipilih untuk mengurangi pengaruh sinyal akhir yang lebih bising.

## Hasil
PC1 = 37,06%, PC2 = 8,83%, total = 45,89%. K-Means memilih k=2 (silhouette 0,202): 13 run bersuhu 0,2649–3,917 K dan 8 run 4,401–10 K. Keanggotaan identik untuk b1, b3, b5 pada jendela 8 µs (adjusted Rand index = 1). Jendela 10–12 µs juga menghasilkan keanggotaan yang sama, tetapi jendela 6 µs berbeda untuk sebagian binning. Silhouette relatif rendah, sehingga kelompok tidak terpisah kuat. Perbedaan pola terkait suhu bersifat eksploratif, bukan penentuan temperatur kritis.

## Plot
![PCA](plots/01_pca.png)
![K-Means](plots/02_kmeans.png)
![Silhouette](plots/03_silhouette.png)

## Catatan
Dataset sumber tidak dipublikasikan dalam paket ini. Pastikan izin pemilik data sebelum mengunggah plot/hasil turunan ke repositori publik. Gunakan repositori privat jika diperlukan.
