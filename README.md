# Segmentasi Nasabah Kartu Kredit

Aplikasi Streamlit untuk mengelompokkan nasabah kartu kredit berdasarkan perilaku transaksi selama 6 bulan. Final project Data Mining dan Visualisasi, Statistika ITS.

Tiga metode dibandingkan (K-Means, K-Medoids, Agglomerative Ward) untuk 2 sampai 10 segmen. Model akhir adalah K-Means dengan 4 segmen: silhouette 0,272, unggul di ketiga metrik evaluasi pada k = 4.

## Menjalankan aplikasi

Butuh Python 3.11 sampai 3.14.

```
pip install -r app/requirements.txt
streamlit run app/app.py
```

`python app/model.py` memeriksa bahwa prediksi aplikasi sama dengan hasil notebook.

## Isi

| Folder | Isi |
|---|---|
| `app/` | Aplikasi Streamlit dan fungsi prediksi |
| `notebooks/` | Analisis lengkap beserta output: preprocessing, EDA, PCA, modeling, evaluasi |
| `data/` | Data bersih dengan label segmen |
| `results/` | Pipeline, model, dan tabel hasil |

Untuk menjalankan ulang notebook, unduh `CC GENERAL.csv` dari Kaggle ke folder `data/`, lalu pasang juga `kmedoids`, `seaborn`, `matplotlib`, dan `scipy`.

## Sumber data

[Credit Card Dataset for Clustering](https://www.kaggle.com/datasets/arjunbhasin2013/ccdata), Kaggle, lisensi CC0.
