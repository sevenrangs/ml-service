# ML Service — Clustering Risiko Stok (App Warung Sembako)

Model K-Means yang mengelompokkan produk fisik ke dalam kategori risiko persediaan **Kritis / Waspada / Aman**, disimpan sebagai `.pkl` dan siap dipakai backend FastAPI tanpa training ulang.

## Struktur

```text
ml-service/
├── app/                        # FastAPI
│   ├── main.py                 # app + lifespan (model dimuat SEKALI saat startup)
│   ├── schemas.py              # Pydantic request/response
│   └── routers/clustering.py   # POST /predict/clustering, /predict/clustering/batch
├── stock_clustering/           # paket ML (dipakai training, notebook, dan backend)
│   ├── config.py               # path relatif, fitur, urutan risiko, rekomendasi
│   ├── features.py             # rekayasa fitur (dipanggil di dalam pipeline)
│   ├── preprocessing.py        # load, cleaning, Pipeline(FunctionTransformer → StandardScaler)
│   ├── evaluation.py           # scan k, elbow, metrik, stabilitas
│   ├── interpretation.py       # centroid → mapping risiko, profil cluster
│   ├── serialization.py        # simpan/muat artefak .pkl + metadata .json
│   ├── training.py             # orkestrasi training
│   └── inference.py            # StockClusteringPredictor, predict_clustering()
├── models/
│   ├── clustering_model.pkl
│   └── clustering_metadata.json
├── notebooks/clustering_analysis.ipynb   # EDA + analisis (sudah dieksekusi)
├── scripts/train_clustering.py
├── reports/figures/            # elbow/silhouette, scatter cluster, boxplot
├── data/dataset.csv            # konversi dari master_produk_persediaan.xlsx
├── tests/test_clustering.py    # 21 tes (model, serialization, API)
└── requirements.txt
```

## Quick start

```bash
cd ml-service
pip install -r requirements.txt
python scripts/train_clustering.py      # latih ulang (opsional; .pkl sudah tersedia)
python -m pytest tests -q               # 21 passed
uvicorn app.main:app --reload           # http://localhost:8000/docs
```

Semua path dihitung relatif terhadap folder `ml-service/`. Path model bisa dioverride lewat env `CLUSTERING_MODEL_PATH`.

## Ringkasan model

| Aspek | Nilai |
|---|---|
| Data latih | 126 produk fisik (130 baris − 4 non-fisik pulsa/token) |
| Input dari backend | `jumlah_stok`, `batas_minimum` |
| Fitur model (diturunkan di pipeline) | `rasio_stok_minimum = stok / minimum`, `selisih_stok = stok − minimum` |
| Preprocessing | `FunctionTransformer` → `StandardScaler` |
| Algoritma | KMeans, k=3, `n_init=20`, `random_state=42` |
| Silhouette | 0,711 |
| Davies-Bouldin | 0,481 |
| Calinski-Harabasz | 372,5 |
| Stabilitas (ARI antar-seed / bootstrap) | 1,00 / 1,00 |

### Kenapa fitur ini
- `product_id`, `nama_produk` → identitas, dibuang.
- `status_stok` → label hasil aturan stok vs minimum. Memakainya sebagai fitur = *leakage*; hanya dipakai untuk validasi eksternal.
- Harga, margin, nilai persediaan, kategori, pemasok → tidak mengukur risiko kehabisan stok. Uji empiris: menambah `nilai_persediaan` menurunkan silhouette ke 0,54 dan mengacak cluster berdasarkan nilai rupiah.
- Rasio + selisih menangkap posisi stok relatif dan absolut terhadap batas minimum (silhouette 0,71 vs 0,44–0,47 untuk kombinasi lain).

### Kenapa k=3
Elbow (kelengkungan inertia terbesar) di k=3: inertia 108 → 36 → 18. Silhouette tertinggi ada di k=5 (0,755), tetapi hanya +0,04 dan cluster tambahannya sekadar memecah produk overstock berdasarkan besarnya selisih — tidak ada level risiko baru. k=3 sesuai target bisnis.

### Interpretasi & mapping (diturunkan dari centroid)

| Kategori | Cluster ID | Produk | Rasio stok/minimum | Isi |
|---|---|---|---|---|
| Kritis | 2 | 42 | 0,00–0,80 | Seluruh produk `Habis` (11) + `Menipis` (31) |
| Waspada | 0 | 63 | 1,60–2,33 | Di atas minimum, cadangan ≈2× minimum |
| Aman | 1 | 21 | 3,60–4,33 | Cadangan besar, indikasi overstock |

Mapping dihitung otomatis: centroid rasio terendah → Kritis, tengah → Waspada, tertinggi → Aman. Nomor cluster **tidak** dianggap bermakna; bila model dilatih ulang dan nomornya bergeser, mapping ikut menyesuaikan.

Batas keputusan efektif (hasil probing): Kritis sampai stok ≈1,1× minimum (stok **tepat** di minimum tetap Kritis), Waspada sampai ≈2,9×, sisanya Aman.

## Integrasi backend

### Memuat artefak langsung
```python
import joblib
a = joblib.load("models/clustering_model.pkl")
a["preprocessor"], a["model"], a["feature_names"], a["cluster_mapping"]
# juga: a["model_features"], a["recommendations"], a["distance_thresholds"], a["version"]
```
`joblib.load` perlu paket `stock_clustering` bisa diimpor (pipeline mereferensikan `stock_clustering.features.compute_stock_features`). Jalankan dari `ml-service/` atau tambahkan folder itu ke `PYTHONPATH`.

### Fungsi inference reusable
```python
from stock_clustering.inference import predict_clustering
predict_clustering({"product_id": 101, "jumlah_stok": 3, "batas_minimum": 15})
predict_clustering([{...}, {...}])        # batch
```
Fungsi ini memvalidasi kelengkapan & nilai fitur, menyusun urutan fitur sesuai training, lalu memanggil **hanya** `.transform()` dan `.predict()`. Produk dengan `jenis_pengelolaan="non_fisik"` mengembalikan `risk_category="Tidak Berlaku"` tanpa diklasterkan.

### Endpoint

`POST /predict/clustering`
```json
{"product_id": 101, "jumlah_stok": 3, "batas_minimum": 15}
```
Response (output nyata dari server):
```json
{
  "success": true,
  "data": {
    "product_id": 101,
    "cluster_id": 2,
    "risk_category": "Kritis",
    "recommendation": "Stok di bawah batas minimum. Prioritaskan restock segera.",
    "features": {"rasio_stok_minimum": 0.2, "selisih_stok": -12.0},
    "distance_to_centroid": 0.5473,
    "outside_training_range": false,
    "model_version": "1.0.0"
  }
}
```
- `POST /predict/clustering/batch` → `{"products": [...]}`, mengembalikan `data` + `summary` jumlah per kategori (cocok untuk dashboard).
- `GET /health` → versi model & mapping.
- Input tidak valid (fitur hilang, stok negatif, minimum ≤ 0) → HTTP 422 `{"success": false, "error": ...}`.
- `outside_training_range: true` artinya input jauh dari data latih (jarak > 1,5× jarak maksimum training di cluster itu); kategorinya tetap diberikan tetapi sebaiknya ditinjau.

**Memasang ke backend yang sudah ada:** cukup `app.include_router(clustering.router)` dan muat `StockClusteringPredictor` sekali di lifespan/startup ke `app.state.predictor` (lihat `app/main.py`).

## Validasi yang dijalankan (`tests/`)
- Artefak memiliki semua kunci wajib; tidak ada fitur identitas/`status_stok`.
- Simpan → muat ulang → prediksi identik; prediksi inference = label training.
- Inference tidak mengubah `mean_`/`scale_` scaler maupun centroid (tidak ada refit).
- Fitur turunan di pipeline cocok dengan kolom di dataset.
- Kritis tepat sama dengan himpunan produk di bawah minimum.
- Urutan key input tidak memengaruhi hasil; validasi error; produk non-fisik; flag out-of-range.
- API: single, batch, 422, model dimuat sekali.

## Keterbatasan (penting dibaca)
1. **Tidak ada data penjualan/permintaan.** Model mengukur posisi stok terhadap batas minimum, bukan memprediksi kapan stok habis. Produk laris dengan stok 2× minimum bisa lebih berisiko daripada yang diindikasikan "Waspada". Tambahkan fitur seperti rata-rata penjualan harian / *days of cover* begitu data transaksi tersedia.
2. **Jumlah stok sintetis** (`sumber_data_persediaan = sintetis_terstruktur`). Celah tegas pada rasio (0,8–1,6 dan 2,3–3,6) berasal dari pola pembangkitan data, itulah sebabnya silhouette tinggi. Latih ulang dengan stok riil sebelum dipakai untuk keputusan nyata.
3. **Waspada bersifat relatif**: pada aturan `status_stok`, produk ini tetap `Normal`.
4. Data latih kecil (126 produk). Clustering tidak punya *accuracy*/F1; ARI 0,58 terhadap `status_stok` bukan skor akurasi, melainkan cerminan bahwa label aturan hanya punya satu kelas di atas minimum.
5. Untuk aturan biner "di bawah minimum atau tidak", perbandingan sederhana `stok < minimum` sudah cukup; nilai tambah model adalah pemisahan cadangan tipis vs besar.

## Retraining
```bash
python scripts/train_clustering.py            # k dipilih otomatis (elbow), wajib = 3 agar bisa dipetakan
python scripts/train_clustering.py --k 3      # paksa k
```
Training gagal secara eksplisit bila k terpilih ≠ 3, agar mapping risiko tidak dibuat sembarangan. Naikkan `MODEL_VERSION` di `config.py` setiap retraining.
