# Panduan Integrasi API — Stock Risk Clustering (`ml-service`)

Dokumen ini ditujukan untuk **tim backend** yang akan memanggil ML Service yang di-hosting di VPS terpisah.

---

## 1. Informasi Koneksi & Autentikasi

- **Base URL**: `https://<subdomain-ml-anda>` (diberikan oleh tim ML)
- **Content-Type**: `application/json`
- **Autentikasi**: Wajib kirim header berikut pada semua endpoint `/predict/*`:
  ```http
  X-API-Key: <ML_API_KEY>
  ```
- **Simpan di `.env` backend** (jangan di-hardcode di kode atau dikirim ke frontend/browser):
  ```env
  ML_SERVICE_BASE_URL=https://ml.domain-anda.com
  ML_SERVICE_API_KEY=<isi-dari-tim-ml>
  ```

---

## 2. Daftar Endpoint

### A. Health Check
`GET /health` *(tanpa API key, untuk monitoring/readiness)*

**Response `200 OK`:**
```json
{
  "status": "ok",
  "model_version": "1.0.0",
  "input_features": ["jumlah_stok", "batas_minimum"],
  "cluster_mapping": {
    "2": "Kritis",
    "0": "Waspada",
    "1": "Aman"
  }
}
```

---

### B. Prediksi 1 Produk
`POST /predict/clustering`

**Request Body:**
```json
{
  "product_id": "PRD-001",
  "jumlah_stok": 3,
  "batas_minimum": 15,
  "jenis_pengelolaan": "fisik"
}
```

| Field | Tipe | Wajib | Aturan |
|---|---|---|---|
| `product_id` | `string \| int` | Opsional | Dikembalikan apa adanya di response untuk pencocokan |
| `jumlah_stok` | `number` | Wajib jika `fisik` | `>= 0` |
| `batas_minimum` | `number` | Wajib jika `fisik` | `> 0` |
| `jenis_pengelolaan` | `"fisik" \| "non_fisik"` | Opsional (default `"fisik"`) | Gunakan `"non_fisik"` untuk pulsa/token |

**Response `200 OK` (produk fisik):**
```json
{
  "success": true,
  "data": {
    "product_id": "PRD-001",
    "cluster_id": 2,
    "risk_category": "Kritis",
    "recommendation": "Stok di bawah batas minimum. Prioritaskan restock segera.",
    "features": {
      "rasio_stok_minimum": 0.2,
      "selisih_stok": -12.0
    },
    "distance_to_centroid": 0.5473,
    "outside_training_range": false,
    "model_version": "1.0.0"
  }
}
```

**Response `200 OK` (produk `non_fisik`):**
```json
{
  "success": true,
  "data": {
    "product_id": "PRD-127",
    "cluster_id": null,
    "risk_category": "Tidak Berlaku",
    "recommendation": "Produk non-fisik (mis. pulsa/token) tidak memiliki stok fisik; tidak diklasterkan.",
    "features": null,
    "distance_to_centroid": null,
    "outside_training_range": null,
    "model_version": "1.0.0"
  }
}
```

---

### C. Prediksi Batch (Disarankan untuk Dashboard / Sinkronisasi)
`POST /predict/clustering/batch`

Kirim **1 hingga 1.000 produk** dalam satu HTTP request untuk menghindari overhead jaringan per produk.

**Request Body:**
```json
{
  "products": [
    {"product_id": "PRD-001", "jumlah_stok": 0, "batas_minimum": 10},
    {"product_id": "PRD-002", "jumlah_stok": 20, "batas_minimum": 10},
    {"product_id": "PRD-003", "jumlah_stok": 40, "batas_minimum": 10},
    {"product_id": "PRD-127", "jenis_pengelolaan": "non_fisik"}
  ]
}
```

**Response `200 OK`:**
```json
{
  "success": true,
  "count": 4,
  "summary": {
    "Kritis": 1,
    "Waspada": 1,
    "Aman": 1,
    "Tidak Berlaku": 1
  },
  "data": [
    { "product_id": "PRD-001", "cluster_id": 2, "risk_category": "Kritis", "..." : "..." },
    { "product_id": "PRD-002", "cluster_id": 0, "risk_category": "Waspada", "..." : "..." },
    { "product_id": "PRD-003", "cluster_id": 1, "risk_category": "Aman", "..." : "..." },
    { "product_id": "PRD-127", "cluster_id": null, "risk_category": "Tidak Berlaku", "..." : "..." }
  ]
}
```

---

## 3. Format Error Standar

Semua error (`401`, `422`, `500`) mengembalikan bentuk JSON seragam:

```json
{
  "success": false,
  "error": "Invalid or missing API key"
}
```

| HTTP Status | Penyebab | Tindakan Backend |
|---|---|---|
| `401` | Header `X-API-Key` kosong atau salah | Periksa `ML_SERVICE_API_KEY` di env backend |
| `422` | Payload tidak valid (`jumlah_stok < 0`, `batas_minimum <= 0`, field wajib hilang, `products` kosong atau > 1000) | Validasi data sebelum dikirim |
| `5xx` / timeout | Gangguan sementara di jaringan/VPS ML | Terapkan fallback/cache agar fitur transaksi utama tetap berjalan |

---

## 4. Contoh Implementasi di Backend

### Node.js / Express / NestJS (`fetch`)
```javascript
export async function predictStockBatch(products) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 10000); // 10 detik

  try {
    const res = await fetch(`${process.env.ML_SERVICE_BASE_URL}/predict/clustering/batch`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-API-Key": process.env.ML_SERVICE_API_KEY,
      },
      body: JSON.stringify({ products }),
      signal: controller.signal,
    });

    const body = await res.json();
    if (!res.ok || !body.success) {
      throw new Error(`ML Service error (${res.status}): ${JSON.stringify(body.error)}`);
    }
    return body;
  } finally {
    clearTimeout(timeout);
  }
}
```

### Laravel / PHP (`Http` Facade)
```php
use Illuminate\Support\Facades\Http;

$response = Http::baseUrl(config('services.ml.url'))
    ->withHeaders(['X-API-Key' => config('services.ml.key')])
    ->connectTimeout(3)
    ->timeout(10)
    ->retry(2, 300)
    ->post('/predict/clustering/batch', [
        'products' => $products,
    ]);

$response->throw();
$result = $response->json(); // ['success' => true, 'count' => ..., 'summary' => ..., 'data' => [...]]
```

### Python (`httpx`)
```python
import os
import httpx

async def predict_stock_batch(products: list[dict]) -> dict:
    async with httpx.AsyncClient(
        base_url=os.environ["ML_SERVICE_BASE_URL"],
        headers={"X-API-Key": os.environ["ML_SERVICE_API_KEY"]},
        timeout=httpx.Timeout(10.0, connect=3.0),
    ) as client:
        resp = await client.post("/predict/clustering/batch", json={"products": products})
        resp.raise_for_status()
        return resp.json()
```

---

## 5. Best Practices Integrasi

1. **Gunakan `/predict/clustering/batch`** untuk halaman daftar produk atau dashboard (1 panggilan HTTP untuk semua produk, bukan loop per produk).
2. **Pasang timeout ketat** (`connect: 3s`, `read: 10s`) dan **jangan blokir alur kasir/transaksi** bila ML service sedang tidak dapat dijangkau (tampilkan hasil cache terakhir atau fallback).
3. **Pahami field `outside_training_range`**: jika `true`, stok berada jauh di luar rentang data latih; kategori tetap valid dikembalikan, tetapi dapat ditandai di log/admin.
4. **Simpan/cek `model_version`** dari response bila backend melakukan caching hasil prediksi, agar cache otomatis invalid saat versi model naik.
5. **Catatan data model v1.0.0**: model saat ini dilatih dengan 126 produk stok sintetis tanpa histori penjualan harian, sehingga kategori risiko merefleksikan posisi stok terhadap `batas_minimum`.
