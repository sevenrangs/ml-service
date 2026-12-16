# Panduan Deploy Production `ml-service` di VPS Pribadi

Arsitektur deployment:

```text
[VPS Tim Fullstack/Backend]
        │  HTTPS + Header X-API-Key
        ▼
[Reverse Proxy: Caddy / Nginx (Port 443)]  <-- VPS Pribadi (ML)
        │  HTTP internal (127.0.0.1:8000)
        ▼
[Docker Container: warung-ml-service]
```

Dengan arsitektur ini:
- VPS tim fullstack **tidak** terbebani Python/ML runtime; backend cukup memanggil REST API lewat HTTPS.
- Port aplikasi (`8000`) hanya bind ke `127.0.0.1` sehingga tidak bisa diakses langsung dari internet tanpa melewati HTTPS + reverse proxy.
- Semua endpoint `/predict/*` dilindungi `X-API-Key` (service otomatis menolak startup bila `APP_ENV=production` tetapi `ML_API_KEY` kosong).

---

## Prasyarat VPS
- Ubuntu 22.04 / 24.04 (minimal 1 vCPU, 512 MB–1 GB RAM, disk 10 GB).
- Docker & Docker Compose plugin (`docker compose version`).
- Domain atau subdomain (mis. `ml.domain-anda.com`) dengan DNS **A record** mengarah ke IP publik VPS ini.

---

## 1. Amankan Firewall VPS (UFW)
Hanya buka SSH, HTTP (untuk challenge SSL), dan HTTPS:

```bash
sudo ufw allow OpenSSH
sudo ufw allow 80/tcp
sudo ufw allow 443/tcp
sudo ufw enable
sudo ufw status
```

---

## 2. Clone Repo & Siapkan `.env`

```bash
git clone <URL_REPO_ANDA> ml-service
cd ml-service
cp .env.example .env
```

Generate API key yang kuat (64 karakter hex):

```bash
openssl rand -hex 32
```

Edit `.env` (`nano .env`) dan pastikan konfigurasi produksi seperti berikut:

```env
APP_ENV=production
ML_API_KEY=<tempel-hasil-openssl-rand-hex-32>
ENABLE_DOCS=false
CORS_ALLOW_ORIGINS=
HOST_PORT=8000
WORKERS=2
CLUSTERING_MODEL_PATH=models/clustering_model.pkl
```

Batasi izin file `.env`:

```bash
chmod 600 .env
```

---

## 3. Jalankan Container dengan Docker Compose

```bash
docker compose up -d --build
```

Verifikasi container sehat (`healthy`) dan respons lokal berjalan:

```bash
docker compose ps
docker compose logs --tail=30
curl -s http://127.0.0.1:8000/health
```

Uji autentikasi lokal (harus `401` tanpa key, dan `200` dengan key):

```bash
# Harus 401 Unauthorized
curl -i -X POST http://127.0.0.1:8000/predict/clustering \
  -H "Content-Type: application/json" \
  -d '{"product_id":"PRD-001","jumlah_stok":3,"batas_minimum":15}'

# Harus 200 OK
curl -i -X POST http://127.0.0.1:8000/predict/clustering \
  -H "Content-Type: application/json" \
  -H "X-API-Key: <ML_API_KEY_ANDA>" \
  -d '{"product_id":"PRD-001","jumlah_stok":3,"batas_minimum":15}'
```

---

## 4. Pasang Reverse Proxy HTTPS (Pilih Salah Satu)

### Opsi A: Caddy (Paling Praktis, SSL Otomatis)
1. Install Caddy sesuai dokumentasi resmi Ubuntu, lalu salin template:
   ```bash
   sudo cp deploy/Caddyfile /etc/caddy/Caddyfile
   sudo nano /etc/caddy/Caddyfile   # ganti ml.domain-anda.com
   sudo systemctl reload caddy
   ```
2. (Opsional, disarankan) Buka komentar blok `@blocked` di `Caddyfile` dan isi IP publik VPS tim fullstack agar hanya server backend yang bisa mengakses ML service.

### Opsi B: Nginx + Certbot (Jika Nginx Sudah Terpasang di VPS)
1. Salin template site dan aktifkan:
   ```bash
   sudo cp deploy/nginx.conf /etc/nginx/sites-available/ml-service
   sudo nano /etc/nginx/sites-available/ml-service   # ganti ml.domain-anda.com
   sudo ln -s /etc/nginx/sites-available/ml-service /etc/nginx/sites-enabled/
   sudo nginx -t && sudo systemctl reload nginx
   ```
2. Pasang SSL Let's Encrypt:
   ```bash
   sudo apt install -y certbot python3-certbot-nginx
   sudo certbot --nginx -d ml.domain-anda.com
   ```
3. (Opsional, disarankan) Aktifkan `allow <IP_VPS_BACKEND>; deny all;` di `/etc/nginx/sites-available/ml-service` lalu reload Nginx.

---

## 5. Verifikasi dari Luar (HTTPS)

```bash
curl -s https://ml.domain-anda.com/health
curl -s -X POST https://ml.domain-anda.com/predict/clustering \
  -H "Content-Type: application/json" \
  -H "X-API-Key: <ML_API_KEY_ANDA>" \
  -d '{"product_id":"PRD-001","jumlah_stok":3,"batas_minimum":15}'
```

Setelah sukses, kirim dokumen [docs/BACKEND_INTEGRATION.md](./BACKEND_INTEGRATION.md) beserta **Base URL** (`https://ml.domain-anda.com`) dan **`ML_API_KEY`** (lewat kanal aman, bukan commit ke git) kepada tim backend.

---

## 6. Operasional Harian

- **Update kode / model baru**:
  ```bash
  git pull
  docker compose up -d --build
  ```
- **Lihat log real-time**:
  ```bash
  docker compose logs -f ml-service
  ```
- **Rotasi API Key**:
  Ubah `ML_API_KEY` di `.env`, jalankan `docker compose up -d --force-recreate`, lalu perbarui env di server tim backend.
