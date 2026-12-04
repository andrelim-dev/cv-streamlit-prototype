# 🐦 Indian Bird Classifier

Aplikasi web berbasis **Streamlit** untuk mengidentifikasi spesies burung India dari sebuah foto. Pengguna cukup mengunggah gambar, lalu model **EfficientNetV2M** akan menampilkan prediksi spesies beserta tingkat keyakinannya (_confidence_).

Model dan daftar kelas disimpan di Hugging Face Hub pada repositori
[`dree25/indian-bird-classifier-efficientnetv2m`](https://huggingface.co/dree25/indian-bird-classifier-efficientnetv2m) dan diunduh otomatis saat aplikasi pertama kali dijalankan.

---

## Daftar Isi

1. [Fitur](#fitur)
2. [Cara Kerja Program](#cara-kerja-program)
3. [Struktur Proyek](#struktur-proyek)
4. [Teknologi dan Dependensi](#teknologi-dan-dependensi)
5. [Konfigurasi](#konfigurasi)
6. [Membuat Token Hugging Face](#membuat-token-hugging-face)
7. [Menjalankan Secara Lokal](#menjalankan-secara-lokal)
8. [Deploy ke Streamlit Community Cloud](#deploy-ke-streamlit-community-cloud)
9. [Troubleshooting](#troubleshooting)

---

## Fitur

- **Unggah gambar** berformat JPG, JPEG, atau PNG.
- **Pratinjau gambar** yang diunggah sebelum diklasifikasi.
- Tombol **"Klasifikasi Jenis Burung"** untuk menjalankan prediksi.
- **Kartu prediksi teratas** berisi nama spesies dan persentase _confidence_.
- **Peringkat Top-3** dengan _progress bar_ untuk setiap kemungkinan spesies.
- **Sidebar** berisi informasi model (arsitektur, ukuran input, Top-K, format file) dan tips memotret.
- **Tampilan kustom** (tema hijau hutan dan kuning amber) melalui CSS dan `.streamlit/config.toml`.
- **Penanganan error** yang jelas saat model gagal dimuat, gambar gagal dibaca, atau inferensi gagal.

---

## Cara Kerja Program

### 1. Memuat model — `load_model()`

- Membaca token dari `st.secrets["HF_TOKEN"]`.
- Mengunduh dua file dari Hugging Face Hub menggunakan `hf_hub_download`:
  - `best_base_model.keras`: bobot dan arsitektur model.
  - `class_names.json`: daftar nama kelas (spesies burung).
- Memuat model dengan `tf.keras.models.load_model(..., compile=False)` karena model hanya dipakai untuk inferensi.
- Fungsi ini diberi dekorator `@st.cache_resource`, sehingga model **hanya diunduh dan dimuat sekali**. Interaksi pengguna berikutnya memakai model yang sudah tersimpan di memori.

Jika proses ini gagal, aplikasi menampilkan pesan _"Gagal memuat model: ..."_ dan berhenti (`st.stop()`).

### 2. Preprocessing — `preprocess_uploaded()`

- Gambar didekode dengan `tf.io.decode_image` menjadi tensor 3 kanal (RGB). Animasi seperti GIF bergerak tidak diikutkan (`expand_animations=False`).
- Jika TensorFlow gagal membaca format gambar, program beralih ke **Pillow** (`Image.open(...).convert("RGB")`) sebagai cadangan.
- Gambar diubah ukurannya menjadi **384 × 384** piksel (`IMG_SIZE`). Program tidak melakukan normalisasi piksel secara manual; tensor langsung diteruskan ke model.

### 3. Inferensi dan peringkat

- Tensor diberi dimensi _batch_ (`image_tensor[tf.newaxis, ...]`) lalu diprediksi dengan `model.predict`.
- Program memastikan jumlah nama kelas sama dengan jumlah output model. Jika tidak sama, muncul error.
- Probabilitas diurutkan dengan `np.argsort` dan diambil **3 teratas** (`TOP_K = 3`).

### 4. Tampilan hasil

Tiga fungsi _helper_ menyusun tampilan HTML/CSS:

| Fungsi                    | Kegunaan                                                                 |
| ------------------------- | ------------------------------------------------------------------------ |
| `render_top_card()`       | Kartu besar berisi spesies dengan probabilitas tertinggi.                |
| `render_prediction_row()` | Baris peringkat Top-K lengkap dengan _progress bar_.                     |
| `render_empty_state()`    | Tampilan petunjuk saat belum ada gambar atau gambar belum diklasifikasi. |

Nama kelas di-_escape_ dengan `html.escape` sebelum disisipkan ke HTML agar aman ditampilkan.

### Tata letak halaman

- **Header (hero)**: judul aplikasi dan deskripsi singkat.
- **Status**: penanda _"Model berhasil dimuat!"_ setelah model siap.
- **Kolom kiri (01 · Upload gambar)**: area unggah, pratinjau, dan tombol klasifikasi.
- **Kolom kanan (02 · Hasil klasifikasi)**: kartu prediksi teratas dan peringkat Top-3.
- **Sidebar**: informasi model, tips, dan tautan ke repositori model.

---

## Struktur Proyek

```
03_Source_Code/
├── .streamlit/
│   ├── config.toml      # Tema tampilan Streamlit (warna & font)
│   └── secrets.toml     # Token Hugging Face. HANYA LOKAL, jangan di-commit
├── .gitignore           # Mengecualikan .venv/ dan .streamlit/secrets.toml dari Git
├── app.py               # Kode utama aplikasi Streamlit
├── requirements.txt     # Daftar library Python beserta versinya
└── README.md            # Dokumentasi proyek
```

---

## Teknologi dan Dependensi

Python yang digunakan: **3.13**

| Library           | Versi  | Kegunaan                                       |
| ----------------- | ------ | ---------------------------------------------- |
| `streamlit`       | 1.61.1 | Framework antarmuka web                        |
| `tensorflow`      | 2.21.0 | Dekode gambar, resize, dan inferensi model     |
| `keras`           | 3.13.2 | Format dan pemuatan model `.keras`             |
| `huggingface_hub` | 1.33.0 | Mengunduh model dari Hugging Face Hub          |
| `pillow`          | 11.3.0 | Membaca gambar (pratinjau dan cadangan dekode) |
| `numpy`           | 2.4.6  | Mengurutkan probabilitas prediksi              |

---

## Konfigurasi

### Konstanta di `app.py`

| Konstanta  | Nilai                                           | Keterangan                               |
| ---------- | ----------------------------------------------- | ---------------------------------------- |
| `REPO_ID`  | `dree25/indian-bird-classifier-efficientnetv2m` | Repositori model di Hugging Face Hub     |
| `IMG_SIZE` | `(384, 384)`                                    | Ukuran input gambar untuk model          |
| `TOP_K`    | `3`                                             | Jumlah prediksi teratas yang ditampilkan |

### Tema — `.streamlit/config.toml`

File ini mengatur tema terang dengan warna utama `#2F6B4F` (hijau hutan) dan latar `#F7F5EF`. File ini **perlu ikut di-commit** ke GitHub agar tema yang sama dipakai saat deploy.

### Secret — `HF_TOKEN`

Aplikasi **selalu** membaca `st.secrets["HF_TOKEN"]` saat memuat model. Secret ini wajib ada, baik saat dijalankan lokal maupun di Streamlit Community Cloud, walaupun repositori modelnya publik.

Format secret (TOML):

```toml
HF_TOKEN = "hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
```

> ⚠️ **Jangan pernah meng-commit token asli ke GitHub.** File `.streamlit/secrets.toml` sudah tercantum di `.gitignore`.

---

## Membuat Token Hugging Face

1. Masuk ke [huggingface.co](https://huggingface.co) dan login.
2. Klik foto profil → **Settings** → **Access Tokens**.
3. Klik **Create new token**, pilih tipe **Read**, beri nama (misalnya `streamlit-bird-app`), lalu buat token.
4. Salin token yang diawali `hf_...` dan simpan di tempat aman. Token ini dipakai di langkah-langkah berikutnya.

> Jika repositori model bersifat privat, pastikan akun pemilik token memiliki akses ke repositori tersebut.

---

## Menjalankan Secara Lokal

### 1. Masuk ke folder proyek

```bash
cd path/ke/folder/proyek
```

### 2. Buat dan aktifkan virtual environment

**Windows (PowerShell):**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

Cek versi Python di dalam virtual environment:

```bash
python --version
```

### 3. Instal dependensi

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> Instalasi TensorFlow berukuran cukup besar dan bisa memakan waktu beberapa menit.

### 4. Buat file secret

Buat file `.streamlit/secrets.toml` (jika belum ada) dengan isi:

```toml
HF_TOKEN = "hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
```

### 5. Jalankan aplikasi

```bash
streamlit run app.py
```

Buka browser ke **http://localhost:8501**. Saat pertama kali dijalankan, model akan diunduh dari Hugging Face Hub, jadi tunggu sampai muncul tulisan _"Model berhasil dimuat!"_.

---

## Deploy ke Streamlit Community Cloud

Streamlit Community Cloud adalah layanan gratis untuk meng-hosting aplikasi Streamlit langsung dari repositori GitHub. Ikuti langkah-langkah berikut secara berurutan.

### Langkah A — Persiapan

Sebelum mengunggah ke GitHub, pastikan:

- [ ] File `app.py` dan `requirements.txt` berada di **root** folder proyek.
- [ ] File `.gitignore` berisi `.venv/` dan `.streamlit/secrets.toml`.
- [ ] Anda sudah memiliki akun [GitHub](https://github.com) dan token Hugging Face.
- [ ] Git sudah terinstal (cek dengan `git --version`).

### Langkah B — Unggah proyek ke GitHub

1. **Buat repositori baru di GitHub**
   - Buka [github.com/new](https://github.com/new).
   - Isi nama repositori, misalnya `indian-bird-classifier`.
   - Pilih **Public** atau **Private**.
   - **Jangan** centang _Add a README file_, _Add .gitignore_, atau _Choose a license_, karena file tersebut sudah ada di proyek dan bisa menyebabkan konflik saat push pertama.
   - Klik **Create repository**, lalu salin URL repositori (contoh: `https://github.com/username/indian-bird-classifier.git`).

2. **Inisialisasi Git dan commit file proyek.** Jalankan dari folder proyek:

   ```bash
   git init
   git add .
   git status
   ```

   > 🔍 **Periksa hasil `git status` dengan teliti.** Pastikan `.streamlit/secrets.toml` dan folder `.venv/` **tidak** ada di daftar file yang akan di-commit. File yang seharusnya muncul: `.gitignore`, `.streamlit/config.toml`, `README.md`, `app.py`, dan `requirements.txt`.

   Jika sudah benar, lanjutkan:

   ```bash
   git commit -m "Initial commit: Indian Bird Classifier"
   git branch -M main
   ```

3. **Hubungkan ke GitHub dan push:**

   ```bash
   git remote add origin https://github.com/username/indian-bird-classifier.git
   git push -u origin main
   ```

   Ganti URL di atas dengan URL repositori Anda. Jika diminta login, ikuti proses autentikasi GitHub (browser atau _Personal Access Token_).

4. Buka halaman repositori di GitHub dan pastikan semua file, termasuk folder `.streamlit/` yang berisi `config.toml`, sudah terunggah.

> 💡 Unggah lewat browser (_drag & drop_ di GitHub) bisa melewatkan folder tersembunyi seperti `.streamlit`. Karena itu, sebaiknya gunakan Git lewat terminal seperti langkah di atas.

### Langkah C — Buat aplikasi di Streamlit Community Cloud

1. Buka [share.streamlit.io](https://share.streamlit.io) dan login menggunakan akun **GitHub**.
2. Jika diminta, berikan izin agar Streamlit dapat mengakses repositori GitHub Anda. Untuk repositori privat, izin akses repositori privat juga harus diberikan.
3. Klik tombol **Create app** di pojok kanan atas.
4. Saat muncul pertanyaan _"Do you already have an app?"_, pilih **Yup, I have an app**.
5. Isi formulir deploy:

   | Kolom              | Isi                                                                                           |
   | ------------------ | --------------------------------------------------------------------------------------------- |
   | Repository         | `username/indian-bird-classifier`                                                             |
   | Branch             | `main`                                                                                        |
   | Main file path     | `app.py`                                                                                      |
   | App URL (opsional) | Subdomain pilihan, misalnya `indian-bird-classifier` → `indian-bird-classifier.streamlit.app` |

   Sebagai alternatif, gunakan opsi **Paste GitHub URL** dan tempel tautan ke file `app.py` di GitHub.

### Langkah D — Atur Advanced settings (Python & Secrets)

Langkah ini **wajib** sebelum menekan Deploy.

1. Klik **Advanced settings**.
2. Pada dropdown **Python version**, pilih **3.13** agar sama dengan versi yang dipakai saat pengembangan. Versi default Community Cloud adalah 3.12.
3. Pada kolom **Secrets**, tempel isi berikut (format TOML) dengan token Anda:

   ```toml
   HF_TOKEN = "hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
   ```

4. Klik **Save**, lalu klik **Deploy**.

> ⚠️ Versi Python **tidak dapat diubah setelah aplikasi di-deploy**. Jika ingin menggantinya, aplikasi harus dihapus lalu di-deploy ulang (lihat Langkah F).

### Langkah E — Pantau proses build

- Streamlit akan memasang semua library dari `requirements.txt`. Proses pertama bisa memakan **beberapa menit** karena TensorFlow berukuran besar.
- Setelah instalasi selesai, aplikasi akan mengunduh model dari Hugging Face Hub saat pertama kali dibuka.
- Untuk melihat log, buka aplikasi lalu klik **Manage app** di pojok kanan bawah. Log hanya terlihat oleh pengguna yang memiliki akses tulis ke repositori.
- Deploy berhasil jika halaman aplikasi menampilkan _"Model berhasil dimuat!"_. Coba unggah sebuah foto burung untuk memastikan klasifikasi berjalan.

### Langkah F — Mengelola aplikasi setelah deploy

| Kebutuhan                  | Cara                                                                                                                                                                                                                                 |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Memperbarui kode**       | Lakukan `git add`, `git commit`, lalu `git push` ke branch `main`. Aplikasi akan diperbarui otomatis. Perubahan pada `requirements.txt` memicu instalasi ulang library.                                                              |
| **Mengubah secret**        | Di [share.streamlit.io](https://share.streamlit.io), klik ikon **⋮** di samping aplikasi → **Settings** → **Secrets**, ubah isinya, lalu simpan.                                                                                     |
| **Reboot aplikasi**        | Klik **⋮** di samping aplikasi → **Reboot**, atau dari halaman aplikasi: **Manage app** → **⋮** → **Reboot app**.                                                                                                                    |
| **Mengganti versi Python** | Catat pengaturan aplikasi (repositori, branch, file utama, subdomain, secrets), hapus aplikasi (**⋮** → **Delete**), lalu deploy ulang dengan versi Python yang baru di **Advanced settings**. Subdomain bisa langsung dipakai lagi. |
| **Membagikan aplikasi**    | Bagikan URL `https://<subdomain>.streamlit.app`. Visibilitas aplikasi bisa diatur di **Settings → Sharing**.                                                                                                                         |

> 😴 **Aplikasi tertidur (sleep):** aplikasi yang tidak dikunjungi selama 12 jam akan masuk mode tidur. Siapa pun yang membuka aplikasi dapat membangunkannya dengan mengklik tombol **"Yes, get this app back up!"**. Setelah bangun, model akan dimuat ulang, jadi tunggu beberapa saat.

---

## Troubleshooting

| Gejala                                                                                   | Kemungkinan penyebab                                                                                                            | Solusi                                                                                                                                                           |
| ---------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Muncul _"Gagal memuat model: 'HF_TOKEN'"_ atau error terkait `st.secrets`                | Secret `HF_TOKEN` belum diisi                                                                                                   | Lokal: buat `.streamlit/secrets.toml`. Cloud: isi di **Settings → Secrets**, lalu reboot aplikasi.                                                               |
| Error `401 Unauthorized` / `403 Forbidden` / `RepositoryNotFoundError` saat memuat model | Token salah, kedaluwarsa, atau tidak punya akses ke repositori model                                                            | Buat token baru bertipe **Read** dan pastikan akun pemilik token punya akses ke repositori model.                                                                |
| Build gagal saat memasang `tensorflow`                                                   | Versi Python tidak cocok dengan versi TensorFlow di `requirements.txt`                                                          | Pastikan Python yang dipilih **3.13**. Jika salah, hapus aplikasi lalu deploy ulang dengan versi yang benar.                                                     |
| _"This app has gone over its resource limits"_ atau halaman _"Oh no."_                   | TensorFlow dan model EfficientNetV2M membutuhkan memori besar, sementara batas memori Community Cloud terbatas (sekitar 2,7 GB) | Reboot aplikasi. Jika sering terjadi, kurangi beban memori, misalnya dengan model yang lebih kecil.                                                              |
| Tema/warna aplikasi berbeda dari versi lokal                                             | `.streamlit/config.toml` tidak ikut ter-push ke GitHub                                                                          | Pastikan file tersebut ada di repositori, lalu push ulang.                                                                                                       |
| _"Gagal membaca gambar"_                                                                 | File rusak atau bukan gambar yang valid                                                                                         | Gunakan file JPG, JPEG, atau PNG yang valid.                                                                                                                     |
| _"Jumlah class names tidak sesuai dengan jumlah output model"_                           | `class_names.json` tidak cocok dengan model di Hugging Face Hub                                                                 | Pastikan kedua file di repositori model berasal dari proses pelatihan yang sama.                                                                                 |
| `secrets.toml` terlanjur ter-commit ke GitHub                                            | `.gitignore` tidak berlaku untuk file yang sudah di-commit sebelumnya                                                           | Segera **cabut (revoke) token** di Hugging Face dan buat token baru. Hapus file dari Git dengan `git rm --cached .streamlit/secrets.toml`, lalu commit dan push. |

---

Dibuat dengan **Streamlit** · **TensorFlow** · **Hugging Face Hub**
