# Program Deteksi Objek dan Orang dalam Ruangan

Program Python untuk mendeteksi objek dan menghitung jumlah orang dalam ruangan menggunakan YOLOv8 (You Only Look Once version 8) dari Ultralytics.

## Fitur

- 🎥 **Deteksi Real-time dari Kamera**: Deteksi objek dan orang secara langsung dari webcam
- 📹 **Deteksi dari Video**: Proses file video dan simpan hasilnya
- 🖼️ **Deteksi dari Gambar**: Analisis gambar statis
- 👥 **Penghitungan Orang**: Otomatis menghitung jumlah orang terdeteksi
- 📦 **Deteksi Multi-Objek**: Mendeteksi 80+ jenis objek (kursi, meja, laptop, dll)
- 📊 **Statistik Real-time**: Menampilkan FPS dan jumlah objek terdeteksi
- 💾 **Simpan Hasil**: Opsi menyimpan screenshot dan video hasil deteksi

## Instalasi

### 1. Clone atau Download Repository

```bash
cd "c:\Users\Acer\OneDrive - Universitas Brawijaya\Documents\Riset\deteksi_jumlah_orang"
```

### 2. Install Dependencies

Pastikan Python 3.8+ sudah terinstal, kemudian jalankan:

```bash
pip install -r requirements.txt
```

### 3. Download Model YOLOv8 (Opsional)

Model akan otomatis didownload saat pertama kali menjalankan program. Namun, Anda juga bisa download manual:

```python
from ultralytics import YOLO
model = YOLO('yolov8n.pt')  # nano (tercepat, teringan)
# atau
model = YOLO('yolov8s.pt')  # small
model = YOLO('yolov8m.pt')  # medium
model = YOLO('yolov8l.pt')  # large
model = YOLO('yolov8x.pt')  # xlarge (paling akurat, terberat)
```

## Cara Menggunakan

### Menjalankan Program

```bash
python deteksi_objek_orang.py
```

Program akan menampilkan menu:

```
Pilih mode deteksi:
1. Deteksi dari Kamera (Real-time)
2. Deteksi dari Video
3. Deteksi dari Gambar
```

### Mode 1: Deteksi dari Kamera

Pilih opsi `1` untuk deteksi real-time dari webcam.

**Kontrol:**
- Tekan `q` untuk keluar
- Tekan `s` untuk menyimpan screenshot

### Mode 2: Deteksi dari Video

Pilih opsi `2` dan masukkan path file video:

```
Masukkan path file video: video_ruangan.mp4
Simpan hasil video? (y/n): y
Masukkan path output video: output_deteksi.mp4
```

### Mode 3: Deteksi dari Gambar

Pilih opsi `3` dan masukkan path file gambar:

```
Masukkan path file gambar: foto_ruangan.jpg
Simpan hasil gambar? (y/n): y
Masukkan path output gambar: hasil_deteksi.jpg
```

## Contoh Penggunaan Programatik

Anda juga bisa menggunakan class `DetektorObjekOrang` dalam kode Python Anda:

```python
from deteksi_objek_orang import DetektorObjekOrang

# Inisialisasi detektor
detektor = DetektorObjekOrang(confidence_threshold=0.5)

# Deteksi dari kamera
detektor.deteksi_dari_kamera(camera_index=0)

# Deteksi dari video
detektor.deteksi_dari_video('input.mp4', 'output.mp4')

# Deteksi dari gambar
detektor.deteksi_dari_gambar('input.jpg', 'output.jpg')
```

## Konfigurasi

### Mengubah Model YOLO

Edit parameter `model_path` saat inisialisasi:

```python
# Gunakan model yang lebih besar untuk akurasi lebih tinggi
detektor = DetektorObjekOrang(model_path='yolov8m.pt')
```

### Mengubah Confidence Threshold

Threshold default adalah 0.5 (50%). Ubah untuk menyesuaikan sensitivitas:

```python
# Lebih ketat (kurangi false positive)
detektor = DetektorObjekOrang(confidence_threshold=0.7)

# Lebih longgar (deteksi lebih banyak objek)
detektor = DetektorObjekOrang(confidence_threshold=0.3)
```

## Objek yang Dapat Dideteksi

YOLOv8 dapat mendeteksi 80 kelas objek COCO dataset, termasuk:
- **Orang**: person
- **Kendaraan**: car, motorcycle, bicycle, bus, truck
- **Furniture**: chair, couch, bed, dining table
- **Elektronik**: tv, laptop, mouse, keyboard, cell phone
- **Alat Dapur**: bottle, cup, fork, knife, spoon, bowl
- Dan banyak lagi...

## Troubleshooting

### Error: Tidak dapat membuka kamera

**Solusi:**
- Pastikan webcam terhubung dan tidak digunakan aplikasi lain
- Coba ubah `camera_index` (0, 1, 2, dst)

### Error: Model tidak ditemukan

**Solusi:**
- Pastikan koneksi internet aktif (model akan didownload otomatis)
- Download manual model YOLOv8 dari [Ultralytics](https://github.com/ultralytics/ultralytics)

### Deteksi lambat / FPS rendah

**Solusi:**
- Gunakan model lebih kecil (yolov8n.pt)
- Kurangi resolusi video/kamera
- Gunakan GPU jika tersedia (install PyTorch dengan CUDA)

## Sistem Requirements

### Minimum:
- Python 3.8+
- 4GB RAM
- CPU: Intel Core i3 atau setara
- Webcam (untuk mode real-time)

### Recommended:
- Python 3.9+
- 8GB+ RAM
- GPU: NVIDIA dengan CUDA support
- Webcam HD (untuk hasil lebih baik)

## Lisensi

Program ini menggunakan:
- **YOLOv8** dari Ultralytics (AGPL-3.0 License)
- **OpenCV** (Apache 2.0 License)

## Kontributor

Developed for research at Universitas Brawijaya

## Referensi

- [YOLOv8 Documentation](https://docs.ultralytics.com/)
- [OpenCV Python Tutorials](https://docs.opencv.org/4.x/d6/d00/tutorial_py_root.html)
- [COCO Dataset](https://cocodataset.org/)
