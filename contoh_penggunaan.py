"""
Contoh Penggunaan Program Deteksi Objek dan Orang
Berbagai cara untuk menggunakan DetektorObjekOrang
"""

from deteksi_objek_orang import DetektorObjekOrang
import cv2

def contoh_1_deteksi_kamera():
    """
    Contoh 1: Deteksi real-time dari kamera
    """
    print("Contoh 1: Deteksi dari Kamera")
    print("-" * 40)
    
    # Inisialisasi detektor dengan confidence threshold 50%
    detektor = DetektorObjekOrang(confidence_threshold=0.5)
    
    # Mulai deteksi dari kamera default (index 0)
    detektor.deteksi_dari_kamera(camera_index=0)


def contoh_2_deteksi_video():
    """
    Contoh 2: Deteksi dari file video
    """
    print("Contoh 2: Deteksi dari Video")
    print("-" * 40)
    
    # Inisialisasi detektor
    detektor = DetektorObjekOrang(confidence_threshold=0.5)
    
    # Path ke video input dan output
    video_input = "video_ruangan.mp4"
    video_output = "hasil_deteksi.mp4"
    
    # Proses video
    detektor.deteksi_dari_video(video_input, video_output)


def contoh_3_deteksi_gambar():
    """
    Contoh 3: Deteksi dari file gambar
    """
    print("Contoh 3: Deteksi dari Gambar")
    print("-" * 40)
    
    # Inisialisasi detektor
    detektor = DetektorObjekOrang(confidence_threshold=0.5)
    
    # Path ke gambar input dan output
    gambar_input = "foto_ruangan.jpg"
    gambar_output = "hasil_deteksi.jpg"
    
    # Proses gambar
    detektor.deteksi_dari_gambar(gambar_input, gambar_output)


def contoh_4_batch_processing():
    """
    Contoh 4: Batch processing untuk multiple gambar
    """
    print("Contoh 4: Batch Processing Gambar")
    print("-" * 40)
    
    # Inisialisasi detektor
    detektor = DetektorObjekOrang(confidence_threshold=0.5)
    
    # List gambar yang akan diproses
    daftar_gambar = [
        "gambar1.jpg",
        "gambar2.jpg",
        "gambar3.jpg",
        "gambar4.jpg"
    ]
    
    # Proses setiap gambar
    for idx, gambar in enumerate(daftar_gambar, 1):
        print(f"\nMemproses gambar {idx}/{len(daftar_gambar)}: {gambar}")
        output = f"hasil_{idx}.jpg"
        
        try:
            detektor.deteksi_dari_gambar(gambar, output)
            print(f"Berhasil! Hasil disimpan di: {output}")
        except Exception as e:
            print(f"Error memproses {gambar}: {e}")


def contoh_5_custom_threshold():
    """
    Contoh 5: Menggunakan confidence threshold berbeda
    """
    print("Contoh 5: Custom Confidence Threshold")
    print("-" * 40)
    
    # Threshold rendah (deteksi lebih banyak, tapi mungkin ada false positive)
    print("\n1. Threshold rendah (0.3):")
    detektor_longgar = DetektorObjekOrang(confidence_threshold=0.3)
    
    # Threshold tinggi (deteksi lebih ketat, hanya objek dengan confidence tinggi)
    print("\n2. Threshold tinggi (0.7):")
    detektor_ketat = DetektorObjekOrang(confidence_threshold=0.7)
    
    # Anda bisa memilih salah satu untuk digunakan
    # detektor_longgar.deteksi_dari_kamera()
    # detektor_ketat.deteksi_dari_kamera()


def contoh_6_proses_frame_manual():
    """
    Contoh 6: Memproses frame secara manual
    Berguna jika Anda ingin mengintegrasikan dengan sistem lain
    """
    print("Contoh 6: Proses Frame Manual")
    print("-" * 40)
    
    # Inisialisasi detektor
    detektor = DetektorObjekOrang(confidence_threshold=0.5)
    
    # Baca gambar menggunakan OpenCV
    frame = cv2.imread("foto_ruangan.jpg")
    
    if frame is not None:
        # Proses frame
        hasil_frame, jumlah_orang, jumlah_objek = detektor.proses_frame(frame)
        
        # Tampilkan hasil
        print(f"Jumlah orang terdeteksi: {jumlah_orang}")
        print(f"Jumlah objek lain: {jumlah_objek}")
        
        # Simpan hasil
        cv2.imwrite("hasil_manual.jpg", hasil_frame)
        print("Hasil disimpan di: hasil_manual.jpg")
    else:
        print("Error: Tidak dapat membaca gambar")


def contoh_7_model_berbeda():
    """
    Contoh 7: Menggunakan model YOLO berbeda
    """
    print("Contoh 7: Menggunakan Model YOLO Berbeda")
    print("-" * 40)
    
    print("\nModel yang tersedia:")
    print("- yolov8n.pt : Nano (tercepat, paling ringan)")
    print("- yolov8s.pt : Small")
    print("- yolov8m.pt : Medium")
    print("- yolov8l.pt : Large")
    print("- yolov8x.pt : XLarge (paling akurat, paling berat)")
    
    # Contoh menggunakan model medium (lebih akurat dari nano)
    print("\nMenggunakan model Medium (yolov8m.pt)...")
    detektor_medium = DetektorObjekOrang(
        model_path='yolov8m.pt',
        confidence_threshold=0.5
    )
    
    # detektor_medium.deteksi_dari_kamera()


def contoh_8_statistik_deteksi():
    """
    Contoh 8: Mengambil statistik dari deteksi
    """
    print("Contoh 8: Mengambil Statistik Deteksi")
    print("-" * 40)
    
    # Inisialisasi detektor
    detektor = DetektorObjekOrang(confidence_threshold=0.5)
    
    # Buka video atau kamera
    cap = cv2.VideoCapture(0)  # 0 untuk kamera, atau ganti dengan path video
    
    total_orang_list = []
    total_objek_list = []
    frame_count = 0
    max_frames = 100  # Ambil statistik untuk 100 frame pertama
    
    print("Mengambil statistik dari 100 frame pertama...")
    
    while frame_count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Proses frame
        hasil_frame, jumlah_orang, jumlah_objek = detektor.proses_frame(frame)
        
        # Simpan statistik
        total_orang_list.append(jumlah_orang)
        total_objek_list.append(jumlah_objek)
        frame_count += 1
        
        # Tampilkan progress
        if frame_count % 10 == 0:
            print(f"Progress: {frame_count}/{max_frames} frame")
    
    cap.release()
    
    # Hitung statistik
    if total_orang_list:
        rata_orang = sum(total_orang_list) / len(total_orang_list)
        max_orang = max(total_orang_list)
        min_orang = min(total_orang_list)
        
        print("\n" + "=" * 40)
        print("STATISTIK DETEKSI ORANG:")
        print(f"Rata-rata orang per frame: {rata_orang:.2f}")
        print(f"Maksimum orang terdeteksi: {max_orang}")
        print(f"Minimum orang terdeteksi: {min_orang}")
        print("=" * 40)


def menu_utama():
    """
    Menu untuk memilih contoh yang akan dijalankan
    """
    print("=" * 50)
    print("CONTOH PENGGUNAAN DETEKSI OBJEK DAN ORANG")
    print("=" * 50)
    print()
    print("Pilih contoh yang ingin dijalankan:")
    print("1. Deteksi dari Kamera (Real-time)")
    print("2. Deteksi dari Video")
    print("3. Deteksi dari Gambar")
    print("4. Batch Processing Multiple Gambar")
    print("5. Custom Confidence Threshold")
    print("6. Proses Frame Manual")
    print("7. Menggunakan Model Berbeda")
    print("8. Statistik Deteksi")
    print("0. Keluar")
    print()
    
    pilihan = input("Masukkan pilihan (0-8): ").strip()
    
    if pilihan == '1':
        contoh_1_deteksi_kamera()
    elif pilihan == '2':
        contoh_2_deteksi_video()
    elif pilihan == '3':
        contoh_3_deteksi_gambar()
    elif pilihan == '4':
        contoh_4_batch_processing()
    elif pilihan == '5':
        contoh_5_custom_threshold()
    elif pilihan == '6':
        contoh_6_proses_frame_manual()
    elif pilihan == '7':
        contoh_7_model_berbeda()
    elif pilihan == '8':
        contoh_8_statistik_deteksi()
    elif pilihan == '0':
        print("Terima kasih!")
    else:
        print("Pilihan tidak valid!")


if __name__ == "__main__":
    menu_utama()
