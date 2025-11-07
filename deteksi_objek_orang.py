"""
Program Deteksi Objek dan Orang dalam Ruangan
Menggunakan YOLOv8 dari Ultralytics
"""

import cv2
import numpy as np
from ultralytics import YOLO
import time
from datetime import datetime

class DetektorObjekOrang:
    def __init__(self, model_path='yolov8n.pt', confidence_threshold=0.5, 
                 camera_width=1280, camera_height=720):
        """
        Inisialisasi detektor objek dan orang
        
        Args:
            model_path: Path ke model YOLO (default: yolov8n.pt)
            confidence_threshold: Threshold confidence untuk deteksi (default: 0.5)
            camera_width: Lebar resolusi kamera (default: 1280)
            camera_height: Tinggi resolusi kamera (default: 720)
        """
        print("Memuat model YOLO...")
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        self.camera_width = camera_width
        self.camera_height = camera_height
        
        # Warna untuk bounding box (BGR)
        self.colors = {
            'person': (0, 255, 0),      # Hijau untuk orang
            'default': (255, 0, 0)       # Biru untuk objek lainnya
        }
        
        # Statistik
        self.frame_count = 0
        self.start_time = time.time()
        
    def deteksi_dari_kamera(self, camera_index=0):
        """
        Deteksi objek dan orang dari kamera
        
        Args:
            camera_index: Index kamera (default: 0 untuk kamera default)
        """
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            print("Error: Tidak dapat membuka kamera")
            return
        
        # Set resolusi kamera
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.camera_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.camera_height)
        
        # Dapatkan resolusi aktual (mungkin berbeda jika kamera tidak support)
        actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"Kamera berhasil dibuka dengan resolusi: {actual_width}x{actual_height}")
        print("Tekan 'q' untuk keluar, 's' untuk screenshot")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Tidak dapat membaca frame dari kamera")
                break
            
            # Deteksi objek
            hasil_frame, jumlah_orang, jumlah_objek = self.proses_frame(frame)
            
            # Tampilkan hasil
            cv2.imshow('Deteksi Objek dan Orang', hasil_frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Simpan screenshot
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"screenshot_{timestamp}.jpg"
                cv2.imwrite(filename, hasil_frame)
                print(f"Screenshot disimpan: {filename}")
        
        cap.release()
        cv2.destroyAllWindows()
        
    def deteksi_dari_video(self, video_path, output_path=None):
        """
        Deteksi objek dan orang dari file video
        
        Args:
            video_path: Path ke file video
            output_path: Path output video (optional)
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"Error: Tidak dapat membuka video {video_path}")
            return
        
        # Properti video
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"Memproses video: {video_path}")
        print(f"FPS: {fps}, Resolusi: {width}x{height}, Total Frame: {total_frames}")
        
        # Setup video writer jika output_path diberikan
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_num = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_num += 1
            
            # Deteksi objek
            hasil_frame, jumlah_orang, jumlah_objek = self.proses_frame(frame)
            
            # Simpan ke output video
            if writer:
                writer.write(hasil_frame)
            
            # Tampilkan progress
            if frame_num % 30 == 0:
                progress = (frame_num / total_frames) * 100
                print(f"Progress: {progress:.1f}% ({frame_num}/{total_frames})")
            
            # Tampilkan hasil (optional)
            cv2.imshow('Deteksi Objek dan Orang', hasil_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        
        print(f"Selesai memproses video. Total frame: {frame_num}")
        if output_path:
            print(f"Output disimpan di: {output_path}")
    
    def deteksi_dari_gambar(self, image_path, output_path=None):
        """
        Deteksi objek dan orang dari file gambar
        
        Args:
            image_path: Path ke file gambar
            output_path: Path output gambar (optional)
        """
        frame = cv2.imread(image_path)
        
        if frame is None:
            print(f"Error: Tidak dapat membaca gambar {image_path}")
            return
        
        print(f"Memproses gambar: {image_path}")
        
        # Deteksi objek
        hasil_frame, jumlah_orang, jumlah_objek = self.proses_frame(frame)
        
        # Simpan hasil jika output_path diberikan
        if output_path:
            cv2.imwrite(output_path, hasil_frame)
            print(f"Hasil disimpan di: {output_path}")
        
        # Tampilkan hasil
        cv2.imshow('Deteksi Objek dan Orang', hasil_frame)
        print("Tekan tombol apapun untuk menutup...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    def proses_frame(self, frame):
        """
        Proses satu frame untuk deteksi objek
        
        Args:
            frame: Frame gambar (numpy array)
            
        Returns:
            tuple: (frame hasil, jumlah orang, jumlah objek lain)
        """
        self.frame_count += 1
        
        # Jalankan deteksi
        results = self.model(frame, conf=self.confidence_threshold, verbose=False)
        
        # Counter
        jumlah_orang = 0
        jumlah_objek_lain = 0
        objek_terdeteksi = {}
        
        # Proses hasil deteksi
        for result in results:
            boxes = result.boxes
            
            for box in boxes:
                # Ambil koordinat bounding box
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
                # Ambil confidence dan class
                confidence = float(box.conf[0].cpu().numpy())
                class_id = int(box.cls[0].cpu().numpy())
                class_name = self.model.names[class_id]
                
                # Hitung jumlah orang dan objek
                if class_name == 'person':
                    jumlah_orang += 1
                    color = self.colors['person']
                else:
                    jumlah_objek_lain += 1
                    color = self.colors['default']
                    
                # Hitung statistik per objek
                if class_name in objek_terdeteksi:
                    objek_terdeteksi[class_name] += 1
                else:
                    objek_terdeteksi[class_name] = 1
                
                # Gambar bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                # Tulis label
                label = f"{class_name}: {confidence:.2f}"
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                
                # Background untuk label
                cv2.rectangle(frame, 
                            (x1, y1 - label_size[1] - 10), 
                            (x1 + label_size[0], y1), 
                            color, -1)
                
                # Tulis teks label
                cv2.putText(frame, label, (x1, y1 - 5), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Tambahkan informasi di frame
        self.tambah_info_frame(frame, jumlah_orang, jumlah_objek_lain, objek_terdeteksi)
        
        return frame, jumlah_orang, jumlah_objek_lain
    
    def tambah_info_frame(self, frame, jumlah_orang, jumlah_objek_lain, objek_terdeteksi):
        """
        Tambahkan informasi statistik ke frame
        """
        # Hitung FPS
        elapsed_time = time.time() - self.start_time
        fps = self.frame_count / elapsed_time if elapsed_time > 0 else 0
        
        # Background untuk info
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (400, 150), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Tulis informasi
        y_offset = 35
        cv2.putText(frame, f"Jumlah Orang: {jumlah_orang}", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        y_offset += 30
        cv2.putText(frame, f"Jumlah Objek Lain: {jumlah_objek_lain}", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        y_offset += 30
        cv2.putText(frame, f"FPS: {fps:.1f}", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        y_offset += 30
        # Tampilkan detail objek (maksimal 5 jenis)
        objek_list = list(objek_terdeteksi.items())[:5]
        objek_text = ", ".join([f"{obj}: {count}" for obj, count in objek_list])
        if objek_text:
            cv2.putText(frame, f"Detail: {objek_text}", 
                       (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


def main():
    """
    Fungsi utama untuk menjalankan program
    """
    print("=" * 60)
    print("Program Deteksi Objek dan Orang dalam Ruangan")
    print("Menggunakan YOLOv8")
    print("=" * 60)
    print()
    
    # Pilihan menu
    print("Pilih mode deteksi:")
    print("1. Deteksi dari Kamera (Real-time)")
    print("2. Deteksi dari Video")
    print("3. Deteksi dari Gambar")
    print()
    
    pilihan = input("Masukkan pilihan (1/2/3): ").strip()
    
    # Inisialisasi detektor
    print()
    print("Mempersiapkan model...")
    
    # Tanya resolusi kamera jika menggunakan mode kamera
    camera_width = 1280
    camera_height = 720
    
    if pilihan == '1':
        print("\nPilih resolusi kamera:")
        print("1. 640x480 (VGA - Standar)")
        print("2. 1280x720 (HD - Recommended)")
        print("3. 1920x1080 (Full HD)")
        print("4. Custom")
        
        res_choice = input("Pilih resolusi (1/2/3/4, default: 2): ").strip()
        
        if res_choice == '1':
            camera_width, camera_height = 640, 480
        elif res_choice == '3':
            camera_width, camera_height = 1920, 1080
        elif res_choice == '4':
            try:
                camera_width = int(input("Masukkan lebar (width): ").strip())
                camera_height = int(input("Masukkan tinggi (height): ").strip())
            except ValueError:
                print("Input tidak valid, menggunakan default 1280x720")
                camera_width, camera_height = 1280, 720
        else:  # default atau '2'
            camera_width, camera_height = 1280, 720
    
    detektor = DetektorObjekOrang(
        confidence_threshold=0.5,
        camera_width=camera_width,
        camera_height=camera_height
    )
    print("Model siap!")
    print()
    
    if pilihan == '1':
        # Deteksi dari kamera
        print("Memulai deteksi dari kamera...")
        detektor.deteksi_dari_kamera(camera_index=0)
        
    elif pilihan == '2':
        # Deteksi dari video
        video_path = input("Masukkan path file video: ").strip()
        simpan = input("Simpan hasil video? (y/n): ").strip().lower()
        
        output_path = None
        if simpan == 'y':
            output_path = input("Masukkan path output video (default: output.mp4): ").strip()
            if not output_path:
                output_path = "output.mp4"
        
        detektor.deteksi_dari_video(video_path, output_path)
        
    elif pilihan == '3':
        # Deteksi dari gambar
        image_path = input("Masukkan path file gambar: ").strip()
        simpan = input("Simpan hasil gambar? (y/n): ").strip().lower()
        
        output_path = None
        if simpan == 'y':
            output_path = input("Masukkan path output gambar (default: output.jpg): ").strip()
            if not output_path:
                output_path = "output.jpg"
        
        detektor.deteksi_dari_gambar(image_path, output_path)
        
    else:
        print("Pilihan tidak valid!")
    
    print()
    print("Program selesai. Terima kasih!")


if __name__ == "__main__":
    main()
