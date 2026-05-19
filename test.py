import cv2
from ultralytics import YOLO
import os
import sys

# --- KONFIGURASI ---
nama_file_gambar = r'foto\cocacola.jpg' 
# Pastikan path ini benar mengarah ke model hasil training Anda
model_path = r'hasil_training\model_soda\weights\best.pt' 

# SETTINGAN SUPER SENSITIF
# conf=0.10 artinya: "Jika kamu yakin cuma 10% itu botol, tolong tetap tandai!"
CONFIDENCE_THRESHOLD = 0.10 
# -------------------

def main():
    # 1. Cek File
    if not os.path.exists(nama_file_gambar):
        print("❌ ERROR: File gambar tidak ditemukan!")
        return
    if not os.path.exists(model_path):
        print("❌ ERROR: File model tidak ditemukan!")
        return

    # 2. Load Model
    print("Memuat model...")
    try:
        model = YOLO(model_path)
    except Exception as e:
        print(f"Error load model: {e}")
        return

    # 3. Baca Gambar
    frame = cv2.imread(nama_file_gambar)

    # 4. PREDIKSI (Kunci Perbaikan Disini)
    print("Menganalisis gambar...")
    # Kita paksa imgsz=640 (standar training) untuk akurasi maksimal
    results = model.predict(source=frame, conf=CONFIDENCE_THRESHOLD, imgsz=640)

    # 5. Cek Hasilnya
    jumlah_objek = len(results[0].boxes)
    print(f"🔍 Ditemukan: {jumlah_objek} objek")

    if jumlah_objek > 0:
        print("✅ SUKSES! Objek terdeteksi.")
        for box in results[0].boxes:
            # Tampilkan info detail di terminal
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            nama = model.names[cls_id]
            print(f"   -> {nama} (Keyakinan: {conf:.2f})")
    else:
        print("⚠️ GAGAL: Tidak ada objek yang terdeteksi.")
        print("   Kemungkinan penyebab:")
        print("   1. Training kurang lama (epochs terlalu sedikit).")
        print("   2. Dataset kurang variatif.")
        print("   3. Objek di foto terlalu kecil atau buram.")

    # 6. Gambar Kotak & Tampilkan
    annotated_frame = results[0].plot()

    # Resize agar muat di layar
    scale_percent = 50 
    width = int(annotated_frame.shape[1] * scale_percent / 100)
    height = int(annotated_frame.shape[0] * scale_percent / 100)
    resized_show = cv2.resize(annotated_frame, (width, height))

    cv2.imshow(f"Hasil Deteksi (Ketemu: {jumlah_objek})", resized_show)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()