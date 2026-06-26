import cv2
import streamlit as st
import numpy as np
from PIL import Image
from ultralytics import YOLO

# 1. Pengaturan Halaman
st.set_page_config(page_title="Klasifikasi Sampah", layout="wide")
st.title("Sistem Klasifikasi Sampah Organik & Anorganik")
st.markdown("Arahkan sampah ke kamera, lalu klik **'Take Photo'** untuk mendeteksi.")

# 2. Load Model (Dibuat cache agar tidak memberatkan laptop saat di-reset)
@st.cache_resource
def load_model():
    return YOLO("best.pt")

try:
    model = load_model()
except Exception as e:
    st.error(f"Gagal memuat model. Pastikan file 'best.pt' ada. Error: {e}")
    st.stop()

# 3. Logika Pemisahan Kelas & Nama Asli
# Daftar nama asli bawaan model (harus urut dari 0 sampai 7)
class_names = ['waste', 'battery', 'cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

# Kita ubah kelompoknya (Revisi Final)!
# Hanya 'waste' (sisa makanan/sayuran/daun organik murni) yang masuk organik
organik_classes = [0] 
# Sisanya (termasuk bungkus chiki/trash, botol, kertas, kardus) masuk anorganik daur ulang
anorganik_classes = [1, 2, 3, 4, 5, 6, 7] 

# 4. Kamera Input Bawaan Streamlit (Ini adalah "Tombol" barumu)
kamera = st.camera_input("Kamera")

# 5. Logika Deteksi: Hanya berjalan JIKA tombol foto ditekan
if kamera is not None:
    # Mengubah format gambar Streamlit agar bisa dibaca oleh YOLO dan OpenCV
    image = Image.open(kamera)
    frame = np.array(image)
    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    
    with st.spinner('Sedang mendeteksi sampah...'):
        # Proses Deteksi
        results = model(frame_bgr, verbose=False)
        
        # Gambar Kotak (Bounding Box)
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Koordinat
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                
                # Menampilkan nama asli tebakan AI agar ketahuan
                nama_asli = class_names[cls_id]
                
                # Tentukan warna dan teks
                if cls_id in organik_classes:
                    label = f"Organik | {nama_asli} ({conf:.2f})"
                    color = (0, 255, 0) # Hijau untuk Organik
                else:
                    label = f"Anorganik | {nama_asli} ({conf:.2f})"
                    color = (0, 0, 255) # Merah untuk Anorganik
                    
                # Menggambar kotak dan teks di atas foto
                cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 3)
                cv2.putText(frame_bgr, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 3)

    # 6. Tampilkan Hasil Akhirnya
    st.success("Deteksi Selesai!")
    st.subheader("Hasil Klasifikasi:")
    
    # Kembalikan warna ke RGB agar tidak biru/terbalik di Streamlit
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    st.image(frame_rgb, use_column_width=True)