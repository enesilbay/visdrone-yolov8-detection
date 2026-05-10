from ultralytics import YOLO
import os


def standart_yolo_testi(model_yolu, goruntu_yolu, cozunurluk=1024, guven_siniri=0.25):

    print(f"🚀 Model ({model_yolu}) yükleniyor...")
    model = YOLO(model_yolu)

    print(f"📸 '{goruntu_yolu}' dosyası standart yöntemle analiz ediliyor...")
    model.predict(
        source=goruntu_yolu,
        save=True,
        imgsz=cozunurluk,
        conf=guven_siniri
    )
    print("✅ İşlem tamam! Çıktılar 'runs/detect/predict' klasörüne kaydedildi.\n")



if __name__ == '__main__':
    MODEL_DOSYASI = "best.pt"
    TEST_FOTOGRAFI = "test/test.jpg"

    if os.path.exists(TEST_FOTOGRAFI):
        standart_yolo_testi(MODEL_DOSYASI, TEST_FOTOGRAFI)
    else:
        print(f"❌ Hata: {TEST_FOTOGRAFI} adlı fotoğraf klasörde bulunamadı!")