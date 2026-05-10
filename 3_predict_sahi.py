from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
import os


def sahi_testi(model_yolu, goruntu_yolu, dilim_boyutu=640, guven_siniri=0.3, cihaz="cuda:0"):
    """SAHI algoritması kullanarak yüksek çözünürlüklü nesne tespiti yapar."""
    print(f"🔍 SAHI Büyüteci ({model_yolu}) başlatılıyor...")

    detection_model = AutoDetectionModel.from_pretrained(
        model_type='yolov8',
        model_path=model_yolu,
        confidence_threshold=guven_siniri,
        device=cihaz
    )

    print(f"📸 '{goruntu_yolu}' dosyası {dilim_boyutu}x{dilim_boyutu} pencerelerle dilimleniyor...")
    result = get_sliced_prediction(
        goruntu_yolu,
        detection_model,
        slice_height=dilim_boyutu,
        slice_width=dilim_boyutu,
        overlap_height_ratio=0.2,
        overlap_width_ratio=0.2
    )

    kayit_klasoru = "runs/sahi_predictions"
    result.export_visuals(export_dir=kayit_klasoru)
    print(f"✅ SAHI analiz işlemi tamamlandı! Sonuçlar '{kayit_klasoru}' klasörüne kaydedildi.\n")


if __name__ == '__main__':
    MODEL_DOSYASI = "best.pt"
    TEST_FOTOGRAFI = "test/test.jpg"


    KULLANILACAK_DONANIM = "cuda:0"

    if os.path.exists(TEST_FOTOGRAFI):
        sahi_testi(MODEL_DOSYASI, TEST_FOTOGRAFI, cihaz=KULLANILACAK_DONANIM)
    else:
        print(f"❌ Hata: {TEST_FOTOGRAFI} adlı fotoğraf klasörde bulunamadı!")