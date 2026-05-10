# 🚁 Drone Görüntülerinde YOLOv8 ve SAHI ile Nesne Tespiti

## 📌 Proje Özeti

Yüksek irtifadan çekilen drone görüntülerinde nesnelerin mikro-piksel boyutlarında olması ve arka plan karmaşası, standart nesne tespiti algoritmaları için zorlu bir problemdir. Bu projede, hız ve isabet dengesi için **YOLOv8** mimarisi kullanılmış ve küçük nesnelerdeki detay kaybını (örneğin bisiklet, yaya) önlemek amacıyla **SAHI (Slicing Aided Hyper Inference)** algoritması sisteme entegre edilmiştir.

## 🛠 Kullanılan Teknolojiler

- **Model:** YOLOv8 Small (`yolov8s.pt`)
- **Veri Seti:** VisDrone (Roboflow API ile entegre edilmiştir)
- **Gelişmiş Çıkarım:** SAHI (Slicing Aided Hyper Inference)
- **Donanım:** NVIDIA A100-SXM4-80GB GPU (Eğitim ortamı)

## 📊 Veri Seti Optimizasyonu (Class Remapping)

Orijinal VisDrone veri setinde bulunan 10 sınıf, modelin kararsızlığını (loss) düşürmek ve doğruluğu artırmak amacıyla özel bir Python scripti ile optimize edilmiştir:

1. `pedestrian` ve `people` sınıfları tek bir **people** sınıfında birleştirildi.
2. Coğrafi gürültü yaratan üç tekerlekli bisiklet (`tricycle`) sınıfları veri setinden izole edildi.
3. Toplam sınıf sayısı **7'ye** (motor, car, bus, people, bicycle, van, truck) indirilerek **mAP50 skoru %52.9'dan %60.2'ye** yükseltildi.

## 🚀 Kurulum ve Kullanım

### Gereksinimler

Projenin çalışması için bilgisayarınızda Python yüklü olmalıdır. Gerekli kütüphaneleri kurmak için:

```bash
pip install ultralytics sahi opencv-python matplotlib
```
