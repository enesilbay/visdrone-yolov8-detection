import glob
import os
from roboflow import Roboflow
from ultralytics import YOLO

rf = Roboflow(api_key="IrmIaieyRQA4Imug3UKJ")
project = rf.workspace("datasets-7vdpa").project("visdrone-zzrsu")
version = project.version(5)
dataset = version.download("yolov8")


dataset_yolu = os.path.join(os.getcwd(), "visdrone-5")

mapping = {
    '4': '0', '3': '1', '2': '2', '5': '3',
    '6': '3', '1': '4', '9': '5', '8': '6'
}

label_dosyalari = glob.glob(f"{dataset_yolu}/**/labels/*.txt", recursive=True)

for txt_yolu in label_dosyalari:
    try:
        with open(txt_yolu, 'r') as f:
            satirlar = f.readlines()
        yeni_satirlar = []
        for satir in satirlar:
            parcalar = satir.strip().split()
            if not parcalar: continue
            if parcalar[0] in mapping:
                parcalar[0] = mapping[parcalar[0]]
                yeni_satirlar.append(" ".join(parcalar) + "\n")
        with open(txt_yolu, 'w') as f:
            f.writelines(yeni_satirlar)
    except Exception as e:
        print(f"Hata: {txt_yolu} - {e}")


yaml_yolu = os.path.join(dataset_yolu, "data.yaml")
yeni_yaml = f"""
train: {os.path.join(dataset_yolu, 'train', 'images')}
val: {os.path.join(dataset_yolu, 'valid', 'images')}
test: {os.path.join(dataset_yolu, 'test', 'images')}

nc: 7
names: ['motor', 'car', 'bus', 'people', 'bicycle', 'van', 'truck']
"""
with open(yaml_yolu, 'w') as f:
    f.write(yeni_yaml)


model = YOLO('yolov8s.pt')
results = model.train(
    data=yaml_yolu,
    project="Roboflow_Egitimleri",
    name="A100_Yolov8s_Model_v5_Remapped",
    epochs=100,
    imgsz=1024,
    batch=16,
    device=0
)