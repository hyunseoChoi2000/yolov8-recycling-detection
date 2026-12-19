# 학습된 모델로 이미지 폴더 탐지 실행 (결과는 runs/detect/predict 에 저장)
from ultralytics import YOLO

model = YOLO("weights/best.pt")
model.predict(source="datasets/datasets_obj/test/images", save=True)
