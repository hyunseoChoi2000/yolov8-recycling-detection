# YOLOv8s 객체 탐지 학습 (재활용품 3종: can, bottle, cup)
from ultralytics import YOLO


def main():
    model = YOLO("yolov8s.pt")  # COCO 사전학습 가중치 (자동 다운로드)
    model.train(
        data="data/recycle_obj.yaml",
        epochs=300,
        patience=20,  # 20 epoch 동안 개선 없으면 조기 종료
    )


if __name__ == "__main__":
    main()
