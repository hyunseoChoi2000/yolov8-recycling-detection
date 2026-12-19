# YOLOv8s-seg 인스턴스 분할 학습 (재활용품 3종: can, bottle, cup)
from ultralytics import YOLO


def main():
    model = YOLO("yolov8s-seg.pt")
    model.train(
        data="data/recycle_seg.yaml",
        epochs=300,
        patience=20,
    )


if __name__ == "__main__":
    main()
