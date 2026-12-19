# YOLOv8 재활용품 객체 탐지

직접 촬영하고 라벨링한 이미지로 **캔(can)·병(bottle)·컵(cup)** 3종의 재활용품을 찾아내는 YOLOv8s 객체 탐지 모델을 학습한 프로젝트입니다.
학습 중 발생한 라벨 오류를 추적해 **데이터셋 품질을 검수하고 개선**한 과정까지 함께 정리했습니다.

## 프로젝트 요약

| 항목 | 내용 |
|---|---|
| 목표 | 재활용품 3종(can, bottle, cup) 자동 탐지 |
| 모델 | YOLOv8s (COCO 사전학습 → 3개 클래스로 전이학습), YOLOv8s-seg (분할) |
| 데이터 | 직접 수집·라벨링한 이미지 — 탐지용 1,220장 / 분할용 810장 |
| 환경 | Python 3.10, PyTorch, Ultralytics, Apple M1 (CPU) |
| 품질 관리 | 좌표 오류 라벨 39건 발견 → 수정·삭제 |

### 데이터셋 분할

| | train | val | test |
|---|---|---|---|
| 탐지 (obj) | 981 | 125 | 114 |
| 분할 (seg) | 633 | 75 | 102 |

## 데이터셋 품질 개선 (핵심 작업)

학습 로그에 `corrupt image/label`, `non-normalized or out of bounds coordinates` 경고가 발생해 일부 데이터가 학습에서 **조용히 제외**되고 있었습니다.

1. 학습 로그에서 오류 파일 목록 추출
2. YOLO 라벨 규칙(클래스 번호 + 0~1로 정규화된 중심좌표·너비·높이) 기준으로 원인 분석
   → 픽셀 단위 좌표(예: `851`, `1637`)가 그대로 저장된 라벨 발견
3. 잘못된 라벨 줄 삭제 또는 재라벨링 (총 39건)
4. 라벨 캐시(`labels.cache`) 삭제 후 재학습 가능 상태로 정리

자세한 기록: [`docs/dataset_quality_review.md`](docs/dataset_quality_review.md), [`docs/dataset_quality_review_table.md`](docs/dataset_quality_review_table.md)

## 학습 결과

![라벨 분포](results/labels.jpg)

| epoch | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| 1 | 0.571 | 0.681 | **0.733** | **0.543** |
| 2 | 0.486 | 0.635 | 0.632 | 0.439 |
| 3 | 0.559 | 0.553 | 0.605 | 0.416 |

- 300 epoch(조기 종료 patience 20)로 설정했으나, CPU 환경에서 epoch당 약 16분이 걸려 **3 epoch에서 학습을 중단**했습니다.
- 가장 좋은 가중치(epoch 1)는 [`weights/best.pt`](weights/best.pt)에 있습니다.
- 다음 단계: GPU 환경(Colab 등)에서 전체 epoch 학습, 클래스별 성능 분석

학습 배치 예시:

![train batch](results/train_batch0.jpg)

## 폴더 구조

```
data/        # 데이터셋 설정 (클래스, 경로)
train/       # 학습(train_detect.py, train_seg.py) · 추론(detect.py) 코드
weights/     # 학습된 모델 best.pt
results/     # 학습 지표, 라벨 분포, 학습 배치 이미지
docs/        # 데이터셋 검수 및 라벨 품질 개선 기록
```

## 실행 방법

```bash
pip install -r requirements.txt

# 데이터셋을 datasets/ 폴더에 둔 뒤
python train/train_detect.py   # 탐지 모델 학습
python train/detect.py         # 테스트 이미지 탐지 (weights/best.pt 사용)
```

## 기술 스택

Python · PyTorch · Ultralytics YOLOv8 · OpenCV · Pandas · Matplotlib

## 담당 역할 / 배운 점

<!-- 직접 채워 주세요: 팀 프로젝트라면 본인이 맡은 부분 (데이터 수집, 라벨링, 품질 검수, 학습 등) -->
