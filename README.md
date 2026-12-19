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
| 품질 관리 | 좌표 오류 라벨 39건 수정·삭제, 클래스 표기 오류 150건 수정, 이미지 속 인물 비식별화 |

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

## 데이터셋 다운로드

[Releases → dataset-v1](https://github.com/hyunseoChoi2000/yolov8-recycling-detection/releases/tag/dataset-v1)에서 받을 수 있습니다.

| 파일 | 내용 |
|---|---|
| `datasets_obj.zip` (1.7GB) | 객체 탐지용 1,220장 + YOLO 라벨 |
| `datasets_seg.zip` (1.0GB) | 인스턴스 분할용 810장 + 폴리곤 라벨 |

공개 전에 다음과 같이 정리했습니다.
- **개인정보 보호**: Apple Vision 사람 분할·얼굴 인식으로 이미지 속 사람을 찾아 회색으로 가렸습니다 (라벨 박스 안 물체는 유지). 처리 후 전체 재검사에서 얼굴 0건.
- **파일명 정리**: `클래스_번호` 형식(예: `bottle_0001.jpg`)으로 통일하고, 이미지·라벨 짝을 유지했습니다.
- **라벨 오류 수정**: 분할 데이터 중 150개 라벨에 클래스가 숫자 대신 이름(`aluminium_can` 등)으로 적혀 학습에서 제외되던 문제를 발견해 번호(0/1/2)로 바로잡았고, Windows 줄바꿈(`\r\n`)도 정리했습니다.

## 실행 방법

```bash
pip install -r requirements.txt

# Release에서 받은 zip을 datasets/ 폴더에 풀어 둔 뒤
python train/train_detect.py   # 탐지 모델 학습
python train/detect.py         # 테스트 이미지 탐지 (weights/best.pt 사용)
```

## 기술 스택

Python · PyTorch · Ultralytics YOLOv8 · OpenCV · Pandas · Matplotlib

## 진행 방식 / 담당 역할

팀원 모두가 데이터 수집부터 학습까지 전 과정을 함께 진행했습니다.

- 팀원 각자 재활용품 이미지를 수집 → 하나의 데이터셋으로 통합
- 본인: 이미지 **약 300장 수집**, 통합 데이터셋으로 YOLOv8s **학습 직접 수행**
- 본인: 학습 로그 분석을 통한 **라벨 오류 검수 및 품질 개선 기록 작성** ([docs/](docs/))

## 배운 점

**1. 팀 데이터는 이름 규칙부터 맞춰야 한다**
팀원 각자 모은 이미지를 하나로 합치는 과정에서 파일 이름 형식이 제각각이라 이미지와 라벨을 관리하기 어려웠습니다. 파일 이름을 하나의 규칙으로 다시 정렬해 문제를 해결했고, 여러 사람이 함께 데이터를 모을 때는 수집 전에 형식부터 정해야 한다는 것을 배웠습니다.

**2. 모델 성능은 데이터 품질에서 시작된다**
배경이 복잡한 이미지에서는 인식하려는 물체가 배경과 잘 구분되지 않았습니다. 물체와 배경이 명확히 분리되도록 사진을 다시 찍어 데이터를 보완했고, 학습 로그에서 발견한 라벨 오류도 직접 검수해 수정했습니다. 이 과정을 통해 모델만큼이나 **데이터 품질**이 중요하다는 것을 알게 되었습니다.
