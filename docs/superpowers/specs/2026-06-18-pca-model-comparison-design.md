# PCA & 모델 비교 학습 노트북 설계

작성일: 2026-06-18

## 목적

`docs/ppt/데이터분석_상관관계_PCA_이해.pptx`의 AI 개발 파이프라인(데이터 수집 → EDA → 피처 선택·전처리 → 모델 학습 → 평가)을 Jupyter 노트북에서 직접 따라가는 **개인 학습용** 연습이다. 결과물의 성능보다 각 단계의 의미를 이해하는 것이 목표다.

핵심으로 (1) PCA를 PPT 흐름대로 수행하고, (2) 여러 모델을 학습·비교해 어떤 모델이 적합한지 찾는 과정을 손으로 익힌다.

## 데이터

- **AI4I 2020 Predictive Maintenance Dataset** (UCI / Kaggle 동일 파일)
- 다운로드: UCI 직접 링크 `https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv` (Kaggle 인증 불필요) → `data/ai4i2020.csv`
- 규모: 10,000행
- 주요 수치 변수: 공기온도(Air temperature), 공정온도(Process temperature), 회전속도(Rotational speed, RPM), 토크(Torque), 공구마모(Tool wear)
- 타깃: `Machine failure` (이진, 고장 비율 약 3.4% — **불균형**)
- PPT 예시와의 대응: 공기온도↔공정온도 강한 상관 = PPT의 전류↔전력 0.99(다중공선성), RPM·토크 = PPT의 RPM·진동, 고장 여부 = 불량 여부

## 환경

- 가상환경: `D:\project\personal\machine_learning\.venv` (상위 공용 디렉터리, 사용자 지정)
- 라이브러리: `pandas, numpy, scikit-learn, matplotlib, seaborn, xgboost, jupyter`
- `requirements.txt`로 버전 관리
- 한글 폰트 설정(Windows: Malgun Gothic) 포함 — 그래프 한글 깨짐 방지

## 노트북 구성

단일 노트북 `pca_model_comparison.ipynb`. 섹션이 PPT 슬라이드 흐름과 1:1 대응하며, 각 섹션 앞에 "무엇을·왜 보는가"를 설명하는 한글 마크다운 셀을 둔다.

| 섹션 | 내용 | PPT 단계 |
|---|---|---|
| ① 데이터 로드 & 살펴보기 | shape, dtypes, 결측, 타깃 불균형 확인 | 데이터 수집 |
| ② 산점도 | 변수쌍 산점도, 색=고장 여부, 이상치·관계 방향 관찰 | 도구① 산점도 |
| ③ 상관계수 | 타깃과의 상관 막대그래프, 강/중/약 해석 | 도구② 상관계수 |
| ④ 상관 히트맵 | 전체 변수쌍 상관 격자, 다중공선성(공기온도↔공정온도) 발견 | 도구③ 히트맵 |
| ⑤ 산점도 행렬 | pairplot으로 분포+관계 동시 관찰 | 도구③+ Pair Plot |
| ⑥ PCA | 표준화 → 주성분 분해 → 스크리 플롯(설명력/누적 80~90%) | 도구④ PCA |
| ⑦ PCA 2D 바이플롯 | PC1·PC2 평면에 샘플(색=고장)+변수 화살표, 군집·이상치 관찰 | PCA 2D 투영 |
| ⑧ 피처 선택·전처리 정리 | 상관·히트맵·PCA 결과로 피처 결정 근거 정리 | 실전순서 ②③ |
| ⑨ 모델 비교 | 5종 모델 교차검증 학습·평가 표 | 모델 학습 |
| ⑩ 원본 vs PCA 피처 | 같은 모델을 원본/PCA 입력으로 학습해 성능·차원 비교 | 평가 |

## 모델 비교 방법

- **모델 5종**: 로지스틱 회귀(베이스라인) · 결정트리 · 랜덤포레스트 · XGBoost · SVM
- **공통 파이프라인**: train/test 층화 분할(stratify) → StandardScaler → 모델. 5-fold 교차검증.
- **불균형 대응**: `class_weight='balanced'`(또는 XGBoost `scale_pos_weight`). 평가는 accuracy가 아니라 **F1 / ROC-AUC / PR-AUC** 중심. accuracy가 왜 함정인지(전부 정상 예측 시 ~96%) 노트북에서 직접 보여준다.
- **결과 표**: 모델 × 지표 비교 표 + 막대그래프 → "어떤 모델이 적합한가" 결론 도출.
- **원본 vs PCA**: 동일 모델들을 (a) 원본 스케일 피처, (b) PCA 주성분(누적 설명력 ~85% 지점까지) 입력으로 각각 학습해 성능과 입력 차원 수를 비교. PCA의 효용(차원축소 대비 성능 손실)을 직접 확인한다.

## 산출물

- `pca_model_comparison.ipynb` — 한글 설명 마크다운 셀 포함
- `requirements.txt`
- `data/ai4i2020.csv`
- `checklist.md`, `context-notes.md` (CLAUDE.md 지침)

## 범위에서 제외 (YAGNI)

- 하이퍼파라미터 튜닝(GridSearch 등) — 학습 흐름 단순화를 위해 기본 파라미터로 비교
- 다중 고장 유형(TWF/HDF/...) 다중분류 — 이진(`Machine failure`)만 다룸
- 모델 배포·저장·서빙
