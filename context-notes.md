# Context Notes — PCA & 모델 비교 학습 노트북

## 데이터

- **출처:** UCI ML Repository — AI4I 2020 Predictive Maintenance Dataset
  - URL: https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv
- **저장 위치:** `data/ai4i2020.csv`
- **shape:** (10000, 14)
- **타깃:** `Machine failure` (이진 분류)
- **타깃 불균형:** 고장 비율 3.39% → accuracy는 무의미, F1/ROC-AUC/PR-AUC 중심으로 평가

## 환경

- **venv:** `D:\project\personal\machine_learning\.venv` (상위 공용 디렉터리)
- **주요 버전:** scikit-learn 1.9.0, xgboost 3.3.0

## 컬럼명 (실제 데이터 기준)

수치 피처 5종 (대괄호 포함 정확한 컬럼명):
- `Air temperature [K]`
- `Process temperature [K]`
- `Rotational speed [rpm]`
- `Torque [Nm]`
- `Tool wear [min]`

→ 계획의 `num_cols` 정의와 완전히 일치. 변경 없이 그대로 사용.

## PCA 결과

- 주성분별 개별 설명력: PC1=38%, PC2=37%, PC3=20%, PC4=3%, PC5=2%
- 누적 85% 기준 필요 주성분 수: **n_keep = 3**

## 모델 비교 결과 (5-fold Stratified CV, 원본 5개 피처)

| 모델 | F1 | ROC-AUC | PR-AUC |
|------|----|---------|--------|
| XGBoost | **0.710** | 0.975 | 0.771 |
| RandomForest | 0.699 | 0.964 | 0.753 |
| DecisionTree | 0.626 | 0.797 | 0.412 |
| SVM | 0.428 | 0.963 | 0.668 |
| LogReg | 0.237 | 0.900 | 0.429 |

## 원본 vs PCA 비교 결론

- PCA 3차원에서 XGBoost F1이 0.710 → 0.395로 크게 하락.
- 이유: PCA는 분산 기준으로 압축하므로 고장 식별에 유효한 소분산 패턴이 손실됨.
- **결론: 이 데이터에서는 원본 피처가 PCA 압축 피처보다 분류 성능이 우월.**
- PCA는 시각화·탐색 목적으로 유효하나, 최종 모델 입력으로는 원본 사용 권장.
