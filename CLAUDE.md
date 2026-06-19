# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 프로젝트 목적

**개인 학습용** 리포지토리. `docs/ppt/데이터분석_상관관계_PCA_이해.pptx` PPT의 AI 파이프라인(수집→EDA→피처선택→모델학습→평가)을 AI4I 2020 데이터로 직접 따라가는 Jupyter 노트북을 만드는 것이 목표다. 결과 성능보다 **각 단계의 의미 이해**가 우선이다.

## 환경

```powershell
# 가상환경 (상위 공용 디렉터리)
D:\project\personal\machine_learning\.venv\

# 라이브러리 설치
D:\project\personal\machine_learning\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Jupyter 커널 등록 (최초 1회)
D:\project\personal\machine_learning\.venv\Scripts\python.exe -m ipykernel install --user --name ml-venv --display-name "Python 3 (ml-venv)"

# 노트북 실행
D:\project\personal\machine_learning\.venv\Scripts\jupyter.exe lab
```

자세한 실행 방법은 [docs/how-to-run.md](docs/how-to-run.md) 참고.

## 핵심 파일

- **`pca_model_comparison.ipynb`** — 메인 학습 노트북. 섹션①~⑩이 PPT 슬라이드와 1:1 대응.
- **`data/ai4i2020.csv`** — AI4I 2020 Predictive Maintenance Dataset (10,000행 × 14열).
- **`requirements.txt`** — 의존 라이브러리 목록.

## 데이터 및 타깃

- 타깃: `Machine failure` (이진 분류, 고장 비율 ~3.4% — **심각한 불균형**)
- 수치 피처 5종: `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`
- 평가 지표: **F1 / ROC-AUC / PR-AUC** 중심. Accuracy는 불균형 탓에 96%를 쉽게 넘으므로 학습 함정 시연에만 사용.

## 노트북 설계 원칙

- 각 섹션은 `한글 마크다운 설명 셀 + 코드 셀` 구조. "무엇을·왜 보는가"를 먼저 설명 후 코드.
- 한글 폰트: `plt.rcParams['font.family'] = 'Malgun Gothic'` + `axes.unicode_minus = False` — 공통 설정 셀에서 전역 적용.
- 재현성: `RANDOM_STATE = 42` 전역 상수로 통일.
- 모든 셀은 **위에서 아래로 순서대로** 실행해야 함 (변수 의존 관계 있음).

## 모델 비교 구성

- 모델 5종: 로지스틱 회귀, 결정트리, 랜덤포레스트, SVM, XGBoost
- 전략: Stratified 5-fold CV + `class_weight='balanced'` (XGBoost는 `scale_pos_weight`)
- 비교 실험: 원본 5개 피처 vs PCA 압축 피처(누적 설명력 85% 기준 주성분 수)

## 실험 결과 (참고)

- PCA n_keep = 3 (PC1 38% + PC2 37% + PC3 20% = 95%)
- 원본 피처 최고 모델: XGBoost F1=0.710, ROC-AUC=0.975
- PCA 3차원 XGBoost F1=0.395 — 분산 기준 압축이 분류 성능과 항상 일치하지 않음을 보여주는 핵심 학습 포인트

## 범위 외 (이 프로젝트에서 다루지 않음)

- 하이퍼파라미터 튜닝 (GridSearch 등)
- 다중 고장 유형 (TWF/HDF/PWF/OSF/RNF) 다중분류
- 모델 배포·저장·서빙
