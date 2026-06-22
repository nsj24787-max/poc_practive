<!-- xgboost 학습 폴더(스캐폴드+정답 노트북+데이터 가이드) 설계 명세 -->

# XGBoost 심화 학습 폴더 — 설계 명세

작성일: 2026-06-22

## 1. 목적

기존 `pca_model_comparison.ipynb`는 XGBoost를 분류기 5종 중 하나로만 사용한다.
이 폴더는 그것과 차별화하여 **XGBoost 자체의 내부 동작을 분류 문제로 깊게 학습**하는 것이 목적이다.
다루는 개념은 부스팅 원리, 핵심 하이퍼파라미터, early stopping, 과적합 제어, feature importance다.

결과 성능보다 **각 개념의 의미 이해**가 우선이라는 프로젝트 대원칙을 따른다.

## 2. 데이터셋

- **Telco Customer Churn** (Kaggle 인기 데이터, 통신사 고객 이탈 예측).
- 약 7,043행 × 21열, 범주형+수치형 혼합, 타깃 `Churn`(Yes/No), 이탈률 약 26%.
- 캐글 API 키가 없으므로 **사용자가 수동 다운로드**하여 `xgboost/data/telco_churn.csv`로 저장한다.
  (원본 파일명 `WA_Fn-UseC_-Telco-Customer-Churn.csv` → `telco_churn.csv`로 변경.)
- 다운로드 절차는 데이터 가이드 문서에 안내한다.

## 3. 산출물 (5종)

| 산출물 | 경로 | 내용 |
|---|---|---|
| 연습 노트북(스캐폴드) | `xgboost/xgboost_deep_dive.ipynb` | 마크다운 설명은 완성, 코드 셀은 `# TODO` 힌트 주석만. 사용자가 코드를 직접 채움 |
| 정답 노트북 | `xgboost/xgboost_deep_dive_answer.ipynb` | 코드 셀까지 완성된 대조용 레퍼런스 |
| 데이터 폴더 | `xgboost/data/` | 사용자가 받은 `telco_churn.csv`를 두는 위치 |
| 데이터 가이드 | `docs/guide/telco-churn-dataset-guide.md` | 기존 `dataset-guide.md`와 동일한 친절한 한글 해설체. Telco Churn 데이터 설명 |
| 캐글 다운로드 가이드 | `docs/guide/kaggle-download-guide.md` | 캐글 가입부터 다운로드·압축해제·파일 배치까지 초보자용 단계별 안내. 웹 UI 방식(기본) + API 방식(참고) 둘 다 |

> 데이터 가이드는 "받는 법" 절에서 캐글 다운로드 가이드를 링크로 연결한다.

폴더는 **자기완결형**으로 한다. 노트북은 자기 폴더(`xgboost/`) 기준 상대경로 `data/telco_churn.csv`로 데이터를 읽는다.

## 4. 노트북 구성 (PPT식 10섹션)

각 섹션 = `한글 설명 마크다운 셀 + 코드 셀` 구조. "무엇을·왜 보는가"를 먼저 설명한 뒤 코드.

| 섹션 | 주제 | XGBoost 학습 포인트 |
|---|---|---|
| ① | 데이터 로드 & 기본 정보 | `Churn`(Yes/No)→1/0 변환, 이탈률 ~26% 확인, dtypes 점검 |
| ② | 빠른 EDA & 전처리 함정 | `TotalCharges` 공백→NaN 함정, 범주형 vs 수치형 구분 |
| ③ | 전처리 + 데이터 분할 | 범주형 인코딩(원-핫), train/valid/test stratified 분할 |
| ④ | XGBoost 기본 모델 | baseline 학습, 불균형 지표(F1/ROC-AUC/PR-AUC), `scale_pos_weight` |
| ⑤ | 부스팅 원리 직관 | 트리를 순차로 더하는 개념, `n_estimators`↔`learning_rate` 관계 |
| ⑥ | Early stopping | `eval_set`+`early_stopping_rounds`, `best_iteration`, 검증 곡선 |
| ⑦ | 핵심 하이퍼파라미터 | `max_depth`·`learning_rate`·`min_child_weight`·`subsample`·`colsample_bytree`·`reg_lambda`·`gamma` 직관 |
| ⑧ | 과적합 진단 | `evals_result()`로 train vs valid 학습 곡선 비교 |
| ⑨ | Feature importance | gain/weight/cover 차이, `plot_importance`, 어떤 피처가 이탈을 설명하나 |
| ⑩ | 정리 & 결론 | XGBoost 사용 체크리스트, 기존 PCA 노트북과의 연결 |

### 노트북 공통 규약 (기존 프로젝트와 통일)

- 한글 폰트: `plt.rcParams['font.family'] = 'Malgun Gothic'` + `axes.unicode_minus = False`.
- 재현성: `RANDOM_STATE = 42` 전역 상수.
- 공통 설정 셀(import·폰트·시드)은 보일러플레이트이므로 **스캐폴드에서도 완성본 제공**.
- 모든 셀은 위에서 아래로 순서대로 실행 (변수 의존 관계 있음).

## 5. 스캐폴드 밀도

- **마크다운 셀**: 완성 (양쪽 노트북 동일).
- **코드 셀(스캐폴드 노트북)**: `# TODO:` + 힌트 주석(쓸 함수·인자 명시)만. 실제 코드는 사용자가 작성.
- **코드 셀(정답 노트북)**: 완전히 실행 가능한 완성 코드.
- 공통 설정 셀은 양쪽 모두 완성본.

## 6. 범위 (Scope)

### 다룬다
- 부스팅 직관, 핵심 하이퍼파라미터를 **손으로 바꿔보며** 잡는 직관.
- early stopping, 과적합 학습 곡선, feature importance 세 종류(gain/weight/cover).

### 다루지 않는다
- GridSearch/Optuna 등 **자동 하이퍼파라미터 탐색** (⑦은 수동 비교까지만).
- SHAP 상세 (⑨ 말미에 "더 배우려면" 한 줄 언급만).
- 모델 배포·저장·서빙.

> 프로젝트 CLAUDE.md는 "하이퍼파라미터 튜닝"을 범위 외로 두지만, 이 폴더는 XGBoost 이해가 목적이므로
> 자동 탐색이 아닌 **수동 직관 잡기**에 한해 의도적으로 포함한다.

## 7. 의존성

- `requirements.txt`에 `xgboost`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`이 이미 있어 **추가 설치 불필요**.

## 8. 성공 기준

- 정답 노트북이 위에서 아래로 오류 없이 전부 실행된다.
- 스캐폴드 노트북은 공통 설정 셀만 실행되고, 나머지 코드 셀은 TODO 주석만 있어 사용자가 채울 수 있다.
- 데이터 가이드만 읽어도 Telco Churn 데이터가 무엇이고 어떻게 받는지 이해된다.
