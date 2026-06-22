# XGBoost 심화 학습 폴더 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Telco Customer Churn 데이터로 XGBoost 내부 동작을 분류 문제로 학습하는 자기완결형 폴더(스캐폴드 노트북 + 정답 노트북 + 데이터 가이드 + 캐글 다운로드 가이드)를 만든다.

**Architecture:** `xgboost/` 폴더에 자기완결형 학습 콘텐츠를 둔다. 노트북은 Python 빌더 스크립트(nbformat)로 생성해 JSON 정확성을 보장하고, 정답 노트북은 `jupyter nbconvert --execute`로 위→아래 실행을 검증한다. 검증용 데이터는 공개 미러(IBM 샘플, Kaggle 원본과 동일 파일)에서 받아 `xgboost/data/telco_churn.csv`에 둔다.

**Tech Stack:** Jupyter(nbformat/nbconvert), pandas, numpy, scikit-learn, xgboost, matplotlib, seaborn — 모두 `requirements.txt`에 이미 존재.

## Global Constraints

- Python 인터프리터: `D:\project\personal\machine_learning\.venv\Scripts\python.exe` (상위 공용 venv).
- 모든 새 소스 파일 첫 줄: 역할을 적은 한글 주석 (CLAUDE.md 규칙 6). 노트북은 첫 마크다운 셀 제목이 이를 대신.
- 한글 폰트 공통 설정: `plt.rcParams['font.family'] = 'Malgun Gothic'` + `plt.rcParams['axes.unicode_minus'] = False`.
- 재현성 전역 상수: `RANDOM_STATE = 42`.
- 데이터 경로(노트북 기준 상대): `data/telco_churn.csv` (노트북은 `xgboost/`에서 실행 가정).
- 노트북 셀은 위→아래 순서대로 실행 (변수 의존 관계 있음).
- 한글 문장은 마침표로 끝낸다 (CLAUDE.md 규칙 5, 콜론 금지).
- 추가 라이브러리 설치 없음.

---

### Task 1: 폴더 구조 + 검증용 데이터 확보

**Files:**
- Create: `xgboost/data/.gitkeep`
- Create: `xgboost/data/telco_churn.csv` (공개 미러에서 다운로드)

**Interfaces:**
- Produces: `xgboost/data/telco_churn.csv` — 7,043행 × 21열, 타깃 `Churn`(Yes/No). 이후 노트북 검증이 이 파일에 의존.

- [ ] **Step 1: 폴더 생성**

```bash
mkdir -p xgboost/data
touch xgboost/data/.gitkeep
```

- [ ] **Step 2: 공개 미러에서 Telco Churn CSV 다운로드**

IBM 샘플 데이터(Kaggle blastchar/telco-customer-churn 원본과 동일 파일)를 공개 GitHub 미러에서 받는다.

```bash
curl -L -o xgboost/data/telco_churn.csv \
  "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
```

- [ ] **Step 3: 데이터 로드 검증**

Run:
```bash
D:/project/personal/machine_learning/.venv/Scripts/python.exe -c "import pandas as pd; df=pd.read_csv('xgboost/data/telco_churn.csv'); print(df.shape); print('Churn' in df.columns); print(df['Churn'].value_counts(normalize=True).round(3).to_dict())"
```
Expected: `(7043, 21)`, `True`, 이탈률 약 `{'No': 0.735, 'Yes': 0.265}`.

만약 shape나 컬럼이 다르면 미러가 바뀐 것이므로 다른 공개 미러를 찾아 동일 파일(`Telco-Customer-Churn.csv`, 7043×21)을 확보한다.

- [ ] **Step 4: 커밋**

```bash
git add xgboost/data/.gitkeep xgboost/data/telco_churn.csv
git commit -m "feat: xgboost 학습 폴더 + Telco Churn 검증 데이터 추가"
```

---

### Task 2: 캐글 다운로드 가이드

**Files:**
- Create: `docs/guide/kaggle-download-guide.md`

**Interfaces:**
- Produces: `docs/guide/kaggle-download-guide.md` — Task 3의 데이터 가이드가 이 문서를 상대링크로 참조.

- [ ] **Step 1: 가이드 작성**

`docs/guide/kaggle-download-guide.md`를 생성한다. 첫 줄은 한글 역할 주석(`<!-- ... -->`). 기존 `docs/guide/dataset-guide.md`의 친절한 해설체를 따른다. 다음 내용을 포함한다.

1. 한 줄 요약 — 캐글이 무엇이고 왜 가입이 필요한가.
2. **방법 A: 웹 브라우저(추천, 초보자용)** — 단계별.
   - 1) https://www.kaggle.com 접속 → 우상단 **Register**로 무료 가입(구글 계정 가능).
   - 2) 이메일 인증 완료.
   - 3) 검색창에 `Telco Customer Churn` 입력 → 결과에서 **BlastChar**의 *Telco Customer Churn* 데이터셋 클릭 (직접 링크: `https://www.kaggle.com/datasets/blastchar/telco-customer-churn`).
   - 4) 데이터셋 페이지에서 **Download** 버튼 클릭 (로그인 상태여야 보임). `archive.zip`이 받아진다.
   - 5) zip 압축 해제 → 안에 `WA_Fn-UseC_-Telco-Customer-Churn.csv` 파일이 있다.
   - 6) 그 파일을 `xgboost/data/` 폴더로 옮기고 이름을 `telco_churn.csv`로 변경.
   - 7) 노트북에서 `pd.read_csv('data/telco_churn.csv')`로 읽힌다.
3. **방법 B: Kaggle API(참고)** — 명령줄에 익숙해진 뒤 쓰는 방법.
   - 1) `pip install kaggle`.
   - 2) 캐글 사이트 → 우상단 프로필 → **Settings** → **API** → **Create New Token** → `kaggle.json` 다운로드.
   - 3) `kaggle.json`을 `C:\Users\<사용자>\.kaggle\kaggle.json`에 둔다.
   - 4) `kaggle datasets download -d blastchar/telco-customer-churn` 실행 → zip 다운로드.
   - 5) 압축 해제 후 CSV를 `xgboost/data/telco_churn.csv`로 이동·개명.
4. **자주 막히는 곳** — Download 버튼이 안 보이면 로그인/이메일 인증 확인. 파일명에 공백·대시가 많으니 개명 권장. 확장자 `.csv` 확인.
5. 마지막 한 줄 — 이 저장소에는 검증용으로 동일 데이터(`xgboost/data/telco_churn.csv`)가 이미 들어 있어, 직접 받지 않아도 노트북은 바로 돌아간다. 위 절차는 "캐글에서 직접 받는 법"을 익히기 위한 연습이다.

- [ ] **Step 2: 마크다운 렌더 점검**

가이드를 열어 제목 계층·코드블록·링크가 깨지지 않는지 육안 확인. placeholder(TODO/TBD) 없는지 확인.

- [ ] **Step 3: 커밋**

```bash
git add docs/guide/kaggle-download-guide.md
git commit -m "docs: 캐글 데이터 다운로드 초보자 가이드 추가"
```

---

### Task 3: Telco Churn 데이터 가이드

**Files:**
- Create: `docs/guide/telco-churn-dataset-guide.md`

**Interfaces:**
- Consumes: `docs/guide/kaggle-download-guide.md` (상대링크 `kaggle-download-guide.md`).

- [ ] **Step 1: 가이드 작성**

`docs/guide/telco-churn-dataset-guide.md`를 생성한다. 첫 줄은 한글 역할 주석. 기존 `dataset-guide.md`와 동일한 구성·해설체를 따른다. 다음 절을 포함한다.

1. **한 문장 요약** — 통신사 고객 7,043명의 가입 정보·서비스 이용 내역을 한 줄씩 기록하고 "이 고객이 해지(이탈)했는가"를 라벨로 붙인 표.
2. **표의 생김새** — 7,043행 × 21열. 역할별 분류.
   - 식별용: `customerID` (학습에 안 씀).
   - 인구통계: `gender`, `SeniorCitizen`, `Partner`, `Dependents`.
   - 가입/계약: `tenure`(가입 개월 수), `Contract`(월/1년/2년), `PaperlessBilling`, `PaymentMethod`.
   - 서비스: `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`.
   - 요금: `MonthlyCharges`(월 요금), `TotalCharges`(누적 요금, **문자열로 저장되어 공백→NaN 함정 있음**).
   - 타깃: `Churn`(Yes=이탈 / No=잔류).
3. **가장 중요한 함정** — (a) 클래스 불균형: 이탈 약 26%(완전 균형은 아니지만 AI4I의 3.4%보다는 덜 심함, 그래도 Accuracy보다 F1/AUC를 본다). (b) `TotalCharges` 데이터 타입 함정: 숫자처럼 보이지만 object(문자열)이고 일부 행이 공백 `" "` → `pd.to_numeric(..., errors='coerce')`로 변환 후 결측 처리 필요.
4. **이 폴더에서 뭘 하나** — XGBoost 내부(부스팅·하이퍼파라미터·early stopping·과적합·feature importance)를 이 데이터로 학습. AI4I PCA 노트북과 도메인이 달라 신선함.
5. **데이터 받는 법** — "캐글에서 받는 자세한 절차는 [캐글 다운로드 가이드](kaggle-download-guide.md) 참고. 단, 이 저장소엔 검증용으로 동일 데이터가 이미 들어 있다."
6. **한눈 요약 카드** — 행/열, 타깃, 이탈률, 주요 피처군, 안 쓰는 열(`customerID`), 핵심 평가지표(F1/ROC-AUC/PR-AUC), 풀려는 문제(이탈 예측).
7. 출처 표기 — Kaggle: BlastChar, Telco Customer Churn (IBM 샘플 데이터).

- [ ] **Step 2: placeholder·콜론 점검**

문서에 TODO/TBD 없는지, 한글 문장이 콜론으로 끝나지 않는지 확인.

- [ ] **Step 3: 커밋**

```bash
git add docs/guide/telco-churn-dataset-guide.md
git commit -m "docs: Telco Churn 데이터셋 안내 문서 추가"
```

---

### Task 4: 정답 노트북 생성 및 실행 검증

**Files:**
- Create: `xgboost/_build_answer_nb.py` (임시 빌더, Task 종료 시 삭제)
- Create: `xgboost/xgboost_deep_dive_answer.ipynb`

**Interfaces:**
- Consumes: `xgboost/data/telco_churn.csv` (Task 1).
- Produces: `xgboost/xgboost_deep_dive_answer.ipynb` — Task 5의 스캐폴드가 이 노트북의 마크다운 셀을 그대로 공유.

빌더 스크립트는 `nbformat`으로 셀 리스트(마크다운/코드 번갈아)를 구성해 `.ipynb`로 저장한다. 셀 메타에 커널 `python3` 지정. 10개 섹션을 아래 내용으로 채운다. 각 섹션 = 설명 마크다운 셀 + 완성 코드 셀(+ 필요 시 관찰 메모 마크다운).

공통 설정 셀(맨 앞):
```python
# ── 공통 설정 ──
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBClassifier
import xgboost as xgb
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False
RANDOM_STATE = 42
```

섹션별 코드 핵심:
- ① 로드: `df = pd.read_csv('data/telco_churn.csv')`, `df.shape`, `df.head()`, `df['Churn'].value_counts(normalize=True)`.
- ② 전처리 함정: `df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')`, 결측 개수 확인 후 `df = df.dropna(subset=['TotalCharges'])` (또는 중앙값 대치). `df.dtypes`로 범주형/수치형 구분.
- ③ 인코딩 + 분할: `y = (df['Churn']=='Yes').astype(int)`, `X = df.drop(columns=['customerID','Churn'])`, `X = pd.get_dummies(X, drop_first=True)`. `train_test_split` 두 번으로 train/valid/test(예: 60/20/20) stratified 분할 (`random_state=RANDOM_STATE`, `stratify`).
- ④ 기본 모델: `pos_weight=(y_train==0).sum()/(y_train==1).sum()`, `XGBClassifier(scale_pos_weight=pos_weight, eval_metric='logloss', random_state=RANDOM_STATE)`. fit 후 test에서 `f1_score`, `roc_auc_score`, `average_precision_score` 출력.
- ⑤ 부스팅 직관: `n_estimators`를 [10,50,100,300]로 바꿔가며 valid F1/logloss 변화 출력, `learning_rate`와의 트레이드오프 설명.
- ⑥ early stopping: `XGBClassifier(n_estimators=1000, learning_rate=0.05, early_stopping_rounds=30, eval_metric='logloss')`, `fit(X_train,y_train, eval_set=[(X_valid,y_valid)], verbose=False)`, `model.best_iteration` 출력, `model.evals_result()`로 valid logloss 곡선 plot.
- ⑦ 하이퍼파라미터: `max_depth`, `min_child_weight`, `subsample`, `colsample_bytree`, `reg_lambda`, `gamma`를 1~2개씩 바꿔 valid 성능 비교하는 작은 루프. 각 파라미터가 과적합↔언더피팅에 주는 영향을 마크다운으로 설명.
- ⑧ 과적합 진단: `eval_set=[(X_train,y_train),(X_valid,y_valid)]`로 학습 후 `evals_result()`의 train vs valid logloss를 한 그래프에 그려 갭(과적합) 관찰. 얕은 트리 vs 깊은 트리 비교.
- ⑨ feature importance: `xgb.plot_importance(model, importance_type='gain', max_num_features=15)`, gain/weight/cover 차이를 마크다운으로 설명. 어떤 피처(`Contract`, `tenure`, `MonthlyCharges` 등)가 이탈을 설명하는지 메모.
- ⑩ 결론 마크다운: XGBoost 사용 체크리스트(불균형 가중치 → early stopping으로 트리 수 자동 결정 → 학습 곡선으로 과적합 점검 → feature importance로 해석), 기존 PCA 노트북과의 연결("좋은 입력 + 잘 제어된 부스팅").

- [ ] **Step 1: 빌더 스크립트 작성**

`xgboost/_build_answer_nb.py`를 작성한다. 첫 줄 한글 역할 주석. `nbformat.v4`로 위 셀들을 리스트로 구성하고 `xgboost_deep_dive_answer.ipynb`로 저장. 마크다운 셀은 완성된 한글 설명, 코드 셀은 위 핵심 코드를 실제 동작하는 형태로 작성.

- [ ] **Step 2: 노트북 파일 생성**

Run:
```bash
D:/project/personal/machine_learning/.venv/Scripts/python.exe xgboost/_build_answer_nb.py
```
Expected: `xgboost/xgboost_deep_dive_answer.ipynb` 생성, 에러 없음.

- [ ] **Step 3: 노트북 위→아래 실행 검증**

Run (작업 디렉터리를 `xgboost/`로 두어 상대경로 `data/...`가 맞도록 실행):
```bash
D:/project/personal/machine_learning/.venv/Scripts/python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 xgboost/xgboost_deep_dive_answer.ipynb
```
주의: nbconvert는 노트북 파일이 있는 디렉터리를 작업 디렉터리로 삼으므로 `data/telco_churn.csv` 상대경로가 맞는다. 만약 경로 에러가 나면 `cd xgboost &&` 후 파일명만으로 재실행.
Expected: 모든 셀 에러 없이 실행 완료(exit 0). 셀 출력이 노트북에 채워짐.

- [ ] **Step 4: 실행 실패 시 수정**

에러가 나면 에러 메시지(스택트레이스)를 그대로 읽고 해당 셀 코드를 고친 뒤 Step 2~3 재실행. 추측 금지 (CLAUDE.md 규칙 10).

- [ ] **Step 5: 빌더 스크립트 삭제**

```bash
rm xgboost/_build_answer_nb.py
```

- [ ] **Step 6: 커밋**

```bash
git add xgboost/xgboost_deep_dive_answer.ipynb
git commit -m "feat: XGBoost 심화 정답 노트북 추가 (실행 검증 완료)"
```

---

### Task 5: 스캐폴드 노트북 생성

**Files:**
- Create: `xgboost/_build_scaffold_nb.py` (임시 빌더, Task 종료 시 삭제)
- Create: `xgboost/xgboost_deep_dive.ipynb`

**Interfaces:**
- Consumes: Task 4 정답 노트북의 마크다운 셀 텍스트(동일하게 재사용).
- Produces: `xgboost/xgboost_deep_dive.ipynb` — 마크다운 완성 + 코드 셀은 TODO 힌트만.

스캐폴드 규칙:
- 마크다운 셀: 정답 노트북과 동일.
- 공통 설정 셀: 정답과 동일한 완성본 제공.
- 그 외 코드 셀: 실제 코드를 지우고 `# TODO:` + 힌트 주석으로 대체. 힌트는 "무엇을 하는지 + 쓸 함수/인자 이름"까지 알려주되 정답 코드는 쓰지 않는다.

예시 (섹션② 코드 셀):
```python
# TODO: TotalCharges 전처리 함정을 처리하세요.
#  - 힌트1: df['TotalCharges']는 숫자처럼 보이지만 문자열(object)입니다.
#           pd.to_numeric(..., errors='coerce')로 숫자 변환하면 공백은 NaN이 됩니다.
#  - 힌트2: 변환 후 df.isna().sum()으로 결측 개수를 확인하세요.
#  - 힌트3: 결측 행은 dropna(subset=['TotalCharges'])로 제거하거나 중앙값으로 대치하세요.
#  - 힌트4: df.dtypes로 범주형(object)과 수치형 컬럼을 구분해 두세요.
```

- [ ] **Step 1: 빌더 스크립트 작성**

`xgboost/_build_scaffold_nb.py`를 작성한다. 첫 줄 한글 역할 주석. 정답 노트북과 동일한 마크다운 셀 + 공통 설정 셀 + 각 섹션 코드 셀을 위 형식의 TODO 힌트로 채워 `xgboost_deep_dive.ipynb`로 저장.

- [ ] **Step 2: 노트북 파일 생성**

Run:
```bash
D:/project/personal/machine_learning/.venv/Scripts/python.exe xgboost/_build_scaffold_nb.py
```
Expected: `xgboost/xgboost_deep_dive.ipynb` 생성, 에러 없음.

- [ ] **Step 3: 유효성 + 공통 설정 셀 실행 검증**

nbformat 유효성 검사:
```bash
D:/project/personal/machine_learning/.venv/Scripts/python.exe -c "import nbformat; nb=nbformat.read('xgboost/xgboost_deep_dive.ipynb', as_version=4); nbformat.validate(nb); print('valid, cells=', len(nb.cells))"
```
Expected: `valid, cells= N` (에러 없음).

공통 설정 셀만 실행해도 import가 되는지 확인(전체 실행은 TODO라 불가):
```bash
D:/project/personal/machine_learning/.venv/Scripts/python.exe -c "import numpy, pandas, seaborn, matplotlib, xgboost; print('imports OK')"
```
Expected: `imports OK`.

- [ ] **Step 4: 육안 점검**

스캐폴드 노트북을 열어 (a) 마크다운 설명이 정답과 동일하게 들어갔는지, (b) 코드 셀이 TODO 힌트만 있고 정답 코드가 새지 않았는지, (c) 공통 설정 셀만 완성본인지 확인.

- [ ] **Step 5: 빌더 스크립트 삭제**

```bash
rm xgboost/_build_scaffold_nb.py
```

- [ ] **Step 6: 커밋**

```bash
git add xgboost/xgboost_deep_dive.ipynb
git commit -m "feat: XGBoost 심화 스캐폴드(연습) 노트북 추가"
```

---

### Task 6: 최종 점검

**Files:** 없음 (검증만).

- [ ] **Step 1: 산출물 5종 존재 확인**

Run:
```bash
ls xgboost/xgboost_deep_dive.ipynb xgboost/xgboost_deep_dive_answer.ipynb xgboost/data/telco_churn.csv docs/guide/telco-churn-dataset-guide.md docs/guide/kaggle-download-guide.md
```
Expected: 5개 파일 모두 존재.

- [ ] **Step 2: 임시 빌더 잔존 여부 확인**

Run:
```bash
ls xgboost/_build_*.py 2>/dev/null && echo "남아있음 - 삭제 필요" || echo "정리 완료"
```
Expected: `정리 완료`.

- [ ] **Step 3: git 상태 확인**

Run: `git status --short`
Expected: 커밋 안 된 잔여 변경 없음(깨끗).

---

## Self-Review

- **Spec coverage:** 산출물 5종(스캐폴드/정답 노트북, data 폴더, Telco 가이드, 캐글 가이드) → Task 5/4/1/3/2가 각각 담당. 10섹션 구성 → Task 4·5에 반영. 스캐폴드 밀도 규칙 → Task 5. 범위(자동탐색 제외, SHAP 언급만) → Task 4 섹션⑦·⑨ 명시. 의존성 추가 없음 → Global Constraints. 성공 기준(정답 실행, 스캐폴드 TODO 유지, 가이드 자립) → Task 4·5·6.
- **Placeholder scan:** 계획 내 TODO는 "스캐폴드 노트북에 들어갈 의도된 TODO 힌트"뿐이며 계획 자체의 미완성 표시는 없음.
- **Type consistency:** 데이터 경로 `data/telco_churn.csv`, 타깃 파생 `y=(df['Churn']=='Yes').astype(int)`, 변수명(`X_train/valid/test`, `pos_weight`)이 Task 4·5에서 일치.
