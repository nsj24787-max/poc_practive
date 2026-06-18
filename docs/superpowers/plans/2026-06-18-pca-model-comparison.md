# PCA & 모델 비교 학습 노트북 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** PPT의 AI 파이프라인(수집→EDA→피처선택→모델학습→평가)을 AI4I 2020 데이터로 따라가는 학습용 Jupyter 노트북을 만든다.

**Architecture:** 단일 노트북 `pca_model_comparison.ipynb`에 PPT 슬라이드와 1:1 대응하는 10개 섹션을 둔다. 각 섹션은 한글 설명 마크다운 셀 + 코드 셀로 구성. 검증은 pytest가 아니라 "셀을 실행해 예상 출력/그래프가 나오는지" 확인으로 한다(학습용 EDA 노트북 특성).

**Tech Stack:** Python 3.12, pandas, numpy, scikit-learn, matplotlib, seaborn, xgboost, jupyter

## Global Constraints

- 가상환경: `D:\project\personal\machine_learning\.venv` (상위 공용 디렉터리). 모든 설치·커널은 이 venv 사용.
- 작업 디렉터리: `d:\project\personal\machine_learning\ridge_regression`
- 데이터 타깃: `Machine failure` (이진, 불량 ~3.4% 불균형). 평가는 accuracy 아닌 F1/ROC-AUC/PR-AUC 중심.
- 모든 마크다운 설명은 한글, 문장은 마침표로 끝냄(콜론 금지). 새 소스 파일 첫 줄은 한글 역할 주석.
- 그래프 한글 폰트: Windows `Malgun Gothic`, `axes.unicode_minus=False`.
- 모델 5종: 로지스틱 회귀 · 결정트리 · 랜덤포레스트 · XGBoost · SVM. 기본 하이퍼파라미터(튜닝 없음).
- 재현성: `random_state=42` 고정.

---

### Task 1: 환경 구성 및 데이터 확보

**Files:**
- Create: `D:\project\personal\machine_learning\.venv\` (가상환경)
- Create: `d:\project\personal\machine_learning\ridge_regression\requirements.txt`
- Create: `d:\project\personal\machine_learning\ridge_regression\data\ai4i2020.csv`
- Create: `d:\project\personal\machine_learning\ridge_regression\checklist.md`
- Create: `d:\project\personal\machine_learning\ridge_regression\context-notes.md`

**Interfaces:**
- Produces: 활성화 가능한 venv, 설치된 라이브러리, 로컬 CSV(`data/ai4i2020.csv`).

- [ ] **Step 1: venv 생성**

PowerShell:
```powershell
py -3.12 -m venv D:\project\personal\machine_learning\.venv
```

- [ ] **Step 2: requirements.txt 작성**

```
pandas
numpy
scikit-learn
matplotlib
seaborn
xgboost
jupyter
ipykernel
```

- [ ] **Step 3: 라이브러리 설치**

```powershell
D:\project\personal\machine_learning\.venv\Scripts\python.exe -m pip install --upgrade pip
D:\project\personal\machine_learning\.venv\Scripts\python.exe -m pip install -r d:\project\personal\machine_learning\ridge_regression\requirements.txt
```
Expected: 모든 패키지 설치 성공, 에러 없음.

- [ ] **Step 4: 설치 검증**

```powershell
D:\project\personal\machine_learning\.venv\Scripts\python.exe -c "import pandas,numpy,sklearn,matplotlib,seaborn,xgboost; print('all ok', sklearn.__version__, xgboost.__version__)"
```
Expected: `all ok <버전> <버전>` 출력.

- [ ] **Step 5: 데이터 다운로드**

```powershell
D:\project\personal\machine_learning\.venv\Scripts\python.exe -c "import urllib.request,os; os.makedirs(r'd:\project\personal\machine_learning\ridge_regression\data',exist_ok=True); urllib.request.urlretrieve('https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv', r'd:\project\personal\machine_learning\ridge_regression\data\ai4i2020.csv')"
```
다운로드 실패 시 대체: Kaggle 페이지(`stephanmatzka/predictive-maintenance-dataset-ai4i-2020`)에서 수동 저장.

- [ ] **Step 6: 데이터 검증**

```powershell
D:\project\personal\machine_learning\.venv\Scripts\python.exe -c "import pandas as pd; df=pd.read_csv(r'd:\project\personal\machine_learning\ridge_regression\data\ai4i2020.csv'); print(df.shape); print(df['Machine failure'].mean())"
```
Expected: `(10000, 14)` 그리고 고장 비율 약 0.03대 값.

- [ ] **Step 7: checklist.md / context-notes.md 초기화**

`checklist.md`: 본 계획의 Task 1~11을 체크박스로 옮겨 적는다.
`context-notes.md`: 데이터 출처(UCI URL), venv 위치, 타깃 불균형(~3.4%)을 기록한다.

---

### Task 2: 노트북 생성 + 공통 설정 + 섹션① 데이터 로드

**Files:**
- Create: `d:\project\personal\machine_learning\ridge_regression\pca_model_comparison.ipynb`

**Interfaces:**
- Produces: 로드된 `df`, 수치 피처 목록 `num_cols`, 타깃 `y`. 이후 모든 섹션이 사용.

- [ ] **Step 1: 노트북 첫 마크다운 셀**

제목 + 목적(PPT 파이프라인 학습) + 목차(10개 섹션) 한글 설명.

- [ ] **Step 2: 공통 설정 코드 셀**

```python
# 공통 import 및 한글 폰트/재현성 설정
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False
RANDOM_STATE = 42
```

- [ ] **Step 3: 섹션① 마크다운 + 로드 셀**

마크다운: "왜 데이터를 먼저 보는가(EDA)" 설명. 코드:
```python
df = pd.read_csv('data/ai4i2020.csv')
print(df.shape)
df.head()
```

- [ ] **Step 4: 데이터 개요 셀**

```python
df.info()
print('결측치\n', df.isna().sum())
num_cols = ['Air temperature [K]','Process temperature [K]',
            'Rotational speed [rpm]','Torque [Nm]','Tool wear [min]']
y = df['Machine failure']
print('고장 비율:', y.mean())
y.value_counts().plot(kind='bar', title='타깃 불균형 (0=정상, 1=고장)')
```
마크다운으로 "고장이 ~3.4%뿐 → accuracy 함정" 메모.

- [ ] **Step 5: 실행 검증**

노트북을 위에서부터 실행. Expected: shape `(10000,14)`, 결측 0, 고장 비율 ~0.034, 막대그래프 표시.

- [ ] **Step 6: 진행 기록**

`checklist.md` Task 2 체크, `context-notes.md`에 `num_cols` 확정 컬럼명 기록(데이터의 실제 대괄호 단위 포함).

---

### Task 3: 섹션② 산점도

**Files:**
- Modify: `pca_model_comparison.ipynb`

**Interfaces:**
- Consumes: `df`, `num_cols`, `y`.

- [ ] **Step 1: 마크다운 셀** — 산점도 정의·보는 법(우상향=양, 흩어짐=약, 동떨어진 점=이상치, 색=고장).

- [ ] **Step 2: 코드 셀**

```python
fig, axes = plt.subplots(1, 2, figsize=(12,5))
sns.scatterplot(data=df, x='Rotational speed [rpm]', y='Torque [Nm]',
                hue='Machine failure', alpha=0.5, ax=axes[0])
axes[0].set_title('회전속도 vs 토크 (색=고장)')
sns.scatterplot(data=df, x='Air temperature [K]', y='Process temperature [K]',
                hue='Machine failure', alpha=0.5, ax=axes[1])
axes[1].set_title('공기온도 vs 공정온도 (색=고장)')
plt.tight_layout(); plt.show()
```

- [ ] **Step 3: 실행 검증** — 두 산점도 표시. 회전속도↔토크는 음의 관계, 공기온도↔공정온도는 강한 양의 관계가 눈에 보임. 마크다운으로 관찰 메모.

- [ ] **Step 4:** `checklist.md` Task 3 체크.

---

### Task 4: 섹션③ 상관계수 (타깃과의 상관)

**Files:**
- Modify: `pca_model_comparison.ipynb`

**Interfaces:**
- Consumes: `df`, `num_cols`.
- Produces: `corr` (수치 피처 상관행렬) — 섹션④에서 재사용.

- [ ] **Step 1: 마크다운 셀** — 피어슨 r 정의, |r| 강/중/약 기준, 상관≠인과 주의.

- [ ] **Step 2: 코드 셀**

```python
corr = df[num_cols + ['Machine failure']].corr()
target_corr = corr['Machine failure'].drop('Machine failure').sort_values()
target_corr.plot(kind='barh', title='타깃(고장)과의 상관계수')
plt.axvline(0, color='gray', lw=0.8); plt.show()
target_corr
```

- [ ] **Step 3: 실행 검증** — 막대그래프 + 정렬된 상관값 표시. 마크다운으로 "타깃과 상관 높은 변수 = 피처 후보" 해석 메모.

- [ ] **Step 4:** `checklist.md` Task 4 체크.

---

### Task 5: 섹션④ 상관 히트맵 (다중공선성)

**Files:**
- Modify: `pca_model_comparison.ipynb`

**Interfaces:**
- Consumes: `corr`.

- [ ] **Step 1: 마크다운 셀** — 히트맵 보는 법, 빨강 덩어리=중복 정보=다중공선성.

- [ ] **Step 2: 코드 셀**

```python
plt.figure(figsize=(7,6))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0, vmin=-1, vmax=1)
plt.title('상관관계 히트맵'); plt.tight_layout(); plt.show()
```

- [ ] **Step 3: 실행 검증** — 히트맵 표시. 공기온도↔공정온도 ~0.88 강한 상관 확인(PPT의 전류↔전력에 대응). 마크다운으로 다중공선성 발견 메모.

- [ ] **Step 4:** `checklist.md` Task 5 체크.

---

### Task 6: 섹션⑤ 산점도 행렬 (pairplot)

**Files:**
- Modify: `pca_model_comparison.ipynb`

**Interfaces:**
- Consumes: `df`, `num_cols`.

- [ ] **Step 1: 마크다운 셀** — pairplot = 히트맵 숫자를 그림으로, 대각선=분포.

- [ ] **Step 2: 코드 셀**

```python
sample = df.sample(2000, random_state=RANDOM_STATE)  # 1만행은 무거우니 샘플
sns.pairplot(sample, vars=num_cols, hue='Machine failure',
             plot_kws={'alpha':0.4, 's':15}, corner=True)
plt.show()
```

- [ ] **Step 3: 실행 검증** — pairplot 그리드 표시(시간 다소 소요). 마크다운으로 "어떤 변수쌍이 고장을 잘 가르는지" 관찰 메모.

- [ ] **Step 4:** `checklist.md` Task 6 체크.

---

### Task 7: 섹션⑥ PCA (표준화 + 스크리 플롯)

**Files:**
- Modify: `pca_model_comparison.ipynb`

**Interfaces:**
- Consumes: `df`, `num_cols`.
- Produces: `X_scaled` (표준화 피처), `pca` (적합된 PCA 객체), `X_pca` (전체 주성분 점수), `n_keep` (누적 설명력 ~85% 도달 주성분 수).

- [ ] **Step 1: 마크다운 셀** — PCA 한 줄 정의(겹치는 변수를 핵심 축으로 압축), 스크리 플롯·누적 설명력 보는 법. PCA 전 표준화가 왜 필요한지.

- [ ] **Step 2: 코드 셀 (표준화 + 적합)**

```python
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
X = df[num_cols].values
X_scaled = StandardScaler().fit_transform(X)
pca = PCA().fit(X_scaled)
X_pca = pca.transform(X_scaled)
evr = pca.explained_variance_ratio_
cum = np.cumsum(evr)
n_keep = int(np.argmax(cum >= 0.85) + 1)
print('설명력:', evr.round(3)); print('누적:', cum.round(3)); print('85% 도달 주성분 수:', n_keep)
```

- [ ] **Step 3: 코드 셀 (스크리 플롯)**

```python
x = range(1, len(evr)+1)
plt.bar(x, evr, alpha=0.6, label='개별 설명력')
plt.plot(x, cum, 'o-', color='orange', label='누적 설명력')
plt.axhline(0.85, ls='--', color='gray'); plt.xlabel('주성분'); plt.legend()
plt.title('스크리 플롯'); plt.show()
```

- [ ] **Step 4: 실행 검증** — 설명력/누적 출력 + 스크리 플롯 표시. `n_keep`이 합리적(2~3) 확인. 마크다운으로 "N개 변수 → n_keep개로 압축" 메모.

- [ ] **Step 5:** `checklist.md` Task 7 체크.

---

### Task 8: 섹션⑦ PCA 2D 바이플롯

**Files:**
- Modify: `pca_model_comparison.ipynb`

**Interfaces:**
- Consumes: `X_pca`, `pca`, `num_cols`, `y`.

- [ ] **Step 1: 마크다운 셀** — 바이플롯 보는 법(점=샘플, 화살표=원래 변수 기여, 같은 방향=상관 높음).

- [ ] **Step 2: 코드 셀**

```python
plt.figure(figsize=(8,6))
plt.scatter(X_pca[y==0,0], X_pca[y==0,1], s=8, alpha=0.3, label='정상')
plt.scatter(X_pca[y==1,0], X_pca[y==1,1], s=12, alpha=0.6, color='red', label='고장')
for i, name in enumerate(num_cols):
    vx, vy = pca.components_[0,i], pca.components_[1,i]
    plt.arrow(0,0, vx*3, vy*3, color='k', head_width=0.1)
    plt.text(vx*3.2, vy*3.2, name, fontsize=8)
plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.0%})')
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.0%})')
plt.legend(); plt.title('PCA Biplot'); plt.show()
```

- [ ] **Step 3: 실행 검증** — 바이플롯 표시. 고장(빨강) 군집 위치와 변수 화살표 방향 관찰. 마크다운으로 메모.

- [ ] **Step 4:** `checklist.md` Task 8 체크.

---

### Task 9: 섹션⑧ 피처 선택·전처리 정리

**Files:**
- Modify: `pca_model_comparison.ipynb`

**Interfaces:**
- Consumes: 이전 섹션 관찰 결과.
- Produces: `feature_cols` (모델에 쓸 원본 피처 = `num_cols`로 확정).

- [ ] **Step 1: 마크다운 셀** — 상관/히트맵/PCA 결과를 표로 정리하고 "타깃과 관계있는 변수는 남기고, 겹치는 변수는 PCA로 합친다"는 PPT 실전순서 ②③ 요약.

- [ ] **Step 2: 코드 셀**

```python
feature_cols = num_cols  # 본 학습에서는 5개 수치 피처를 모델 입력으로 사용
print('모델 입력 피처:', feature_cols)
```

- [ ] **Step 3:** `checklist.md` Task 9 체크.

---

### Task 10: 섹션⑨ 모델 5종 비교 (원본 피처)

**Files:**
- Modify: `pca_model_comparison.ipynb`

**Interfaces:**
- Consumes: `df`, `feature_cols`, `y`, `RANDOM_STATE`.
- Produces: `evaluate(models, X, y)` 헬퍼 함수, `results_raw` (원본 피처 성능 DataFrame).

- [ ] **Step 1: 마크다운 셀** — 불균형이라 accuracy 대신 F1/ROC-AUC/PR-AUC, 층화 분할 + 5-fold CV + class_weight 설명.

- [ ] **Step 2: 코드 셀 (분할 + 모델 정의 + 평가 함수)**

```python
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

X_raw = df[feature_cols].values
pos_weight = (y==0).sum() / (y==1).sum()

def build_models():
    return {
        'LogReg': make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=1000)),
        'DecisionTree': DecisionTreeClassifier(class_weight='balanced', random_state=RANDOM_STATE),
        'RandomForest': RandomForestClassifier(class_weight='balanced', random_state=RANDOM_STATE),
        'SVM': make_pipeline(StandardScaler(), SVC(class_weight='balanced', probability=True, random_state=RANDOM_STATE)),
        'XGBoost': XGBClassifier(scale_pos_weight=pos_weight, eval_metric='logloss', random_state=RANDOM_STATE),
    }

def evaluate(X, y, label):
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    scoring = ['f1','roc_auc','average_precision','accuracy']
    rows = []
    for name, model in build_models().items():
        s = cross_validate(model, X, y, cv=cv, scoring=scoring)
        rows.append({'model':name, 'F1':s['test_f1'].mean(),
                     'ROC_AUC':s['test_roc_auc'].mean(),
                     'PR_AUC':s['test_average_precision'].mean(),
                     'Accuracy':s['test_accuracy'].mean()})
    return pd.DataFrame(rows).set_index('model').assign(feature_set=label)
```

- [ ] **Step 3: 코드 셀 (실행)**

```python
results_raw = evaluate(X_raw, y, '원본')
results_raw.sort_values('F1', ascending=False)
```

- [ ] **Step 4: 실행 검증** — 5개 모델 성능 표 출력. accuracy는 다 높지만(>0.96) F1은 모델별로 크게 차이남을 확인. 마크다운으로 "accuracy 함정" 메모.

- [ ] **Step 5:** `checklist.md` Task 10 체크.

---

### Task 11: 섹션⑩ 원본 vs PCA 피처 비교 + 결론

**Files:**
- Modify: `pca_model_comparison.ipynb`

**Interfaces:**
- Consumes: `evaluate`, `X_scaled`, `pca`, `n_keep`, `y`, `results_raw`.

- [ ] **Step 1: 마크다운 셀** — PCA 피처로도 같은 모델을 학습해 "차원 줄여도 성능이 유지/손실되는지" 비교하는 목적 설명.

- [ ] **Step 2: 코드 셀 (PCA 피처 평가)**

```python
X_pca_keep = pca.transform(X_scaled)[:, :n_keep]
results_pca = evaluate(X_pca_keep, y, f'PCA({n_keep}차원)')
comparison = pd.concat([results_raw, results_pca])
comparison
```

- [ ] **Step 3: 코드 셀 (시각화)**

```python
pivot = comparison.reset_index().pivot(index='model', columns='feature_set', values='F1')
pivot.plot(kind='bar', title='원본 vs PCA 피처 — F1 비교'); plt.ylabel('F1'); plt.xticks(rotation=0); plt.show()
```

- [ ] **Step 4: 마크다운 결론 셀** — (a) 어떤 모델이 F1 기준 가장 적합한지, (b) 원본 5차원 vs PCA n_keep차원의 성능 차이, (c) PPT 핵심 한 줄("좋은 입력이 좋은 모델을 만든다") 연결.

- [ ] **Step 5: 실행 검증** — 비교 표 + F1 막대그래프 표시, 결론 마크다운 작성 완료. 노트북 전체를 Kernel→Restart & Run All로 처음부터 끝까지 에러 없이 실행.

- [ ] **Step 6:** `checklist.md` Task 11 체크, `context-notes.md`에 최종 결론(최적 모델, PCA 비교 결과) 기록.

---

## Self-Review

**Spec coverage:** 스펙의 노트북 섹션 ①~⑩ 전부 Task 2~11에 매핑됨. 환경·데이터·산출물(requirements/data/checklist/context-notes)은 Task 1에 포함. 모델 5종·불균형 평가·원본vsPCA 비교 모두 반영.

**Placeholder scan:** 모든 코드 셀에 실제 코드 포함. TBD/TODO 없음.

**Type consistency:** `num_cols`(Task2)→`corr`(Task4)→히트맵(Task5), `X_scaled`/`pca`/`n_keep`(Task7)→바이플롯(Task8)·PCA비교(Task11), `evaluate`/`results_raw`(Task10)→비교(Task11) 일관. 컬럼명은 데이터 실제 단위표기(대괄호 포함)를 Task2 Step6에서 확정하도록 명시.

**주의:** 실제 CSV 컬럼명(대괄호/단위)은 Task2 실행 시 확정한다. 본 계획의 컬럼명이 다르면 그때 맞춘다.
