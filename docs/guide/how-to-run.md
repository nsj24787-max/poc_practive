# 노트북 실행 가이드

## 대상 파일

`pca_model_comparison.ipynb` — PCA & 모델 비교 학습 노트북

---

## 1. 사전 조건 확인

가상환경과 데이터 파일이 준비되어 있어야 합니다.

```
D:\project\personal\machine_learning\.venv\   ← 공용 가상환경
d:\project\personal\machine_learning\ridge_regression\
├── pca_model_comparison.ipynb
├── requirements.txt
└── data\
    └── ai4i2020.csv
```

데이터 파일이 없다면 아래 명령으로 다운로드합니다.

```powershell
D:\project\personal\machine_learning\.venv\Scripts\python.exe -c "
import urllib.request, os
os.makedirs('data', exist_ok=True)
urllib.request.urlretrieve(
    'https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv',
    'data/ai4i2020.csv'
)
print('완료')
"
```

---

## 2. Jupyter 커널 등록 (최초 1회)

노트북이 올바른 가상환경을 사용하도록 커널을 등록합니다.

```powershell
# ipykernel 설치 (이미 requirements.txt에 포함되어 있음)
D:\project\personal\machine_learning\.venv\Scripts\python.exe -m pip install ipykernel

# Jupyter에 커널로 등록
D:\project\personal\machine_learning\.venv\Scripts\python.exe -m ipykernel install --user --name ml-venv --display-name "Python 3 (ml-venv)"
```

---

## 3. Jupyter Lab / Notebook 실행

```powershell
# ridge_regression 디렉터리에서 실행
cd d:\project\personal\machine_learning\ridge_regression
D:\project\personal\machine_learning\.venv\Scripts\jupyter.exe lab
```

브라우저에서 `http://localhost:8888`이 자동으로 열립니다.

> Jupyter Lab 대신 클래식 Notebook을 선호한다면 `jupyter lab` 대신 `jupyter notebook`을 입력합니다.

---

## 4. VS Code에서 실행 (권장)

VS Code의 Jupyter 확장을 사용하면 별도 브라우저 없이 실행할 수 있습니다.

1. `pca_model_comparison.ipynb` 파일을 VS Code에서 엽니다.
2. 오른쪽 상단 **커널 선택** 버튼 클릭.
3. **Python 3 (ml-venv)** 선택.
   - 목록에 없다면 **"다른 커널 찾기"** → **기존 Jupyter 서버** → `D:\project\personal\machine_learning\.venv\Scripts\python.exe` 직접 지정.
4. 실행 방법:
   - **전체 실행:** `Ctrl+Shift+P` → `Jupyter: Run All Cells` (또는 상단 `▶▶ Run All`)
   - **셀 단위 실행:** 셀 클릭 후 `Shift+Enter`

---

## 5. 전체 실행 순서

노트북은 **위에서 아래로 순서대로** 실행해야 합니다. 셀 간에 변수를 공유하기 때문입니다.

| 순서 | 셀 | 의존 변수 |
|------|-----|----------|
| 1 | 공통 설정 | — |
| 2 | 섹션① 데이터 로드 | `df`, `num_cols`, `y` 생성 |
| 3 | 섹션② 산점도 | `df`, `num_cols`, `y` 필요 |
| 4 | 섹션③ 상관계수 | `corr` 생성 |
| 5 | 섹션④ 히트맵 | `corr` 필요 |
| 6 | 섹션⑤ pairplot | `df`, `num_cols` 필요 |
| 7 | 섹션⑥ PCA | `X_scaled`, `pca`, `X_pca`, `n_keep` 생성 |
| 8 | 섹션⑦ 바이플롯 | `X_pca`, `pca` 필요 |
| 9 | 섹션⑧ 피처 확정 | `feature_cols` 생성 |
| 10 | 섹션⑨ 모델 비교 | `results_raw`, `evaluate()` 생성 |
| 11 | 섹션⑩ PCA 비교 | `evaluate()`, `X_scaled`, `n_keep` 필요 |

> **Kernel → Restart & Run All** 또는 VS Code의 **Run All** 버튼이 가장 안전합니다.

---

## 6. 예상 실행 시간

| 섹션 | 소요 시간 |
|------|----------|
| ①~⑤ (EDA, 산점도, 히트맵) | 약 30초 |
| ⑤ pairplot (2,000 샘플) | 약 1~2분 |
| ⑨ 모델 5종 CV | 약 3~5분 (SVM 포함 시) |
| ⑩ PCA 모델 CV | 약 3~5분 |
| **전체** | **약 8~12분** |

SVM이 가장 느립니다. 기다리는 동안 셀 왼쪽에 `[*]`가 표시되면 실행 중입니다.

---

## 7. 자주 발생하는 문제

### 한글이 □□□ 로 깨짐

공통 설정 셀이 실행되지 않은 것입니다. 커널을 재시작하고 **Run All**로 처음부터 다시 실행합니다.

### `ModuleNotFoundError: No module named 'xgboost'`

커널이 잘못된 Python을 사용하고 있습니다. **2단계 커널 등록**을 다시 실행하고 커널을 `ml-venv`로 변경합니다.

### `FileNotFoundError: data/ai4i2020.csv`

노트북이 `ridge_regression` 디렉터리에서 실행되지 않고 있습니다.
VS Code에서는 노트북 파일이 있는 폴더를 **작업 폴더(workspace)**로 열어야 상대경로가 올바르게 동작합니다.

### pairplot이 너무 오래 걸림

섹션⑤ 코드에서 `sample(2000, ...)` 숫자를 `500`으로 줄여 빠르게 확인할 수 있습니다.
