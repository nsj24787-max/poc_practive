<!-- 캐글에서 데이터를 받는 법을 처음 쓰는 사람을 위해 단계별로 안내하는 문서 -->

# 캐글 데이터 다운로드 가이드 — 처음 받아 보는 사람을 위해

캐글(Kaggle)은 전 세계 데이터 과학자들이 모이는 플랫폼으로, 수만 개의 공개 데이터셋을 무료로 제공한다. 단, 다운로드하려면 **무료 계정 가입이 필요**하다. 이 문서는 캐글을 처음 써 보는 사람이 Telco Customer Churn 데이터를 직접 받아 보는 과정을 단계별로 설명한다.

---

## 1. 한 줄 요약

> **캐글은 무료 데이터셋 저장소다. 가입(무료) → 검색 → Download 버튼 클릭이면 끝.**

---

## 2. 방법 A — 웹 브라우저 (추천, 초보자용)

명령줄을 전혀 몰라도 된다. 브라우저만 있으면 된다.

### 2-1. 캐글 계정 만들기

1. 브라우저에서 <https://www.kaggle.com> 으로 접속한다.
2. 우상단 **Register** 버튼을 클릭한다. 구글 계정으로 바로 가입할 수 있다.
3. 가입 후 도착한 **이메일 인증 메일**을 열고 인증 링크를 클릭한다. 인증을 완료하지 않으면 Download 버튼이 보이지 않는다.

### 2-2. 데이터셋 찾기

4. 로그인된 상태에서 상단 검색창에 `Telco Customer Churn` 을 입력하고 검색한다.
5. 결과 목록에서 **BlastChar** 가 올린 *Telco Customer Churn* 데이터셋을 클릭한다.
   - 직접 링크로 바로 이동해도 된다. <https://www.kaggle.com/datasets/blastchar/telco-customer-churn>

### 2-3. 다운로드하기

6. 데이터셋 페이지 우측에 있는 **Download** 버튼을 클릭한다. `archive.zip` 파일이 받아진다.

> 팁. Download 버튼이 보이지 않으면 로그인 여부와 이메일 인증 완료 여부를 먼저 확인한다.

### 2-4. 압축 풀고 파일 제자리 놓기

7. 받은 `archive.zip` 을 압축 해제한다. 안에 `WA_Fn-UseC_-Telco-Customer-Churn.csv` 파일이 들어 있다.
8. 그 파일을 이 저장소의 `xgboost/data/` 폴더로 옮긴다.
9. 파일 이름을 `telco_churn.csv` 로 변경한다. (원본 이름에 공백과 대시가 많아서 코드에서 읽기 불편하다.)
10. 노트북에서 아래 코드로 바로 읽힌다.

```python
import pandas as pd
df = pd.read_csv('data/telco_churn.csv')
df.head()
```

> 참고. 위 경로는 노트북이 `xgboost/` 폴더 안에서 실행된다는 전제다. 노트북 파일(`*.ipynb`)과 `data/` 폴더가 모두 `xgboost/` 안에 나란히 있어서, 노트북 위치 기준으로는 `data/telco_churn.csv` 가 맞다. 만약 저장소 루트에서 실행하면 `FileNotFoundError` 가 뜰 수 있으니, 그럴 때는 Jupyter Lab 왼쪽 파일 탐색기에서 `xgboost/` 폴더로 이동한 뒤 노트북을 열면 된다.

---

## 3. 방법 B — Kaggle API (참고, 명령줄 익숙해진 뒤)

터미널 사용이 어느 정도 익숙해진 다음에 시도하는 방법이다. 처음이라면 방법 A로 충분하다.

### 3-1. 설치 및 인증

1. 터미널(또는 명령 프롬프트)에서 kaggle 패키지를 설치한다.

```bash
pip install kaggle
```

2. 캐글 사이트 우상단 프로필 아이콘 → **Settings** → **API** 섹션 → **Create New Token** 을 클릭한다. `kaggle.json` 파일이 자동으로 다운로드된다.

3. 다운로드된 `kaggle.json` 을 아래 경로에 놓는다.

```
C:\Users\<사용자이름>\.kaggle\kaggle.json
```

### 3-2. 다운로드 실행

4. 터미널에서 아래 명령어를 실행한다.

```bash
kaggle datasets download -d blastchar/telco-customer-churn
```

`telco-customer-churn.zip` 이 현재 디렉터리에 받아진다.

5. 압축을 풀고 CSV 파일을 `xgboost/data/telco_churn.csv` 위치로 이동·개명한다. 이후 단계는 방법 A의 10번과 동일하다.

---

## 4. 자주 막히는 곳

| 증상 | 원인 및 해결 |
|---|---|
| Download 버튼이 안 보인다 | 로그인이 안 된 상태이거나 이메일 인증을 완료하지 않은 것이다. 메일함을 확인한다. |
| `kaggle` 명령어를 찾을 수 없다 | `pip install kaggle` 을 먼저 실행한다. 가상환경을 쓰고 있다면 활성화 여부를 확인한다. |
| `401 Unauthorized` 오류가 뜬다 | `kaggle.json` 경로가 틀렸거나 파일이 없는 것이다. `C:\Users\<사용자이름>\.kaggle\` 폴더에 있는지 확인한다. |
| 압축 해제 후 CSV 파일 이름이 이상하다 | 원본 파일명은 `WA_Fn-UseC_-Telco-Customer-Churn.csv` 처럼 공백·대시가 많다. 반드시 `telco_churn.csv` 로 이름을 바꿔야 노트북 코드가 정상 동작한다. |
| `.csv` 확장자가 안 보인다 | Windows 탐색기에서 "파일 이름 확장명 표시" 옵션을 켠다. |

---

## 5. 사실 지금 당장 받지 않아도 된다

> 이 저장소에는 **검증용으로 동일한 데이터(`xgboost/data/telco_churn.csv`)가 이미 포함**되어 있어, 직접 받지 않아도 노트북이 바로 돌아간다. 위 절차는 "캐글에서 직접 받는 법"을 한 번 익혀 두기 위한 연습이다. 다른 데이터셋을 쓸 때도 같은 흐름으로 받으면 된다.

---

## 관련 문서

- [Telco 데이터셋 안내](telco-churn-dataset-guide.md) — Telco Churn 데이터가 어떤 데이터인지 설명
