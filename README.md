# 대학가 상권 창업 생존 진단 (v0.5)

AI Business Challenge 2027 — "지도에서 자리를 찍으면, 그 자리에 차린 가게가 3년 버틸지 AI가 알려드려요."

부산대 앞 상권의 공실 문제에서 출발해, 거점 국립대 9곳 대학가의 **침체 상권을 살리는 플랫폼**으로 만든 Streamlit 웹앱.

| 메뉴 | 누구를 위해 | 내용 |
|---|---|---|
| 🏠 홈 | 모두 | 부산대 상권 공실률 문제, 사용자별 바로가기 |
| ① 상권 건강 대시보드 | 지자체·상인회·대학 | 순증감·빈 점포 지도·생존율·부동산원 공실률·임대료 추이, 9개 대학가 건강 순위 |
| ② 창업 진단 | 예비 창업자 | AI 5단계 상대 등급 + 자리 경고 배지, 위험 이유, 월세 감당 진단(손익분기·회수기간·기대손실), 대안, 10개 항목 컨설팅 리포트 |
| ③ 빈 점포 업종 추천 | 건물주·공인중개사 | 빈 점포별 오래 버틸 업종 Top 5, 피할 업종, 월세 부담 |
| ④ 데이터·모델 | 심사·검증 | EDA, 4개 모델 비교, ROC, 혼동행렬, 등급 검증, 비대칭 비용 근거 |

## 폴더 구성

| 파일 | 역할 |
|---|---|
| `app.py` | 웹앱 화면 (왼쪽 메뉴: 대학 선택 + 위 5개 메뉴, 비밀번호 `kmis`) |
| `universities.py` | 거점 국립대 9곳 설정 (지역 폴더, 상권 경계) |
| `core.py` | 계산 엔진: 변수 계산 → 예측 → 5단계 등급·자리 경고 → 위험 이유 → 대안 추천 → 빈 점포 추정 → 월세 감당 계산 |
| `app_data/reb.json` | 한국부동산원 소규모 상가 공실률·1층 임대료 (2022Q1~2026Q3, R-ONE에서 수집) |
| `app_data/<코드>/` | 앱이 쓰는 데이터(stores.parquet)와 모델(model.joblib, 5단계 등급 경계 포함) |
| `step1_extract_busan.py` | (선택) 전국 CSV에서 부산만 걸러내기 |
| `step2_build_dataset.py` | 7개 업종 합치기, 좌표 변환, 정답·변수 만들기 → `data/` |
| `step3_train_model.py` | 로지스틱 회귀·의사결정나무·랜덤포레스트·MLP 학습, 지표·ROC·혼동행렬·EDA 집계 → `model/` |
| `step4_prepare_app_data.py` | 앱용 데이터·모델을 `app_data/`로 복사 |
| `step5_compare_universities.py` | 9개 대학 비교 자료 → `app_data/compare.json` |

`app_data/`가 이미 들어 있으니 **앱만 실행할 때는 1~4단계를 다시 돌릴 필요가 없어요.**

## 내 PC에서 실행하기

1. 파이썬 **3.11 이상** 필요 (터미널에서 `python --version`으로 확인)
2. 이 폴더에서 터미널을 열고:
   ```
   py -m pip install -r requirements.txt
   py -m streamlit run app.py
   ```
   (`py`가 안 되면 `python`으로 바꿔서 실행)
3. 브라우저가 열리면 비밀번호 `kmis` 입력

## 처음부터 다시 만들기 (데이터를 새로 받았을 때)

`data_raw/<코드>/` 폴더(예: `data_raw/daegu/`, 코드는 `universities.py` 참고)에 그 지역 인허가 CSV 7개를 넣고:
```
python step2_build_dataset.py daegu
python step3_train_model.py daegu
python step4_prepare_app_data.py daegu
```
그다음 `universities.py`에서 그 대학의 `상권구역`을 채우고 `python step5_compare_universities.py`를 실행하면 앱 메뉴와 비교 페이지에 나타납니다.

## 배포 (Streamlit Community Cloud)

1. 이 폴더를 GitHub 저장소에 올림 (`data/`, `data_raw/`는 올리지 않아도 됨 — `.gitignore` 참고)
2. share.streamlit.io → New app → 저장소와 `app.py` 선택, Python 3.11 이상 선택
3. Advanced settings → Secrets 에 `password = "kmis"` 입력 (안 넣어도 기본값 kmis)
