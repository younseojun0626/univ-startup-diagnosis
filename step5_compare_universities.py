"""
[5단계] 9개 대학 상권 비교 자료 미리 계산

  앱에서 9개 지역 데이터를 한꺼번에 불러오면 무거우므로, 비교에 필요한 숫자만 미리 계산해 둔다.
  - 상권 규모: 영업 중 가게 수, 최근 1년 개업·폐업 수
  - 상권 3년 생존율 vs 지역 평균
  - 업종 그룹별(음식점 / 카페·제과 / 생활서비스) 생존율, 위험·안전 업종 Top 3
  - 같은 조건 진단: 대학가 중심에서 커피숍 33㎡ / 한식 50㎡ / 일반미용업 33㎡

사용법:  python step5_compare_universities.py
결과물:  app_data/compare.json
"""
import json
import pandas as pd
import core
from core import 엔진
from universities import 대학목록

시나리오 = [("커피숍", 33), ("한식", 50), ("일반미용업", 33)]
그룹 = {"일반음식점": "음식점", "휴게음식점": "카페·제과", "제과점": "카페·제과"}

결과 = []
reb = core.부동산원_자료()
for 대학, c in 대학목록.items():
    e = 엔진(c["코드"], c["상권구역"])
    d = e.상권_가게()
    오늘 = e.오늘
    작년 = 오늘 - pd.DateOffset(years=1)
    학습 = d[(d["개업일"] >= "2010-01-01") & (d["개업일"] <= 오늘 - pd.DateOffset(years=3))].copy()
    학습["그룹"] = 학습["대분류"].astype(str).map(그룹).fillna("생활서비스")
    업종 = (학습.groupby("세부업종", observed=True)["3년내폐업"].agg(가게수="size", 폐업률="mean")
            .query("가게수 >= 20").reset_index())
    업종["세부업종"] = 업종["세부업종"].astype(str)
    z = c["상권구역"][0]
    진단 = {}
    for 세부, 면적 in 시나리오:
        if 세부 in set(e.업종표["세부업종"]):
            진단[f"{세부} {면적}㎡"] = round(e.예측(e.변수_계산(z["위도"], z["경도"], 세부, 면적)), 4)
    rf평가 = next(r for r in e.평가 if str(r["모델"]).startswith("랜덤포레스트"))
    결과.append({
        "대학": 대학, "지역": c["지역"], "기록수": int(len(e.df)), "데이터기준일": str(e.오늘.date()),
        "영업중": int((~d["문닫음"]).sum()),
        "최근1년_개업": int((d["개업일"] > 작년).sum()),
        "최근1년_폐업": int((d["종료일"] > 작년).sum()),
        "상권_3년생존율": round(1 - 학습["3년내폐업"].mean(), 4),
        "지역_3년생존율": round(1 - e.지역평균폐업률, 4),
        "그룹별_3년생존율": {g: round(1 - v, 4) for g, v in 학습.groupby("그룹")["3년내폐업"].mean().items()},
        "위험업종": 업종.sort_values("폐업률", ascending=False).head(3).to_dict("records"),
        "안전업종": 업종.sort_values("폐업률").head(3).to_dict("records"),
        "진단": 진단,
        "모델AUC": rf평가["AUC"],
        "빈점포추정": int(len(e.빈점포_추정())),
        "진단등급": {k: e.등급(v)[0] for k, v in 진단.items()},
        "부동산원": core.상권_임대지표(대학, c["지역"], reb),
    })
    print(f"✅ {대학}: 영업중 {결과[-1]['영업중']}, 상권 생존율 {결과[-1]['상권_3년생존율']:.1%}, 진단 {진단}")

json.dump(결과, open("app_data/compare.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("✅ app_data/compare.json 저장")
