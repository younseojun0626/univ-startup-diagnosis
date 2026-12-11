"""
앱의 계산 엔진 (화면과 분리해 두면 테스트·설명이 쉽다)

  - 변수_계산(): 지도에서 고른 위치 + 업종 + 면적 → 모델에 넣을 값 계산 (오늘 기준)
  - 예측(): 3년 내 폐업 확률 (랜덤포레스트)
  - 위험_이유(): 각 요인을 '부산 같은 업종의 보통 값'으로 바꿔 보고 확률이 얼마나 변하는지 비교
  - 대안_업종(), 대안_입지(): 후보를 전부 넣어 예측하고 순위 매기기
"""
import numpy as np
import pandas as pd
import joblib
from sklearn.neighbors import BallTree

지구반지름_M = 6_371_000
안전기준, 위험기준 = 0.205, 0.35          # 폐업확률 기준 (A안 비용 기준 / 사용자와 합의한 3단계)

# 대학별 상권 경계는 universities.py 에서 관리

숫자변수 = ["면적", "동종_300m", "같은대분류_300m", "전체가게_300m",
            "최근1년_동종폐업_300m", "같은자리_이전폐업수", "같은자리_3년내폐업수",
            "대형상가", "개업연도", "개업월"]
범주변수 = ["대분류", "세부업종", "구"]


음식계열 = {"일반음식점", "휴게음식점", "제과점"}
# 일반 점포로 들어오는 업종이 아닌 것 (백화점 식품코너·푸드트럭·편의점 조리코너) → 업종 추천에서 제외
추천제외 = {"백화점", "푸드트럭", "편의점"}


def 업종_계열(대분류):
    """대안 업종 추천 범위: 음식 계열(음식점·카페·제과점) / 생활서비스 계열(미용실·노래방·PC방·헬스장)"""
    return "음식" if 대분류 in 음식계열 else "생활서비스"


def 거리_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 지구반지름_M * np.arcsin(np.sqrt(a))


class 엔진:
    def __init__(self, 지역, 상권구역, base="app_data"):
        self.지역, self.상권구역 = 지역, 상권구역 or []
        self.df = pd.read_parquet(f"{base}/{지역}/stores.parquet")
        m = joblib.load(f"{base}/{지역}/model.joblib")
        self.rf, self.작은나무, self.설정 = m["rf"], m["small_tree"], m["설정"]
        self.기준 = m["기준"]
        self.평가, self.평가수, self.나무깊이 = m.get("평가", []), m.get("평가수", 0), m.get("나무깊이")
        self.학습수, self.ROC, self.EDA = m.get("학습수", 0), m.get("ROC", {}), m.get("EDA", {})
        self.면적빈칸, self.나무규칙 = m.get("면적빈칸", 0), m.get("나무규칙", "")
        self.등급경계, self.등급표, self.분위표 = m.get("등급경계"), m.get("등급표", []), np.array(m.get("분위표", []))
        self.오늘 = self.df["종료일"].max().normalize()

        d = self.df
        self.좌표 = np.radians(d[["위도", "경도"]].values)
        self.tree = BallTree(self.좌표, metric="haversine")
        self.개업 = d["개업일"].values.astype("datetime64[D]").astype(np.int64)
        종료 = d["종료일"].values.astype("datetime64[D]")
        self.닫음 = ~np.isnat(종료)
        self.종료 = np.where(self.닫음, 종료.astype(np.int64), np.iinfo(np.int64).max)
        self.영업기간 = np.where(self.닫음, self.종료 - self.개업, 10 ** 9)
        self.세부 = d["세부업종"].astype(str).values
        self.대분 = d["대분류"].astype(str).values
        self.구 = d["구"].astype(str).values

        # 세부업종 → 대분류 매핑, 학습 데이터 기준 '보통 값'(중앙값)
        학습 = d[(d["개업일"] >= "2010-01-01") & (d["개업일"] <= self.오늘 - pd.DateOffset(years=3))]
        self.업종표 = (학습.groupby("세부업종", observed=True)
                       .agg(대분류=("대분류", "first"), 가게수=("면적", "size"),
                            폐업률=("3년내폐업", "mean"), 면적중앙=("면적", "median"))
                       .query("가게수 >= 100").reset_index())
        self.업종표["세부업종"] = self.업종표["세부업종"].astype(str)
        self.업종표["대분류"] = self.업종표["대분류"].astype(str)
        self.지역평균폐업률 = float(학습["3년내폐업"].mean())

    # ------------------------------------------------------------------
    def 상권_안인가(self, lat, lon):
        return any(거리_m(lat, lon, z["위도"], z["경도"]) <= z["반경"] for z in self.상권구역)

    def 구역_이름(self, lat, lon):
        for z in self.상권구역:
            if 거리_m(lat, lon, z["위도"], z["경도"]) <= z["반경"]:
                return z["이름"]
        return None

    def 변수_계산(self, lat, lon, 세부업종, 면적):
        """지금 이 자리에 가게를 연다고 가정하고 모델 입력값을 만든다"""
        대분류 = self.업종표.set_index("세부업종").loc[세부업종, "대분류"]
        t = np.datetime64(self.오늘.date(), "D").astype(np.int64)
        p = np.radians([[lat, lon]])

        nb = self.tree.query_radius(p, r=300 / 지구반지름_M)[0]
        영업중 = (self.개업[nb] <= t) & (self.종료[nb] > t)
        같은세부 = self.세부[nb] == 세부업종
        구 = pd.Series(self.구[nb]).mode().iloc[0] if len(nb) else ""

        nb10 = self.tree.query_radius(p, r=10 / 지구반지름_M)[0]
        닫힘10 = self.닫음[nb10] & (self.종료[nb10] <= t)

        return {
            "면적": float(면적),
            "동종_300m": int(np.sum(영업중 & 같은세부)),
            "같은대분류_300m": int(np.sum(영업중 & (self.대분[nb] == 대분류))),
            "전체가게_300m": int(np.sum(영업중)),
            "최근1년_동종폐업_300m": int(np.sum(같은세부 & (self.종료[nb] <= t) & (self.종료[nb] > t - 365))),
            "같은자리_이전폐업수": int(닫힘10.sum()),
            "같은자리_3년내폐업수": int((닫힘10 & (self.영업기간[nb10] <= 1095)).sum()),
            "대형상가": float((self.개업[nb10] <= t).sum() >= 30),
            "개업연도": int(self.오늘.year),
            "개업월": int(self.오늘.month),
            "대분류": 대분류, "세부업종": 세부업종, "구": 구,
        }

    def _입력표(self, rows):
        X = pd.DataFrame(rows)[숫자변수 + 범주변수]
        X = pd.get_dummies(X, columns=범주변수, dtype=int)
        return X.reindex(columns=self.설정["컬럼"], fill_value=0)

    def 예측(self, 변수들):
        """폐업확률 리스트 (변수 dict 하나 또는 여러 개)"""
        if isinstance(변수들, dict):
            return float(self.rf.predict_proba(self._입력표([변수들]))[0, 1])
        return self.rf.predict_proba(self._입력표(변수들))[:, 1]

    등급이름 = ["매우 안전", "안전", "보통", "위험", "매우 위험"]
    등급색 = ["#0aac23", "#5fbf5a", "#8c8c8c", "#fb8c15", "#dc3c3d"]
    등급아이콘 = ["🟢", "🟢", "⚪", "🟠", "🔴"]

    def 등급(self, p):
        """5단계 상대 등급: 같은 지역 평가용 가게들의 예측 확률을 5등분한 기준으로 판정"""
        i = int(np.digitize(p, self.등급경계))
        return self.등급이름[i], self.등급색[i]

    def 등급번호(self, p):
        return int(np.digitize(p, self.등급경계))

    def 위험_상위(self, p):
        """이 확률이 지역 가게들 중 위험 상위 몇 %인지 (작을수록 위험)"""
        if len(self.분위표) == 0:
            return None
        아래 = np.searchsorted(self.분위표, p) - 1          # 분위표는 0~100% 분위수
        return max(1, 100 - int(np.clip(아래, 0, 100)))

    # ------------------------------------------------------------------
    def 업종_보통값(self, 세부업종):
        """부산에서 지금 영업 중인 같은 업종 가게 400곳의 주변 환경 중앙값 = '보통 가게'"""
        if not hasattr(self, "_보통캐시"):
            self._보통캐시 = {}
        if 세부업종 not in self._보통캐시:
            d = self.df
            표본 = d[(d["세부업종"] == 세부업종) & (~d["문닫음"])]
            표본 = 표본.sample(min(len(표본), 400), random_state=0)
            값 = pd.DataFrame([self.변수_계산(r.위도, r.경도, 세부업종, 30) for r in 표본.itertuples()])
            self._보통캐시[세부업종] = 값.median(numeric_only=True)
        return self._보통캐시[세부업종]

    def 위험_이유(self, v):
        """요인별로 '부산의 보통 가게라면?'으로 바꿔 예측을 다시 해 보고, 차이를 그 요인의 영향으로 본다"""
        기준 = self.업종표.set_index("세부업종").loc[v["세부업종"]]
        중앙 = self.업종_보통값(v["세부업종"])

        요인 = {
            "가게 규모(면적)": {"면적": float(기준["면적중앙"])},
            "주변 경쟁 가게 수": {"동종_300m": 중앙["동종_300m"], "같은대분류_300m": 중앙["같은대분류_300m"]},
            "주변 상권 규모": {"전체가게_300m": 중앙["전체가게_300m"]},
            "최근 1년 주변 같은 업종 폐업": {"최근1년_동종폐업_300m": 중앙["최근1년_동종폐업_300m"]},
            "이 자리의 과거 폐업 이력": {"같은자리_이전폐업수": 중앙["같은자리_이전폐업수"],
                                    "같은자리_3년내폐업수": 중앙["같은자리_3년내폐업수"],
                                    "대형상가": 0.0},
        }
        p0 = self.예측(v)
        결과 = []
        for 이름, 바꿀값 in 요인.items():
            v2 = {**v, **바꿀값}
            영향 = p0 - self.예측(v2)          # +면 이 요인이 위험을 올리고 있음
            결과.append({"요인": 이름, "영향": 영향,
                        "내 값": {k: v[k] for k in 바꿀값}, "보통 값": 바꿀값})
        return sorted(결과, key=lambda r: -abs(r["영향"])), 중앙

    # ------------------------------------------------------------------
    def 면적_시뮬레이션(self, v, 면적들):
        return self.예측([{**v, "면적": a} for a in 면적들])

    def 대안_업종(self, lat, lon, 면적, 기준업종=None, 후보=None, top=3):
        """같은 자리에 다른 업종을 넣어 보고 폐업확률이 낮은 순으로 정렬
        - 업종 계열(음식 / 생활서비스)이 같은 업종끼리만 추천 (카페 창업자에게 미용실 추천 방지)
        - 내 면적이 그 업종의 보통 면적(중앙값)의 0.5~2배 안에 드는 업종만 (33㎡에 헬스장 추천 방지)"""
        표 = self.업종표
        if 후보 is None:
            맞음 = (면적 >= 표["면적중앙"] * 0.5) & (면적 <= 표["면적중앙"] * 2)
            if 기준업종 is not None:
                계열 = 업종_계열(표.set_index("세부업종").loc[기준업종, "대분류"])
                맞음 &= 표["대분류"].map(업종_계열) == 계열
            후보 = 표.loc[맞음 & ~표["세부업종"].str.startswith("기타") & ~표["세부업종"].isin(추천제외), "세부업종"].tolist()
        vs = [self.변수_계산(lat, lon, s, 면적) for s in 후보]
        ps = self.예측(vs)
        표 = pd.DataFrame({"세부업종": 후보, "폐업확률": ps,
                          "대분류": [v["대분류"] for v in vs],
                          "주변 동종(300m)": [v["동종_300m"] for v in vs]})
        return 표.sort_values("폐업확률").reset_index(drop=True)

    def 후보_자리(self, n=400):
        """상권 안에서 실제로 가게가 있었던 자리(좌표)를 후보로 쓴다"""
        d = self.df
        안 = np.array([self.상권_안인가(a, b) for a, b in zip(d["위도"], d["경도"])])
        자리 = (d[안].assign(위=d["위도"].round(4), 경=d["경도"].round(4))
                .groupby(["위", "경"]).agg(위도=("위도", "mean"), 경도=("경도", "mean"),
                                          주소=("도로명주소", lambda s: s.dropna().iloc[0] if s.notna().any() else ""),
                                          기록수=("위도", "size"))
                .reset_index(drop=True))
        return 자리.sort_values("기록수", ascending=False).head(n).reset_index(drop=True)

    def 대안_입지(self, 세부업종, 면적, 자리표, top=3):
        vs = [self.변수_계산(r.위도, r.경도, 세부업종, 면적) for r in 자리표.itertuples()]
        표 = 자리표.copy()
        표["폐업확률"] = self.예측(vs)
        표["주변 동종(300m)"] = [v["동종_300m"] for v in vs]
        표["같은자리 이전폐업"] = [v["같은자리_이전폐업수"] for v in vs]
        return 표.sort_values("폐업확률").reset_index(drop=True)

    # ------------------------------------------------------------------
    def 자리_이력(self, lat, lon, 반경=10):
        """이 자리(반경 10m)를 거쳐 간 가게들 — 컨설팅 문장 재료"""
        nb = self.tree.query_radius(np.radians([[lat, lon]]), r=반경 / 지구반지름_M)[0]
        d = self.df.iloc[nb][["사업장명", "세부업종", "개업일", "종료일", "상태", "영업일수"]].copy()
        d["세부업종"] = d["세부업종"].astype(str)
        d["상태"] = d["상태"].astype(str)
        d["영업기간(년)"] = (d["영업일수"] / 365).round(1)
        return d.sort_values("개업일", ascending=False).drop(columns="영업일수")

    def 주변_가게(self, lat, lon, 반경=300, 세부업종=None):
        """반경 안의 가게 목록 (지금 영업 중 + 최근 1년 안에 문 닫은 곳), 거리 포함"""
        t = np.datetime64(self.오늘.date(), "D").astype(np.int64)
        nb = self.tree.query_radius(np.radians([[lat, lon]]), r=반경 / 지구반지름_M)[0]
        영업 = (self.개업[nb] <= t) & (self.종료[nb] > t)
        최근폐업 = self.닫음[nb] & (self.종료[nb] <= t) & (self.종료[nb] > t - 365)
        keep = nb[영업 | 최근폐업]
        d = self.df.iloc[keep][["사업장명", "대분류", "세부업종", "개업일", "종료일", "면적", "위도", "경도"]].copy()
        d["대분류"], d["세부업종"] = d["대분류"].astype(str), d["세부업종"].astype(str)
        d["상태"] = np.where(d["종료일"].isna(), "영업 중", "최근 1년 폐업")
        d["거리(m)"] = 거리_m(lat, lon, d["위도"].values, d["경도"].values).round(0)
        if 세부업종:
            d = d[d["세부업종"] == 세부업종]
        return d.sort_values("거리(m)").reset_index(drop=True)

    def 자리_경고(self, lat, lon, 세부업종, 대분류):
        """같은 자리(10m)에서 같은 업종이 문 닫은 기록 → 등급과 별개로 보여줄 경고 배지 목록"""
        t = np.datetime64(self.오늘.date(), "D").astype(np.int64)
        nb = self.tree.query_radius(np.radians([[lat, lon]]), r=10 / 지구반지름_M)[0]
        닫힘 = self.닫음[nb] & (self.종료[nb] <= t)
        같은세부 = 닫힘 & (self.세부[nb] == 세부업종)
        같은대분 = 닫힘 & (self.대분[nb] == 대분류) & ~(self.세부[nb] == 세부업종)
        단명 = self.영업기간[nb] <= 1095
        배지 = []
        n, m = int(같은세부.sum()), int((같은세부 & 단명).sum())
        if n >= 3:
            배지.append(("위험", f"이 자리에서 {세부업종} 가게가 {n}번 문을 닫았어요 (그중 {m}곳은 3년을 못 버팀). "
                               "같은 업종이 3번 이상 망한 자리는 실제 3년 내 폐업률이 크게 높아져요."))
        elif n >= 1:
            배지.append(("주의", f"이 자리에서 {세부업종} 가게가 {n}번 문을 닫았어요 (그중 {m}곳은 3년을 못 버팀)."))
        k = int(같은대분.sum())
        if k >= 2:
            배지.append(("주의", f"같은 계열({대분류}) 다른 업종도 이 자리에서 {k}번 문을 닫았어요."))
        전체 = int(닫힘.sum())
        if 전체 >= 5 and (self.개업[nb] <= t).sum() < 30:
            배지.append(("주의", f"이 자리는 지금까지 주인이 {전체}번 바뀐 자리예요."))
        return 배지

    def 빈점포_추정(self, 최근개월=24, 상권만=True):
        """최근 N개월 안에 문을 닫았는데, 같은 자리(10m)에 지금 영업 중인 가게가 없는 곳 = 빈 점포 후보
        (인허가가 필요 없는 업종(옷가게 등)이 들어온 자리는 빈 것처럼 보일 수 있어 '추정'이다)"""
        d = self.df
        t = np.datetime64(self.오늘.date(), "D").astype(np.int64)
        시작 = t - int(최근개월 * 30.4)
        후보 = np.where(self.닫음 & (self.종료 > 시작) & (self.종료 <= t))[0]
        if 상권만:
            후보 = np.array([i for i in 후보 if self.상권_안인가(d["위도"].iat[i], d["경도"].iat[i])], dtype=int)
        if len(후보) == 0:
            return pd.DataFrame()
        이웃 = self.tree.query_radius(self.좌표[후보], r=10 / 지구반지름_M)
        행 = []
        for i, nb in zip(후보, 이웃):
            영업중 = (self.개업[nb] <= t) & (self.종료[nb] > t)
            if 영업중.any() or (self.개업[nb] <= t).sum() >= 30:     # 지금 가게가 있거나 대형 상가면 제외
                continue
            닫힌것 = nb[self.닫음[nb] & (self.종료[nb] <= t)]
            행.append({"idx": i, "위도": d["위도"].iat[i], "경도": d["경도"].iat[i],
                      "마지막 가게": d["사업장명"].iat[i], "마지막 업종": str(d["세부업종"].iat[i]),
                      "대분류": str(d["대분류"].iat[i]), "면적": d["면적"].iat[i],
                      "폐업일": d["종료일"].iat[i].date(), "비어 있은 개월": int((t - self.종료[i]) / 30.4),
                      "이 자리 폐업 횟수": int(len(닫힌것)),
                      "주소": d["도로명주소"].iat[i] if isinstance(d["도로명주소"].iat[i], str) else d["지번주소"].iat[i]})
        표 = pd.DataFrame(행)
        if 표.empty:
            return 표
        # 같은 자리(10m)에 후보가 여러 개면 가장 최근에 닫은 것 하나만
        표 = 표.sort_values("폐업일", ascending=False).reset_index(drop=True)
        남김 = []
        for j in range(len(표)):
            a, b = 표.at[j, "위도"], 표.at[j, "경도"]
            if all(거리_m(a, b, 표.at[k, "위도"], 표.at[k, "경도"]) > 10 for k in 남김):
                남김.append(j)
        return 표.loc[남김].drop(columns=["idx"]).reset_index(drop=True)

    def 상권_가게(self):
        d = self.df
        안 = np.array([self.상권_안인가(a, b) for a, b in zip(d["위도"], d["경도"])])
        return d[안].copy()


# =====================================================================
# 월세 감당 진단 (머신러닝이 아닌 손익 계산) + 부동산원 상권 임대료·공실률
# =====================================================================
import json as _json

# 업종별 매출 대비 원가(재료비 등) 비율 — 앱 화면에서 사용자가 직접 고칠 수 있는 '예시 기본값'
원가율_기본 = {"일반음식점": 0.35, "휴게음식점": 0.30, "제과점": 0.35, "미용실": 0.15,
             "노래방": 0.10, "PC방": 0.25, "헬스장": 0.10}
창업비용_평균 = 8300      # 만 원 (중기부 소상공인실태조사 2024)
폐업비용_평균 = 1386      # 만 원 (중기중앙회 폐업 소상공인 실태조사 2026)


def 부동산원_자료(path="app_data/reb.json"):
    try:
        with open(path, encoding="utf-8") as f:
            return _json.load(f)
    except FileNotFoundError:
        return None


def 상권_임대지표(대학, 지역, reb):
    """대학 상권이 부동산원 조사 대상이면 그 상권 값, 아니면 지역 → 전국 값을 쓴다"""
    if reb is None:
        return None
    if 대학 in reb["대학상권"]:
        이름, 범위 = reb["대학상권"][대학]["상권"], "상권"
    elif 지역 in reb["임대료"]:
        이름, 범위 = 지역, "지역"
    else:
        이름, 범위 = "전국", "전국"
    임대 = reb["임대료"][이름]
    공실 = reb["공실률"][이름]
    최근 = list(임대)[-1]
    return {"이름": 이름, "범위": 범위, "분기": 최근,
            "임대료_천원㎡": 임대[최근], "공실률": 공실[최근]}


def 월세_진단(월세, 관리비, 인건비, 기타고정비, 원가율, 예상매출=None,
           초기투자=창업비용_평균, 폐업확률=None, 영업일=26):
    """금액 단위: 만 원 / 월. 원가율: 0~1"""
    고정비 = 월세 + 관리비 + 인건비 + 기타고정비
    공헌이익률 = max(1e-6, 1 - 원가율)              # 매출 1원에서 원가를 빼고 남는 비율
    손익분기 = 고정비 / 공헌이익률
    결과 = {"월고정비": 고정비, "손익분기_월매출": 손익분기, "손익분기_일매출": 손익분기 / 영업일,
           "월세비중_손익분기": 월세 / 손익분기 if 손익분기 else None}
    if 예상매출:
        이익 = 예상매출 * 공헌이익률 - 고정비
        결과.update({"예상_월이익": 이익, "안전마진": (예상매출 - 손익분기) / 예상매출,
                   "월세_매출비중": 월세 / 예상매출,
                   "회수개월": (초기투자 / 이익) if 이익 > 0 else None})
    if 폐업확률 is not None:
        결과["기대손실"] = 폐업확률 * (초기투자 + 폐업비용_평균)
    return 결과
