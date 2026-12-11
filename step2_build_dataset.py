"""
[2단계] 학습용 데이터 표 만들기

하는 일
  1) 7개 업종 인허가 파일을 하나의 표로 합친다 (컬럼 이름 통일)
  2) 좌표(EPSG:5174)를 위도·경도로 바꾼다
  3) 정답(타깃) 만들기: 개업 후 3년(1,095일) 안에 문을 닫았으면 1, 아니면 0
  4) 개업 '당시' 반경 300m 안에 영업 중이던 경쟁 가게 수를 계산한다

결정 사항 (사용자와 합의)
  - 폐업 기준: 3년 안에 폐업
  - 학습 기간: 2010-01-01 ~ (데이터 기준일 - 3년) 사이 개업
  - '취소/말소/만료/정지/중지' = 폐업으로 처리 (취소일을 폐업일로 사용)
  - 업종은 세부 업태별로 나눔 (커피숍, 한식, 일반미용업 ...)
  - 경쟁점 수는 개업 당시 기준

사용법:  python step2_build_dataset.py busan     (지역 코드 = data_raw 안의 폴더 이름)
결과물:  data/<지역>/stores_all.csv  (지역 전체 가게, 앱 지도·컨설팅용)
         data/<지역>/train.csv       (모델 학습용)
"""

import os
import sys
import glob
import numpy as np
import pandas as pd
from pyproj import Transformer
from sklearn.neighbors import BallTree

지역 = sys.argv[1] if len(sys.argv) > 1 else "busan"     # 예: python step2_build_dataset.py daegu (universities.py의 코드)
RAW_DIR = os.path.join("data_raw", 지역)
OUT_DIR = os.path.join("data", 지역)
RADIUS_M = 300          # 경쟁점을 세는 반경 (미터)
지구반지름_M = 6_371_000

# 파일 이름(또는 업태 컬럼)으로 대분류를 알아낸다
def 대분류_판정(df, 파일명):
    if "문화체육업종명" in df.columns:
        v = df["문화체육업종명"].dropna().iloc[0]
        return {"노래연습장업": "노래방", "인터넷컴퓨터게임시설제공업": "PC방",
                "체력단련장업": "헬스장"}.get(v, v)
    업태 = df["업태구분명"].dropna()
    if (업태 == "제과점영업").mean() > 0.5:
        return "제과점"
    if 업태.str.contains("미용").mean() > 0.5:
        return "미용실"
    if 업태.isin(["커피숍", "다방", "편의점", "패스트푸드"]).mean() > 0.2:
        return "휴게음식점"
    return "일반음식점"


def 파일_읽기(경로):
    df = pd.read_csv(경로, encoding="cp949", dtype=str,
                     encoding_errors="replace", low_memory=False)
    대분류 = 대분류_판정(df, os.path.basename(경로))

    # 세부업종: 업태가 여러 개인 업종은 업태 그대로, 아니면 대분류 이름
    if 대분류 in ["일반음식점", "휴게음식점", "미용실"]:
        세부 = df["업태구분명"].fillna("기타").str.strip()
        # '기타'가 여러 대분류에 겹치지 않도록 이름을 구분 (예: 기타(미용실))
        세부 = 세부.where(세부 != "기타", f"기타({대분류})")
    else:
        세부 = pd.Series(대분류, index=df.index)

    면적컬럼 = "소재지면적" if "소재지면적" in df.columns else "시설면적"
    종료일 = df["폐업일자"]
    if "인허가취소일자" in df.columns:
        종료일 = 종료일.fillna(df["인허가취소일자"])

    out = pd.DataFrame({
        "관리번호": df["관리번호"],
        "대분류": 대분류,
        "세부업종": 세부,
        "사업장명": df["사업장명"],
        "상태": df["영업상태명"],
        "개업일": pd.to_datetime(df["인허가일자"], errors="coerce"),
        "종료일": pd.to_datetime(종료일, errors="coerce"),
        "면적": pd.to_numeric(df[면적컬럼], errors="coerce"),
        "x": pd.to_numeric(df["좌표정보(X)"], errors="coerce"),
        "y": pd.to_numeric(df["좌표정보(Y)"], errors="coerce"),
        "지번주소": df["지번주소"],
        "도로명주소": df["도로명주소"],
    })
    print(f"  {os.path.basename(경로)[:40]:40s} → {대분류} ({len(out):,}행)")
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # ---------- 1) 합치기 ----------
    print("① 파일 합치기")
    파일들 = [f for f in glob.glob(os.path.join(RAW_DIR, "*.csv")) if "상가" not in f]
    df = pd.concat([파일_읽기(f) for f in 파일들], ignore_index=True)

    # ---------- 정리 ----------
    df = df[df["상태"] != "제외/삭제/전출"]                 # 행정상 정리된 기록은 제외
    df["문닫음"] = df["상태"].isin(["폐업", "취소/말소/만료/정지/중지"])
    df = df[~(df["문닫음"] & df["종료일"].isna())]          # 닫았는데 날짜 없는 기록 제외
    df.loc[~df["문닫음"], "종료일"] = pd.NaT                # 영업·휴업 중이면 종료일 없음
    df = df[df["개업일"].notna()]
    # 오늘 이후 날짜는 입력 오류로 보고 제외 (예: 폐업일이 미래로 적힌 기록)
    오늘 = pd.Timestamp.today().normalize()
    미래 = (df["개업일"] > 오늘) | (df["종료일"] > 오늘)
    if 미래.any():
        print(f"  날짜가 미래로 적힌 기록 {미래.sum():,}건 제외")
    df = df[~미래]
    df.loc[df["면적"] <= 0, "면적"] = np.nan                 # 면적 0은 '모름'으로

    # 주소에서 구·동 뽑기 (예: 부산광역시 금정구 장전동 ...)
    주소 = df["지번주소"].fillna(df["도로명주소"]).fillna("")
    토큰 = 주소.str.split()
    df["구"] = 토큰.str[1]
    df["동"] = df["지번주소"].fillna("").str.split().str[2]

    # ---------- 2) 좌표 변환 ----------
    print("② 좌표 변환 (EPSG:5174 → 위도·경도)")
    t = Transformer.from_crs("EPSG:5174", "EPSG:4326", always_xy=True)
    df = df[df["x"].notna() & df["y"].notna()].copy()
    df["경도"], df["위도"] = t.transform(df["x"].values, df["y"].values)
    # 좌표가 엉뚱한 곳에 찍힌 기록 제외: 한국 밖이거나, 지역 중심(중앙값)에서 250km 넘게 떨어진 곳
    # (강원·전남처럼 넓은 도도 다 들어오도록 250km)
    한국 = df["위도"].between(33, 39) & df["경도"].between(124, 132)
    중심위, 중심경 = df.loc[한국, "위도"].median(), df.loc[한국, "경도"].median()
    멀리 = np.hypot((df["위도"] - 중심위) * 111, (df["경도"] - 중심경) * 91) > 250
    정상 = 한국 & ~멀리
    print(f"  좌표가 지역 밖으로 찍힌 기록 {(~정상).sum():,}건 제외")
    df = df[정상].drop(columns=["x", "y"]).reset_index(drop=True)

    기준일 = df["종료일"].max().normalize()
    print(f"  데이터 기준일: {기준일.date()}")

    # ---------- 4) 개업 당시 반경 300m 경쟁점 수 ----------
    print(f"③ 개업 당시 반경 {RADIUS_M}m 경쟁점 수 계산 (시간이 조금 걸려요)")
    좌표 = np.radians(df[["위도", "경도"]].values)
    tree = BallTree(좌표, metric="haversine")

    개업 = df["개업일"].values.astype("datetime64[D]").astype(np.int64)
    종료 = df["종료일"].values.astype("datetime64[D]")
    종료 = np.where(np.isnat(종료), np.iinfo(np.int64).max,
                    종료.astype(np.int64))
    세부 = df["세부업종"].astype("category").cat.codes.values
    대분 = df["대분류"].astype("category").cat.codes.values

    # 학습에 쓸 가게 + (앱에서 쓸) 현재 영업 중인 가게만 계산하면 충분
    학습끝 = 기준일 - pd.DateOffset(years=3)
    대상 = np.where(((df["개업일"] >= "2010-01-01") & (df["개업일"] <= 학습끝)) |
                    (~df["문닫음"]))[0]

    n = len(df)
    동종 = np.full(n, np.nan); 같은대분류 = np.full(n, np.nan)
    전체 = np.full(n, np.nan); 최근폐업동종 = np.full(n, np.nan)
    r = RADIUS_M / 지구반지름_M
    for s in range(0, len(대상), 5000):
        묶음 = 대상[s:s + 5000]
        이웃들 = tree.query_radius(좌표[묶음], r=r)
        for i, nb in zip(묶음, 이웃들):
            nb = nb[nb != i]
            t0 = 개업[i]
            영업중 = (개업[nb] <= t0) & (종료[nb] > t0)
            동종[i] = np.sum(영업중 & (세부[nb] == 세부[i]))
            같은대분류[i] = np.sum(영업중 & (대분[nb] == 대분[i]))
            전체[i] = np.sum(영업중)
            # 개업 직전 1년 동안 주변에서 문 닫은 같은 업종 수 (상권 분위기)
            최근폐업동종[i] = np.sum((세부[nb] == 세부[i]) &
                                     (종료[nb] <= t0) & (종료[nb] > t0 - 365))
        print(f"  ... {min(s + 5000, len(대상)):,} / {len(대상):,}", end="\r")
    df["동종_300m"] = 동종
    df["같은대분류_300m"] = 같은대분류
    df["전체가게_300m"] = 전체
    df["최근1년_동종폐업_300m"] = 최근폐업동종
    print()

    # ---------- 같은 자리(반경 10m) 이력: "이 자리에서 예전 가게들이 몇 번 망했나" ----------
    print("④ 같은 자리(10m 이내) 이전 폐업 이력 계산")
    닫음 = df["문닫음"].values
    영업기간 = 종료 - 개업
    이전폐업 = np.full(n, np.nan); 이전3년내폐업 = np.full(n, np.nan); 역대가게 = np.full(n, np.nan)
    for s in range(0, len(대상), 5000):
        묶음 = 대상[s:s + 5000]
        for i, nb in zip(묶음, tree.query_radius(좌표[묶음], r=10 / 지구반지름_M)):
            nb = nb[nb != i]
            m = 닫음[nb] & (종료[nb] <= 개업[i])        # 이 가게 개업 전에 문 닫은 가게
            이전폐업[i] = m.sum()
            이전3년내폐업[i] = (m & (영업기간[nb] <= 1095)).sum()
            역대가게[i] = (개업[nb] <= 개업[i]).sum()    # 이 가게 개업 전까지 같은 자리에 있었던 가게 수
    df["같은자리_이전폐업수"] = 이전폐업
    df["같은자리_3년내폐업수"] = 이전3년내폐업
    # 같은 좌표에 가게가 30곳 넘게 있었다면 백화점·쇼핑몰·시장 같은 대형 상가 건물로 본다
    df["대형상가"] = (역대가게 >= 30).astype(float)
    df.loc[np.isnan(역대가게), "대형상가"] = np.nan

    # ---------- 3) 정답 만들기 ----------
    df["영업일수"] = ((df["종료일"].fillna(기준일) - df["개업일"]).dt.days)
    df["3년내폐업"] = (df["문닫음"] & (df["영업일수"] <= 1095)).astype(int)
    df["개업연도"] = df["개업일"].dt.year
    df["개업월"] = df["개업일"].dt.month

    df.to_csv(os.path.join(OUT_DIR, "stores_all.csv"), index=False, encoding="utf-8-sig")

    train = df[(df["개업일"] >= "2010-01-01") & (df["개업일"] <= 학습끝)]
    train.to_csv(os.path.join(OUT_DIR, "train.csv"), index=False, encoding="utf-8-sig")

    print(f"\n✅ [{지역}] 전체 {len(df):,}곳 → {OUT_DIR}/stores_all.csv")
    print(f"✅ [{지역}] 학습용 {len(train):,}곳 (개업 2010-01-01 ~ {학습끝.date()}) → {OUT_DIR}/train.csv")
    print("\n[대분류별 학습 데이터와 3년 내 폐업률]")
    print(train.groupby("대분류")["3년내폐업"].agg(가게수="size", 폐업률="mean")
          .sort_values("가게수", ascending=False).round(3).to_string())


if __name__ == "__main__":
    main()
