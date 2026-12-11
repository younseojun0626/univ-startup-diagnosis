"""
[1단계] 전국 인허가 CSV에서 '부산' 데이터만 걸러내는 스크립트

사용법
  1) 이 파일과 같은 위치에 data_raw 폴더를 만들고, 받은 CSV를 전부 넣는다.
  2) 터미널에서:  python step1_extract_busan.py
  3) data_busan 폴더가 생기면, 그 안의 파일들을 Claude에게 업로드한다.

결과물 (data_busan 폴더)
  - 업종별 부산 CSV 파일 (예: 일반음식점_부산.csv)
  - 요약.txt : 파일별 행 수, 컬럼 이름, 영업상태 분포, 샘플 3줄
"""

import os
import re
import pandas as pd

RAW_DIR = "data_raw"      # 원본(전국) 파일 폴더
OUT_DIR = "data_busan"    # 결과(부산) 파일 폴더
CHUNK = 200_000           # 큰 파일을 20만 줄씩 나눠 읽기 (메모리 부족 방지)

# 파일 이름에 들어 있는 단어로 업종을 알아낸다 (위에서부터 먼저 맞는 것 사용)
업종_키워드 = [
    ("상가", "상가정보"),
    ("일반음식점", "일반음식점"),
    ("휴게음식점", "휴게음식점"),
    ("제과점", "제과점"),
    ("미용", "미용실"),
    ("노래연습장", "노래방"),
    ("인터넷컴퓨터게임", "PC방"),
    ("체력단련", "헬스장"),
]


def 업종_찾기(파일명):
    for 키워드, 업종 in 업종_키워드:
        if 키워드 in 파일명:
            return 업종
    return os.path.splitext(파일명)[0]   # 못 찾으면 파일 이름을 그대로 사용


def 인코딩_찾기(경로):
    """공공데이터 CSV는 utf-8 또는 cp949(한글 윈도우 방식) 중 하나인 경우가 대부분이다."""
    with open(경로, "rb") as f:
        앞부분 = f.read(2_000_000)       # 앞 2MB만 읽어서 시험해 본다
    for enc in ["utf-8-sig", "cp949"]:
        try:
            앞부분.decode(enc)
            return enc
        except UnicodeDecodeError as e:
            # 2MB 경계에서 글자가 잘린 경우는 성공으로 본다
            if e.start >= len(앞부분) - 4:
                return enc
    return "cp949"


def 부산만_거르기(조각):
    """'주소'가 들어간 모든 컬럼 중 하나라도 '부산'으로 시작하면 부산 가게로 본다."""
    주소컬럼 = [c for c in 조각.columns if "주소" in c]
    if not 주소컬럼:
        return None
    부산여부 = pd.Series(False, index=조각.index)
    for c in 주소컬럼:
        부산여부 |= 조각[c].fillna("").str.match(r"^\s*부산")
    return 조각[부산여부]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    # 다시 실행할 때 결과가 두 번 쌓이지 않도록 이전 결과를 지운다
    for 옛파일 in os.listdir(OUT_DIR):
        if 옛파일.endswith(".csv"):
            os.remove(os.path.join(OUT_DIR, 옛파일))
    요약 = []

    파일들 = sorted(os.listdir(RAW_DIR))
    for 파일명 in 파일들:
        경로 = os.path.join(RAW_DIR, 파일명)
        확장자 = os.path.splitext(파일명)[1].lower()

        if 확장자 == ".zip":
            print(f"⚠️ {파일명}: 압축 파일이에요. 압축을 풀고 '부산' CSV만 data_raw에 넣어주세요.")
            continue
        if 확장자 != ".csv":
            print(f"⚠️ {파일명}: CSV가 아니라서 건너뜀")
            continue

        업종 = 업종_찾기(파일명)
        enc = 인코딩_찾기(경로)
        print(f"▶ {파일명}  →  업종: {업종}  (인코딩: {enc})")

        전체행 = 0
        부산조각들 = []
        주소없음 = False
        for 조각 in pd.read_csv(경로, encoding=enc, dtype=str, chunksize=CHUNK,
                               encoding_errors="replace", low_memory=False):
            전체행 += len(조각)
            결과 = 부산만_거르기(조각)
            if 결과 is None:
                주소없음 = True
                break
            부산조각들.append(결과)
            print(f"   ... {전체행:,}줄 읽음", end="\r")

        if 주소없음:
            print(f"\n⚠️ {파일명}: '주소' 컬럼을 찾지 못했어요. 컬럼 목록을 요약.txt에 남길게요.")
            요약.append(f"=== {파일명} ({업종}) ===\n주소 컬럼 없음\n컬럼: {list(조각.columns)}\n")
            continue

        부산 = pd.concat(부산조각들, ignore_index=True)
        부산.insert(0, "업종", 업종)

        # 같은 업종 파일이 여러 개면 이어 붙여 저장
        저장경로 = os.path.join(OUT_DIR, f"{업종}_부산.csv")
        이미있음 = os.path.exists(저장경로)
        부산.to_csv(저장경로, mode="a" if 이미있음 else "w", header=not 이미있음,
                  index=False, encoding="utf-8-sig")
        print(f"\n   ✅ 전국 {전체행:,}줄 중 부산 {len(부산):,}줄 → {저장경로}")

        # ---- 요약 리포트 ----
        상태컬럼 = [c for c in 부산.columns if "영업상태" in c or "상세영업상태" in c]
        글 = [f"=== {파일명} ({업종}) ===",
              f"인코딩: {enc} / 전국 {전체행:,}줄 / 부산 {len(부산):,}줄",
              f"컬럼({len(부산.columns)}개): {list(부산.columns)}"]
        for c in 상태컬럼:
            글.append(f"[{c} 분포]\n{부산[c].value_counts(dropna=False).head(10).to_string()}")
        주소컬럼 = [c for c in 부산.columns if "주소" in c]
        장전여부 = pd.Series(False, index=부산.index)
        for c in 주소컬럼:
            장전여부 |= 부산[c].fillna("").str.contains("장전")
        글.append(f"주소에 '장전'이 들어간 행 수(부산대 앞 대략치): {int(장전여부.sum()):,}")
        글.append("[샘플 3줄]\n" + 부산.head(3).to_string())
        요약.append("\n".join(글) + "\n")

    with open(os.path.join(OUT_DIR, "요약.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(요약))
    print(f"\n🎉 끝! {OUT_DIR} 폴더의 파일들(특히 요약.txt)을 Claude에게 올려주세요.")


if __name__ == "__main__":
    main()
