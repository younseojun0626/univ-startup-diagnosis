"""
[4단계] 앱에서 쓸 데이터를 가볍게 만들기

  data/<지역>/stores_all.csv → app_data/<지역>/stores.parquet (필요한 컬럼만, 압축)
  parquet = 표 데이터를 작고 빠르게 저장하는 파일 형식. GitHub·Streamlit Cloud에 올리기 좋다.

사용법:  python step4_prepare_app_data.py busan
"""
import os
import sys
import shutil
import pandas as pd

지역 = sys.argv[1] if len(sys.argv) > 1 else "busan"
OUT = os.path.join("app_data", 지역)
os.makedirs(OUT, exist_ok=True)
cols = ["대분류", "세부업종", "사업장명", "상태", "개업일", "종료일", "면적",
        "위도", "경도", "구", "동", "지번주소", "도로명주소", "문닫음", "영업일수", "3년내폐업"]
df = pd.read_csv(os.path.join("data", 지역, "stores_all.csv"), usecols=cols, low_memory=False,
                 parse_dates=["개업일", "종료일"])
for c in ["대분류", "세부업종", "상태", "구", "동"]:
    df[c] = df[c].astype("category")
df.to_parquet(os.path.join(OUT, "stores.parquet"), index=False, compression="zstd")
shutil.copy(os.path.join("model", 지역, "model.joblib"), os.path.join(OUT, "model.joblib"))
shutil.copy(os.path.join("model", 지역, "평가결과.txt"), os.path.join(OUT, "eval_result.txt"))
print(f"✅ [{지역}] {OUT}/stores.parquet {os.path.getsize(os.path.join(OUT, 'stores.parquet')) / 1e6:.1f} MB, {len(df):,}곳")
