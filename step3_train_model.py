"""
[3단계] 3년 내 폐업 예측 모델 학습

  - 모델 ①: 로지스틱 회귀 (가장 기본이 되는 기준 모델)
  - 모델 ②: 의사결정나무 (과제 #1과 같은 방식) — 깊이는 교차검증으로 고름
  - 모델 ③: 랜덤포레스트 (나무 여러 그루의 투표) — 앱 예측에 사용
  - 모델 ④: MLP 신경망 (은닉층 64·32개 노드)
  - 지표: AUC, 정확도, 정밀도, 재현율(망할 가게 적중률), F1, 혼동행렬, ROC 곡선, 비용
  - 비대칭 비용 (A안):
      ① 망할 가게를 '안전'이라 판정 = 창업비용 8,300만 + 폐업비용 1,386만 = 9,686만 원
      ② 살아남을 가게를 '위험'이라 판정 = 1년치 영업이익 2,500만 원
      → 비용 비율 약 3.87 : 1 → 판정 기준(폐업확률) = 1 / (1 + 3.87) ≈ 0.205

사용법:  python step3_train_model.py busan
결과물:  model/<지역>/model.joblib (앱에서 쓸 모델 + 설정)
         model/<지역>/평가결과.txt
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, confusion_matrix, roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

비용_FN = 9686   # 만 원: 망할 가게를 안전하다고 함
비용_FP = 2500   # 만 원: 살 가게를 위험하다고 함
기준 = 비용_FP / (비용_FP + 비용_FN)      # ≈ 0.205

숫자변수 = ["면적", "동종_300m", "같은대분류_300m", "전체가게_300m",
            "최근1년_동종폐업_300m", "같은자리_이전폐업수", "같은자리_3년내폐업수",
            "대형상가", "개업연도", "개업월"]
범주변수 = ["대분류", "세부업종", "구"]


def 입력표_만들기(df, 설정=None):
    """모델에 넣을 표: 범주형은 0/1 칸으로 펼치고(원-핫), 면적 빈칸은 업종별 중앙값으로 채움"""
    X = df[숫자변수 + 범주변수].copy()
    if 설정 is None:
        설정 = {"면적중앙값": X.groupby("세부업종")["면적"].median().to_dict(),
                "전체중앙값": float(X["면적"].median())}
    X["면적"] = X["면적"].fillna(X["세부업종"].map(설정["면적중앙값"])).fillna(설정["전체중앙값"])
    X = pd.get_dummies(X, columns=범주변수, dtype=int)
    if "컬럼" in 설정:
        X = X.reindex(columns=설정["컬럼"], fill_value=0)
    else:
        설정["컬럼"] = list(X.columns)
    return X, 설정


def 평가(이름, y, p):
    """판정 기준(약 20.5%)으로 위험/안전을 나눈 뒤 여러 지표를 계산"""
    판정 = (p >= 기준).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, 판정, labels=[0, 1]).ravel()
    총비용 = fn * 비용_FN + fp * 비용_FP
    return {"모델": 이름, "AUC": round(roc_auc_score(y, p), 4) if len(set(p)) > 1 else 0.5,
            "정확도": round((tp + tn) / len(y), 3),                       # Accuracy
            "정밀도": round(tp / (tp + fp), 3) if tp + fp else 0.0,       # Precision: '위험'이라 한 것 중 진짜 폐업
            "망할가게_적중률": round(tp / (tp + fn), 3),                  # Recall: 진짜 폐업 중 '위험'이라 맞힌 비율
            "F1": round(2 * tp / (2 * tp + fp + fn), 3),
            "위험판정비율": round(판정.mean(), 3),
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
            "가게당평균비용(만원)": round(총비용 / len(y), 1)}


def ROC_좌표(y, p, n=80):
    """ROC 곡선을 앱에서 그릴 수 있게 점 n개 정도로 줄여서 저장"""
    fpr, tpr, _ = roc_curve(y, p)
    idx = np.unique(np.linspace(0, len(fpr) - 1, n).astype(int))
    return {"fpr": fpr[idx].round(4).tolist(), "tpr": tpr[idx].round(4).tolist()}


def 구간별_폐업률(df, 컬럼, 구간, 이름들):
    g = pd.cut(df[컬럼], 구간, labels=이름들)
    t = df.groupby(g, observed=True)["3년내폐업"].agg(가게수="size", 폐업률="mean").reset_index()
    t.columns = ["구간", "가게수", "폐업률"]
    return t.to_dict("records")


def EDA_집계(df):
    """데이터 탐색 페이지용: 변수 구간별 3년 내 폐업률 (학습 데이터 전체 기준)"""
    업종 = (df.groupby(["대분류", "세부업종"])["3년내폐업"].agg(가게수="size", 폐업률="mean")
            .reset_index().query("가게수 >= 100"))
    return {
        "전체폐업률": float(df["3년내폐업"].mean()), "가게수": int(len(df)),
        "대분류": df.groupby("대분류")["3년내폐업"].agg(가게수="size", 폐업률="mean").reset_index().to_dict("records"),
        "세부업종": 업종.to_dict("records"),
        "면적": 구간별_폐업률(df, "면적", [0, 20, 33, 50, 66, 100, 165, 1e9],
                         ["~20㎡", "20~33㎡", "33~50㎡", "50~66㎡", "66~100㎡", "100~165㎡", "165㎡~"]),
        "동종_300m": 구간별_폐업률(df, "동종_300m", [-1, 0, 2, 5, 10, 20, 1e9], ["0곳", "1~2곳", "3~5곳", "6~10곳", "11~20곳", "21곳~"]),
        "최근1년_동종폐업_300m": 구간별_폐업률(df, "최근1년_동종폐업_300m", [-1, 0, 2, 5, 1e9], ["0곳", "1~2곳", "3~5곳", "6곳~"]),
        "같은자리_이전폐업수": 구간별_폐업률(df, "같은자리_이전폐업수", [-1, 0, 1, 2, 4, 1e9], ["처음", "1곳", "2곳", "3~4곳", "5곳~"]),
        "대형상가": 구간별_폐업률(df, "대형상가", [-1, 0.5, 2], ["일반 건물", "대형 상가"]),
        "개업연도": df.groupby("개업연도")["3년내폐업"].agg(가게수="size", 폐업률="mean").reset_index().to_dict("records"),
    }


def main():
    지역 = sys.argv[1] if len(sys.argv) > 1 else "busan"
    M = os.path.join("model", 지역)
    os.makedirs(M, exist_ok=True)
    df = pd.read_csv(os.path.join("data", 지역, "train.csv"), low_memory=False)
    # 면적이 비어 있는 기록은 폐업률이 84%로 비정상적으로 높다(폐업한 가게일수록 기록이 부실).
    # 앱에서는 면적을 항상 입력받으므로, 이 '빈칸 패턴'을 배우지 않도록 학습에서 뺀다 (데이터 누수 방지).
    면적빈칸 = int(df["면적"].isna().sum())
    print(f"면적 빈칸 {면적빈칸:,}곳 제외")
    df = df[df["면적"].notna()]
    y = df["3년내폐업"].values

    tr, te = train_test_split(df, test_size=0.3, stratify=y, random_state=42)
    X_tr, 설정 = 입력표_만들기(tr)
    X_te, _ = 입력표_만들기(te, 설정)
    y_tr, y_te = tr["3년내폐업"].values, te["3년내폐업"].values
    print(f"학습 {len(X_tr):,}곳 / 평가 {len(X_te):,}곳 / 변수 {X_tr.shape[1]}개 / 판정기준 {기준:.3f}")

    결과, ROC = [], {}
    # 비교 기준선: 모델 없이 '전부 안전' 또는 '전부 위험'이라고 할 때
    결과.append(평가("모델 없이 전부 '안전'", y_te, np.zeros(len(y_te))))
    결과.append(평가("모델 없이 전부 '위험'", y_te, np.ones(len(y_te))))

    def 기록(이름, p):
        결과.append(평가(이름, y_te, p))
        ROC[이름] = ROC_좌표(y_te, p)

    # ---------- 모델 ① 로지스틱 회귀 (기준 모델) ----------
    print("① 로지스틱 회귀")
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    lr.fit(X_tr, y_tr)
    기록("로지스틱 회귀", lr.predict_proba(X_te)[:, 1])

    # ---------- 모델 ② 의사결정나무 ----------
    print("② 의사결정나무: 깊이 고르는 중 (5겹 교차검증)")
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    gs = GridSearchCV(DecisionTreeClassifier(random_state=42),
                      {"max_depth": [3, 4, 5, 6, 8, 10, 12], "min_samples_leaf": [50, 100, 200]},
                      scoring="roc_auc", cv=cv, n_jobs=-1)
    gs.fit(X_tr, y_tr)
    tree = gs.best_estimator_
    print(f"   최적: {gs.best_params_}")
    기록(f"의사결정나무 (깊이 {gs.best_params_['max_depth']})", tree.predict_proba(X_te)[:, 1])

    # 발표용: 깊이 3짜리 나무 (사람이 읽을 수 있는 규칙)
    작은나무 = DecisionTreeClassifier(max_depth=3, min_samples_leaf=200, random_state=42).fit(X_tr, y_tr)
    결과.append(평가("의사결정나무 (깊이 3, 설명용)", y_te, 작은나무.predict_proba(X_te)[:, 1]))

    # ---------- 모델 ③ 랜덤포레스트 (앱에서 사용) ----------
    print("③ 랜덤포레스트 학습 중")
    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=30, max_features="sqrt",
                                n_jobs=-1, random_state=42)
    rf.fit(X_tr, y_tr)
    기록("랜덤포레스트 (앱에서 사용)", rf.predict_proba(X_te)[:, 1])

    # ---------- 모델 ④ MLP 신경망 ----------
    print("④ MLP 신경망 학습 중")
    mlp = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3,
                                                        early_stopping=True, max_iter=200, random_state=42))
    mlp.fit(X_tr, y_tr)
    기록("MLP 신경망", mlp.predict_proba(X_te)[:, 1])

    # ---------- 5단계 상대 등급 기준 ----------
    # 앱 모델(랜덤포레스트)의 평가용 예측 확률을 5등분: 하위 20%씩 매우 안전 / 안전 / 보통 / 위험 / 매우 위험
    p_rf = rf.predict_proba(X_te)[:, 1]
    경계 = np.quantile(p_rf, [0.2, 0.4, 0.6, 0.8]).round(4).tolist()
    등급명 = ["매우 안전", "안전", "보통", "위험", "매우 위험"]
    등급번호 = np.digitize(p_rf, 경계)
    등급표 = [{"등급": 등급명[i], "확률범위": [0 if i == 0 else 경계[i - 1], 1 if i == 4 else 경계[i]],
               "가게수": int((등급번호 == i).sum()), "실제폐업률": round(float(y_te[등급번호 == i].mean()), 4)}
              for i in range(5)]
    분위표 = np.quantile(p_rf, np.linspace(0, 1, 101)).round(4).tolist()   # '상위 몇 %' 계산용
    print("\n[5단계 상대 등급]\n" + pd.DataFrame(등급표).to_string(index=False))

    표 = pd.DataFrame(결과)
    print("\n" + 표[["모델", "AUC", "정확도", "정밀도", "망할가게_적중률", "F1", "가게당평균비용(만원)"]].to_string(index=False))

    중요도 = (pd.Series(rf.feature_importances_, index=X_tr.columns)
              .sort_values(ascending=False).head(15))
    print("\n[랜덤포레스트 변수 중요도 Top 15]\n" + 중요도.round(4).to_string())

    규칙 = export_text(작은나무, feature_names=list(X_tr.columns), show_weights=False)
    print("\n[깊이 3 의사결정나무 규칙]\n" + 규칙)

    with open(os.path.join(M, "평가결과.txt"), "w", encoding="utf-8") as f:
        f.write(f"판정기준(폐업확률) = {기준:.3f}  (비용비율 {비용_FN}:{비용_FP})\n\n")
        f.write(표.to_string(index=False) + "\n\n")
        f.write("[랜덤포레스트 변수 중요도 Top 15]\n" + 중요도.round(4).to_string() + "\n\n")
        f.write("[깊이 3 의사결정나무 규칙]\n" + 규칙)

    # 앱에서 쓸 모델과 평가 자료 저장 (예측은 랜덤포레스트, 설명은 깊이 3 나무)
    joblib.dump({"rf": rf, "small_tree": 작은나무, "설정": 설정,
                 "기준": 기준, "비용": {"FN": 비용_FN, "FP": 비용_FP},
                 "평가": 표.to_dict("records"), "평가수": len(X_te), "학습수": len(X_tr),
                 "나무깊이": gs.best_params_["max_depth"], "ROC": ROC,
                 "EDA": EDA_집계(df), "면적빈칸": 면적빈칸, "나무규칙": 규칙,
                 "등급경계": 경계, "등급표": 등급표, "분위표": 분위표},
                os.path.join(M, "model.joblib"), compress=3)
    print(f"\n✅ [{지역}] model.joblib 저장 ({os.path.getsize(os.path.join(M, 'model.joblib')) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
