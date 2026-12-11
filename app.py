"""
대학가 침체 상권 살리기 플랫폼 (AI Business Challenge 2027)

실행:  streamlit run app.py
화면: 왼쪽 메뉴에서 대학과 페이지 선택
      🏠 홈  ① 상권 건강 대시보드  ② 창업 진단  ③ 빈 점포 업종 추천  ④ 데이터·모델
"""
import os
import re
import html as _html
import json
import datetime as dt
import numpy as np
import pandas as pd
import altair as alt
import folium
import streamlit as st
from streamlit_folium import st_folium

import core
from core import 엔진
from universities import 대학목록, 상권중심

st.set_page_config(page_title="대학가 상권 창업 생존 진단", page_icon="🏪", layout="wide")

개발자 = "윤서준"            # 보고서·홈 화면에 표시할 개발자 이름 (필요하면 수정)
과목 = "AI Business — AI Business Challenge 2027"
앱이름 = "대학가 상권 창업 생존 진단"   # 이름은 나중에 확정
한줄소개 = "지도에서 자리를 찍으면, 그 자리에 차린 가게가 3년 버틸지 AI가 알려드려요."

# ---------------- 색 (시각화 가이드의 검증된 팔레트) ----------------
파랑, 주황, 청록, 노랑, 빨강, 회색 = "#257de0", "#f47230", "#00b894", "#f2a600", "#ec4647", "#999999"
그룹색 = {"음식점": 파랑, "카페·제과": 주황, "생활서비스": 청록}
등급연한색 = ["#e3f6e6", "#eef8ea", "#f1f1f1", "#fff0de", "#fde4e4"]
배지색 = {"위험": ("#fde4e4", "#c62828", "⛔"), "주의": ("#fff4d6", "#8a5a00", "⚠️")}

홈, 대시, 진단페이지, 빈점페이지, 모델페이지 = "🏠 홈", "① 상권 건강 대시보드", "② 창업 진단", "③ 빈 점포 업종 추천", "④ 데이터·모델"
페이지들 = [홈, 대시, 진단페이지, 빈점페이지, 모델페이지]


def 그룹(대분류):
    if 대분류 == "일반음식점":
        return "음식점"
    if 대분류 in ("휴게음식점", "제과점"):
        return "카페·제과"
    return "생활서비스"


def 퍼센트(x):
    return f"{x * 100:.1f}%"


def 만원(x):
    return f"{x:,.0f}만 원"


# ---------------- 비밀번호 (과제 요구사항: kmis) ----------------
def 비밀번호_통과():
    if st.session_state.get("인증"):
        return True
    try:
        정답 = st.secrets["password"]
    except Exception:
        정답 = "kmis"
    st.title(f"🏪 {앱이름}")
    st.caption(한줄소개)
    pw = st.text_input("비밀번호를 입력하세요", type="password")
    if pw:
        if pw == 정답:
            st.session_state["인증"] = True
            st.rerun()
        st.error("비밀번호가 틀렸어요.")
    return False


if not 비밀번호_통과():
    st.stop()


# ---------------- 왼쪽 메뉴 ----------------
def 준비됨(이름):
    """상권 경계 + 모델 + 가게 데이터가 모두 있어야 메뉴에 보여준다"""
    c = 대학목록[이름]
    return bool(c["상권구역"]) and all(
        os.path.exists(f"app_data/{c['코드']}/{f}") for f in ["model.joblib", "stores.parquet"])


사용가능 = [u for u in 대학목록 if 준비됨(u)]
if not 사용가능:
    st.error("app_data 폴더에서 데이터 파일(stores.parquet, model.joblib)을 찾지 못했어요. "
             "완전판 압축 파일을 풀었는지, app.py와 같은 폴더에서 실행했는지 확인해 주세요.")
    st.stop()
if "페이지" not in st.session_state:
    st.session_state["페이지"] = 홈


def 이동(페이지):
    st.session_state["페이지"] = 페이지


with st.sidebar:
    st.header("🏫 대학 선택")
    대학 = st.selectbox("상권을 볼 대학", 사용가능, label_visibility="collapsed")
    st.divider()
    페이지 = st.radio("메뉴", 페이지들, key="페이지")

    진행칸 = st.empty()              # 진단 진행 상태는 화면을 다 그린 뒤 채운다 (맨 아래 참고)
    st.divider()
    st.caption(f"개발: {개발자} · {과목}")

설정 = 대학목록[대학]
지역 = 설정["지역"]
상권구역 = 설정["상권구역"]
중심 = 상권중심(상권구역)

# 대학을 바꾸면 이전 대학의 진단 결과를 지운다
if st.session_state.get("대학") != 대학:
    for k in ["점", "진단", "리포트받음", "월세확인", "빈점"]:
        st.session_state.pop(k, None)
    st.session_state["대학"] = 대학


# ---------------- 데이터·모델 불러오기 ----------------
@st.cache_resource(show_spinner="데이터와 모델을 불러오는 중...", max_entries=2)   # 메모리 절약: 최근 2개 대학만 보관
def 엔진_불러오기(대학):
    c = 대학목록[대학]
    return 엔진(c["코드"], c["상권구역"])


@st.cache_data(show_spinner=False)
def 비교자료():
    with open("app_data/compare.json", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def 부동산원():
    return core.부동산원_자료()


e = 엔진_불러오기(대학)
reb = 부동산원()
임대지표 = core.상권_임대지표(대학, 지역, reb)
랜포 = next(r for r in e.평가 if str(r["모델"]).startswith("랜덤포레스트"))


@st.cache_data(show_spinner=False)
def 상권_데이터(대학):
    d = e.상권_가게()
    d["그룹"] = d["대분류"].astype(str).map(그룹)
    return d


@st.cache_data(show_spinner="빈 점포를 찾는 중...")
def 빈점포(대학):
    return e.빈점포_추정()


@st.cache_data(show_spinner=False)
def 후보_자리(대학):
    return e.후보_자리(400)


def 학습구간(d):
    """3년 결과를 알 수 있는 가게 (2010-01-01 ~ 기준일 3년 전 개업)"""
    return d[(d["개업일"] >= "2010-01-01") & (d["개업일"] <= e.오늘 - pd.DateOffset(years=3))]


def 기본_지도(zoom=16, 위치=None):
    m = folium.Map(location=위치 or 중심, zoom_start=zoom, tiles="OpenStreetMap")
    for z in 상권구역:
        folium.Circle([z["위도"], z["경도"]], radius=z["반경"], color="#555", weight=1.5,
                      dash_array="6", fill=False, tooltip=f"{대학} 상권: {z['이름']}").add_to(m)
    return m


def 가까운_주소(lat, lon):
    """찍은 자리에서 가장 가까운 기록의 주소 (30m 안에 없으면 좌표만)"""
    dist, idx = e.tree.query(np.radians([[lat, lon]]), k=1)
    if dist[0][0] * core.지구반지름_M > 30:
        return None
    r = e.df.iloc[idx[0][0]]
    return r["도로명주소"] if isinstance(r["도로명주소"], str) else r["지번주소"]


def 막대그래프(표, 범주, 값, 제목, 기준값=None, 기준글=None, 정렬=None, 높이=None, 포맷="%"):
    """한 가지 값을 보여주는 가로 막대 (한 색) + 선택적으로 평균선"""
    y = alt.Y(f"{범주}:N", sort=정렬 if 정렬 is not None else "-x", title=None)
    차트 = (alt.Chart(표).mark_bar(cornerRadiusEnd=4, color=파랑)
          .encode(y=y, x=alt.X(f"{값}:Q", title=제목, axis=alt.Axis(format=포맷)),
                  tooltip=[범주, alt.Tooltip(f"{값}:Q", format=".1%" if 포맷 == "%" else ",")]
                  + (["가게수"] if "가게수" in 표.columns else [])))
    if 기준값 is not None:
        선 = alt.Chart(pd.DataFrame({"x": [기준값]})).mark_rule(color=회색, strokeDash=[4, 4]).encode(x="x:Q")
        글 = (alt.Chart(pd.DataFrame({"x": [기준값], "t": [기준글]}))
             .mark_text(align="left", dx=4, dy=-6, color="#666").encode(x="x:Q", text="t:N", y=alt.value(0)))
        차트 = 차트 + 선 + 글
    return 차트.properties(height=alt.Step(높이 or 26))   # 막대 한 줄당 26px 간격


def 순위글(p):
    상 = e.위험_상위(p)
    if 상 is None:
        return ""
    return f"{지역} 가게 중 위험한 쪽 상위 {상}%" if 상 <= 50 else f"{지역} 가게 중 안전한 쪽 상위 {max(1, 101 - 상)}%"


def 게이지(p, 업종평균=None):
    """폐업확률 게이지: 지역 가게들을 위험도 순으로 줄 세운 막대(5등분) 위에 내 위치(▼)와 업종 평균(┆) 표시"""
    경계 = list(e.등급경계)
    위치 = lambda x: float(np.clip(np.interp(x, e.분위표, np.linspace(0, 100, len(e.분위표))), 0.5, 99.5))
    칸 = "".join(f'<div style="position:absolute;left:{i * 20}%;width:20%;height:100%;background:{등급연한색[i]};'
                f'border-right:2px solid white"></div>' for i in range(5))
    이름 = "".join(f'<div style="position:absolute;left:{i * 20}%;width:20%;text-align:center;font-size:12px;'
                 f'color:#555">{e.등급이름[i]}</div>' for i in range(5))
    눈금 = "".join(f'<div style="position:absolute;left:{(i + 1) * 20}%;top:44px;font-size:11px;color:#777;'
                 f'transform:translateX(-50%)">{v:.0%}</div>' for i, v in enumerate(경계))
    평균 = ""
    if 업종평균 is not None:
        평균 = (f'<div title="업종 평균" style="position:absolute;left:{위치(업종평균)}%;top:16px;'
              f'height:26px;border-left:2px dashed #666"></div>')
    색 = e.등급(p)[1]
    return f"""<div style="position:relative;height:70px;margin:8px 4px 4px">
      <div style="position:absolute;top:0;width:100%;height:14px">{이름}</div>
      <div style="position:absolute;top:18px;width:100%;height:22px;border-radius:6px;overflow:hidden">{칸}</div>
      {평균}
      <div style="position:absolute;left:{위치(p)}%;top:6px;transform:translateX(-50%);font-size:18px;color:{색}">▼</div>
      <div style="position:absolute;left:{위치(p)}%;top:18px;height:22px;border-left:3px solid {색}"></div>
      {눈금}</div>
      <div style="font-size:12px;color:#666">{지역} 가게들을 위험도 순으로 줄 세워 5등분한 막대예요 (숫자 = 구간 경계 폐업확률).
      ▼ 내 가게 · ┆ 같은 업종 {지역} 평균</div>"""


def 배지_HTML(배지):
    return "".join(f'<div style="background:{배지색[k][0]};color:{배지색[k][1]};border-radius:6px;padding:8px 12px;'
                   f'margin:6px 0;font-size:14px">{배지색[k][2]} <b>자리 경고</b> · {t}</div>' for k, t in 배지)


def csv_바이트(표):
    return 표.to_csv(index=False).encode("utf-8-sig")


def 대학_건강표():
    """9개 대학을 같은 잣대로 비교: 3년 생존율 · 최근 1년 순증감률 · 빈 점포 비율"""
    표 = pd.DataFrame([{"대학": x["대학"], "지역": x["지역"], "영업 중 가게": x["영업중"],
                       "최근1년 개업": x["최근1년_개업"], "최근1년 폐업": x["최근1년_폐업"],
                       "빈 점포 추정": x.get("빈점포추정", 0),
                       "상권 3년 생존율": x["상권_3년생존율"], "지역 3년 생존율": x["지역_3년생존율"],
                       "모델 AUC": x["모델AUC"]} for x in 비교자료()])
    표["순증감"] = 표["최근1년 개업"] - 표["최근1년 폐업"]
    표["순증감률"] = 표["순증감"] / 표["영업 중 가게"]
    표["빈 점포 비율"] = 표["빈 점포 추정"] / (표["빈 점포 추정"] + 표["영업 중 가게"])
    표["생존율 순위"] = 표["상권 3년 생존율"].rank(ascending=False, method="min").astype(int)
    표["순증감 순위"] = 표["순증감률"].rank(ascending=False, method="min").astype(int)
    표["빈 점포 순위"] = 표["빈 점포 비율"].rank(ascending=True, method="min").astype(int)   # 적을수록 건강
    표["종합 점수"] = (100 - (표["생존율 순위"] + 표["순증감 순위"] + 표["빈 점포 순위"] - 3) / 24 * 100).round(0)
    return 표


def 시계열(이름들):
    """부동산원 공실률·임대료를 긴 표로"""
    rows = []
    for 지표 in ["공실률", "임대료"]:
        for 이름, 표시 in 이름들:
            for 분기, 값 in reb[지표][이름].items():
                rows.append({"지표": 지표, "구분": 표시, "분기": 분기, "값": 값})
    return pd.DataFrame(rows)


def 시계열_차트(t, 지표, 단위, 색들):
    s = t[t["지표"] == 지표]
    도메인 = list(dict.fromkeys(s["구분"]))
    return (alt.Chart(s).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=30))
            .encode(x=alt.X("분기:O", title=None, axis=alt.Axis(labelAngle=-45)),
                    y=alt.Y("값:Q", title=단위),
                    color=alt.Color("구분:N", scale=alt.Scale(domain=도메인, range=색들[:len(도메인)]),
                                    legend=alt.Legend(orient="top", title=None)),
                    tooltip=["구분", "분기", alt.Tooltip("값:Q", format=".1f")])
            .properties(height=260))


# =====================================================================
# 컨설팅 리포트 (HTML) — 판매 가능한 수준의 상세 보고서
# =====================================================================
def 리포트_HTML(R):
    입력, p, v = R["입력"], R["p"], R["v"]
    등급, 색 = R["등급"], R["색"]
    굵게 = lambda t: re.sub(r"[*]{2}(.+?)[*]{2}", r"<b>\1</b>", t)
    def 표(df, 열들):
        머리 = "".join(f"<th>{c}</th>" for c in 열들)
        몸 = "".join("<tr>" + "".join(f"<td>{'' if pd.isna(r[c]) else _html.escape(str(r[c]))}</td>" for c in 열들) + "</tr>"
                    for _, r in df.iterrows())
        return f"<table><tr>{머리}</tr>{몸 or f'<tr><td colspan={len(열들)}>기록 없음</td></tr>'}</table>"

    S = R["상권"]
    임 = R["임대지표"]
    월 = R["월세"]
    배지 = "".join(f'<div class="warn {k}">{배지색[k][2]} {t}</div>' for k, t in R["배지"])
    이유_li = "".join("<li>" + 굵게(s[2:]) + "</li>" for s in R["문장"]) or "<li>특별히 두드러지는 위험 요인이 없어요.</li>"
    변수말 = {"면적": "면적(㎡)", "동종_300m": "같은 업종", "같은대분류_300m": "같은 대분류", "전체가게_300m": "전체 가게",
             "최근1년_동종폐업_300m": "최근 1년 같은 업종 폐업", "같은자리_이전폐업수": "이 자리 폐업",
             "같은자리_3년내폐업수": "그중 3년 내 폐업", "대형상가": "대형 상가(1=예)"}
    값글 = lambda d: ", ".join(f"{변수말.get(k, k)} {x:.0f}" for k, x in d.items())
    요인표 = pd.DataFrame([{"요인": r["요인"], "영향": f"{r['영향'] * 100:+.1f}%p",
                         "내 값": 값글(r["내 값"]), "보통 가게 값": 값글(r["보통 값"])} for r in R["이유"]])
    등급표 = pd.DataFrame([{"등급": g["등급"], "폐업확률 구간": f"{g['확률범위'][0]:.1%} ~ {min(g['확률범위'][1], 1):.1%}",
                         "평가용 가게 수": f"{g['가게수']:,}", "실제 3년 내 폐업률": f"{g['실제폐업률']:.1%}"} for g in e.등급표])
    경쟁 = R["경쟁"].head(15).assign(개업일=lambda t: t["개업일"].dt.date)[["사업장명", "상태", "거리(m)", "개업일", "면적"]]
    이력 = R["이력"].head(10).assign(개업일=lambda t: t["개업일"].dt.date,
                                    종료일=lambda t: t["종료일"].dt.date)[["사업장명", "세부업종", "개업일", "종료일", "영업기간(년)", "상태"]]
    대업원본 = R["대안업종"].head(5)
    대업 = 대업원본.assign(폐업확률=대업원본["폐업확률"].map(퍼센트), 등급=[e.등급(x)[0] for x in 대업원본["폐업확률"]],
                       변화=[f"{(x - p) * 100:+.1f}%p" for x in 대업원본["폐업확률"]])
    대입 = pd.DataFrame([{"주소": a or "주소 미상", "폐업확률": 퍼센트(q), "등급": e.등급(q)[0],
                         "변화": f"{(q - p) * 100:+.1f}%p"} for a, q in R["대안입지"]])

    if 월:
        월세_html = f"""<table>
<tr><th>입력</th><th>값</th><th>결과</th><th>값</th></tr>
<tr><td>월세</td><td>{만원(월['입력']['월세'])}</td><td>월 고정비 합계</td><td>{만원(월['월고정비'])}</td></tr>
<tr><td>관리비</td><td>{만원(월['입력']['관리비'])}</td><td><b>손익분기 월매출</b></td><td><b>{만원(월['손익분기_월매출'])}</b> (하루 {월['손익분기_일매출']:,.0f}만 원)</td></tr>
<tr><td>인건비</td><td>{만원(월['입력']['인건비'])}</td><td>예상 월이익</td><td>{만원(월['예상_월이익']) if 월.get('예상_월이익') is not None else '예상 매출 미입력'}</td></tr>
<tr><td>기타 고정비</td><td>{만원(월['입력']['기타'])}</td><td>투자금 회수 기간</td><td>{f"{월['회수개월']:.0f}개월" if 월.get('회수개월') else '회수 어려움 / 미입력'}</td></tr>
<tr><td>원가율</td><td>{월['입력']['원가율']:.0%}</td><td>월세가 예상 매출에서 차지하는 비중</td><td>{퍼센트(월['월세_매출비중']) if 월.get('월세_매출비중') is not None else '-'}</td></tr>
<tr><td>예상 월매출</td><td>{만원(월['입력']['예상매출']) if 월['입력']['예상매출'] else '미입력'}</td><td>3년 내 폐업 시 기대손실</td><td>{만원(월['기대손실'])}</td></tr>
</table><p class="muted">기대손실 = AI 폐업확률 {퍼센트(p)} × (초기 투자 {만원(월['입력']['초기투자'])} + 평균 폐업비용 1,386만 원)</p>"""
        판정 = R["월세판정"]
    else:
        월세_html, 판정 = "<p>월세 정보가 입력되지 않았어요.</p>", "월세 정보 미입력"

    부동산 = ""
    if 임:
        부동산 = (f"<tr><td>상가 공실률 (부동산원, {임['분기']})</td><td>{임['이름']} {임['공실률']:.1f}%"
                f"{' (대학 상권 직접 조사값)' if 임['범위'] == '상권' else ' (대학 상권 미조사 → ' + 임['범위'] + ' 평균)'}</td></tr>"
                f"<tr><td>1층 평균 임대료</td><td>{임['임대료_천원㎡']:.1f}천 원/㎡·월 → {입력['면적']:.0f}㎡면 약 "
                f"{임['임대료_천원㎡'] * 입력['면적'] / 10:,.0f}만 원</td></tr>")

    체크 = []
    if R["배지"]:
        체크.append("이 자리에서 같은 업종이 문을 닫은 이유(입지·가격·운영)를 건물주·이웃 상인에게 꼭 확인하세요.")
    if v["동종_300m"] > R["보통"]["동종_300m"]:
        체크.append(f"반경 300m에 같은 업종이 {v['동종_300m']}곳으로 보통보다 많아요. 메뉴·가격·영업시간 차별화 계획을 세우세요.")
    if v["최근1년_동종폐업_300m"] > R["보통"]["최근1년_동종폐업_300m"]:
        체크.append("최근 1년 주변에서 같은 업종 폐업이 많았어요. 상권 수요가 식고 있는지 방학·주말 유동인구를 직접 확인하세요.")
    if 월 and 월.get("월세_매출비중") is not None and 월["월세_매출비중"] > 0.15:
        체크.append(f"월세가 예상 매출의 {퍼센트(월['월세_매출비중'])}예요. 보통 10~15% 이하가 안전권이라 임대료 협상이나 렌트프리를 요청해 보세요.")
    if 월 and 월.get("예상_월이익") is not None and 월["예상_월이익"] <= 0:
        체크.append("예상 매출로는 고정비를 감당하지 못해요. 면적·인건비를 줄이거나 다른 자리를 검토하세요.")
    체크 += ["방학(7~8월, 1~2월) 매출 감소를 가정한 비수기 자금 계획(최소 3개월 고정비)을 준비하세요.",
            "계약 전 권리금·원상복구 조건·관리비 포함 항목을 서면으로 확인하세요.",
            "소상공인시장진흥공단 상권분석·창업교육, 지자체 빈 점포 지원사업 대상인지 확인하세요."]
    체크_li = "".join(f"<li>☐ {c}</li>" for c in 체크)
    요약_이유 = "".join("<li>" + 굵게(s[2:]) + "</li>" for s in R["문장"][:2]) or "<li>두드러지는 위험 요인 없음</li>"
    최선대안 = R["대안업종"].head(1)
    대안한줄 = (f"같은 자리라면 <b>{최선대안.iloc[0]['세부업종']}</b>이(가) 폐업확률 {퍼센트(최선대안.iloc[0]['폐업확률'])}로 더 안전"
             if len(최선대안) and 최선대안.iloc[0]["폐업확률"] < p else "같은 계열에서 더 안전한 업종 없음")

    return f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8">
<title>{R['대학']} 상권 창업 입지 컨설팅 리포트</title>
<style>
body{{font-family:'Pretendard','Malgun Gothic','Apple SD Gothic Neo',sans-serif;max-width:820px;margin:0 auto;color:#191919;line-height:1.65;padding:0 20px 40px}}
.cover{{padding:56px 0 28px;border-bottom:3px solid #191919;margin-bottom:24px}}
.cover h1{{font-size:30px;margin:0 0 8px}} .cover .sub{{font-size:15px;color:#555}}
h2{{font-size:18px;margin-top:34px;padding-bottom:6px;border-bottom:1px solid #ddd}}
h2 .n{{color:{파랑};margin-right:6px}}
.summary{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}
.card{{background:#f7f8fa;border-radius:8px;padding:12px 16px}}
.card .k{{font-size:12px;color:#666}} .card .v{{font-size:22px;font-weight:700}}
.grade{{border-left:8px solid {색};background:#fafafa;padding:14px 18px;border-radius:8px;margin:12px 0}}
.grade .big{{font-size:30px;font-weight:800;color:{색}}}
.warn{{border-radius:6px;padding:8px 12px;margin:6px 0;font-size:14px}}
.warn.위험{{background:#fde4e4;color:#c62828}} .warn.주의{{background:#fff4d6;color:#8a5a00}}
table{{border-collapse:collapse;width:100%;font-size:13px;margin:6px 0}}
th{{background:#f2f4f7;text-align:left;padding:6px 8px;border-bottom:1px solid #ddd}}
td{{border-bottom:1px solid #eee;padding:5px 8px}}
.muted{{color:#666;font-size:12px}} ul{{padding-left:20px}}
@media print{{h2{{page-break-after:avoid}} table{{page-break-inside:avoid}} .cover{{page-break-after:always}}}}
</style></head><body>

<div class="cover">
<div class="muted">AI 상권 창업 입지 컨설팅 리포트 · No. {R['번호']}</div>
<h1>{R['대학']} 상권 · {입력['세부업종']} 창업 입지 진단</h1>
<div class="sub">{R['주소'] or f"위치 {입력['점'][0]:.5f}, {입력['점'][1]:.5f}"} · {입력['면적']:.0f}㎡ ({입력['면적'] / 3.3058:.1f}평)</div>
<div class="sub">작성 {R['일시']} · 데이터 기준일 {e.오늘.date()} · 작성 {개발자}</div>

<h2><span class="n">1</span>한 장 요약</h2>
<div class="grade"><div class="muted">AI 3년 생존 진단 (5단계 상대 등급)</div>
<div class="big">{등급}</div>
<div>3년 안에 문 닫을 확률 <b>{퍼센트(p)}</b> · {R['순위']} · {지역} {입력['세부업종']} 평균 {퍼센트(R['업종평균'])} ({(p - R['업종평균']) * 100:+.1f}%p)</div></div>
{배지}
<div class="summary">
<div class="card"><div class="k">월세 감당</div><div class="v" style="font-size:17px">{판정}</div></div>
<div class="card"><div class="k">3년 내 폐업 시 기대손실</div><div class="v">{만원(R['기대손실'])}</div></div>
<div class="card"><div class="k">반경 300m 같은 업종</div><div class="v">{v['동종_300m']}곳</div></div>
<div class="card"><div class="k">이 자리 과거 폐업</div><div class="v">{v['같은자리_이전폐업수']}회</div></div>
</div>
<p><b>핵심 위험 요인</b></p><ul>{요약_이유}</ul>
<p><b>대안</b> — {대안한줄}</p>
</div>

<h2><span class="n">2</span>입지 개요</h2>
<table>
<tr><td style="width:34%">위치</td><td>{R['주소'] or '주소 미상'} ({입력['점'][0]:.5f}, {입력['점'][1]:.5f})</td></tr>
<tr><td>상권 구역</td><td>{R['구역'] or R['대학'] + ' 상권 밖'}</td></tr>
<tr><td>계획 업종 · 면적</td><td>{입력['세부업종']} ({v['대분류']}) · {입력['면적']:.0f}㎡ / {지역} 같은 업종 보통 {R['보통면적']:.0f}㎡</td></tr>
<tr><td>{R['대학']} 상권 영업 중 가게</td><td>{S['영업중']:,}곳 (최근 1년 개업 {S['개업']}곳 · 폐업 {S['폐업']}곳)</td></tr>
<tr><td>빈 점포 추정</td><td>{S['빈점포']}곳 (최근 2년 안에 문을 닫고 새 가게가 들어오지 않은 자리)</td></tr>
{부동산}
</table>

<h2><span class="n">3</span>상권 분석</h2>
<table>
<tr><td style="width:34%">{R['대학']} 상권 전체 3년 생존율</td><td>{퍼센트(S['생존율'])} ({지역} 평균 {퍼센트(1 - e.지역평균폐업률)})</td></tr>
<tr><td>{R['대학']} 상권 {입력['세부업종']} 3년 생존율</td><td>{S['업종생존'] if S['업종생존'] else '표본 부족 (20곳 미만)'}</td></tr>
<tr><td>반경 300m 가게 (개업 시점 기준)</td><td>같은 업종 {v['동종_300m']}곳 · 같은 대분류 {v['같은대분류_300m']}곳 · 전체 {v['전체가게_300m']}곳</td></tr>
<tr><td>최근 1년 반경 300m 같은 업종 폐업</td><td>{v['최근1년_동종폐업_300m']}곳 (보통 {R['보통']['최근1년_동종폐업_300m']:.0f}곳)</td></tr>
</table>

<h2><span class="n">4</span>경쟁 현황 — 반경 300m 같은 업종 ({len(R['경쟁'])}곳, 가까운 순 15곳)</h2>
{표(경쟁, ["사업장명", "상태", "거리(m)", "개업일", "면적"])}
<p class="muted">'최근 1년 폐업'은 지난 1년 사이 문을 닫은 가게예요. 같은 이름이 두 번 나오면 같은 자리에서 다시 문을 연 경우예요.</p>

<h2><span class="n">5</span>이 자리의 이력 (반경 10m)</h2>
{배지 or '<p>같은 업종이 이 자리에서 문을 닫은 기록은 없어요.</p>'}
{표(이력, ["사업장명", "세부업종", "개업일", "종료일", "영업기간(년)", "상태"])}

<h2><span class="n">6</span>AI 진단 상세</h2>
<p>요인별 영향: 각 요인을 '{지역} 같은 업종의 보통 가게 값'으로 바꿔 다시 예측했을 때의 차이예요. +는 위험을 높이는 요인이에요.</p>
{표(요인표, ["요인", "영향", "내 값", "보통 가게 값"])}
<ul>{이유_li}</ul>
<p class="muted">※ '가게 규모(면적)'는 면적 자체가 원인이라기보다, 투입 자본과 진입장벽 수준을 대신 보여주는 값(대리 변수)이에요.
작은 가게일수록 적은 돈으로 쉽게 열고 쉽게 닫는 경향이 데이터에 나타나요.</p>
<p><b>5단계 등급의 근거</b> — {지역} 평가용 가게를 AI 위험도 순으로 5등분하고, 각 구간의 실제 3년 내 폐업률을 확인했어요.</p>
{표(등급표, ["등급", "폐업확률 구간", "평가용 가게 수", "실제 3년 내 폐업률"])}

<h2><span class="n">7</span>손익 · 월세 감당 진단</h2>
{월세_html}

<h2><span class="n">8</span>대안</h2>
<p><b>같은 자리, 다른 업종</b> ({core.업종_계열(v['대분류'])} 계열 · {입력['면적']:.0f}㎡에 맞는 업종)</p>
{표(대업, ["세부업종", "대분류", "폐업확률", "등급", "변화", "주변 동종(300m)"])}
<p class="muted">변화가 +인 업종은 지금 계획보다 위험해요. 비교를 위해 같은 계열 상위 5개를 모두 보여드려요.</p>
<p><b>같은 업종, 다른 자리</b> ({R['대학']} 상권 안, 서로 50m 이상 떨어진 곳)</p>
{표(대입, ["주소", "폐업확률", "등급", "변화"]) if len(대입) else '<p>추천할 자리가 없어요.</p>'}

<h2><span class="n">9</span>실행 체크리스트</h2>
<ul style="list-style:none;padding-left:4px">{체크_li}</ul>

<h2><span class="n">10</span>방법론과 한계</h2>
<ul>
<li><b>데이터</b>: 행정안전부 지방행정 인허가 데이터({지역}, 일반·휴게음식점·제과점·미용실·노래방·PC방·헬스장 {len(e.df):,}건),
한국부동산원 상업용부동산 임대동향조사(소규모 상가 공실률·임대료).</li>
<li><b>모델</b>: 랜덤포레스트 (2010년~ 개업해 3년 결과를 알 수 있는 {e.학습수 + e.평가수:,}곳 중 70% 학습, 30% 평가). 평가 AUC {R['AUC']:.3f}.
로지스틱 회귀·의사결정나무·신경망과 비교해 AUC와 비용 기준 모두 가장 좋았어요.</li>
<li><b>변수</b>: 개업 시점 기준 반경 300m 같은 업종·대분류·전체 가게 수, 최근 1년 주변 같은 업종 폐업 수, 같은 자리(10m) 과거 폐업 수, 대형 상가 여부, 면적, 업종, 구, 개업 시기.</li>
<li><b>등급</b>: 확률 값 자체보다 '같은 지역 가게들 사이에서의 상대 위치'가 더 믿을 만해서 5단계 상대 등급을 써요.</li>
<li><b>한계</b>: 매출·유동인구·사장님 경험·메뉴 경쟁력처럼 공공데이터에 없는 요인은 반영되지 않아요.
빈 점포 추정은 인허가가 필요 없는 업종(옷가게 등)이 들어온 자리를 빈 곳으로 볼 수 있어요.
이 리포트는 의사결정을 돕는 참고 자료이며, 최종 판단과 책임은 이용자에게 있어요.</li>
</ul>
<p class="muted">{앱이름} · {과목} · 개발 {개발자}</p>
</body></html>"""


# =====================================================================
# 🏠 홈
# =====================================================================
if 페이지 == 홈:
    비교 = 비교자료()
    st.title(f"🏪 {앱이름}")
    st.markdown(f"##### {한줄소개}")
    st.caption("그리고 상권이 얼마나 건강한지, 비어 있는 점포에 어떤 업종이 살아남을지까지 함께 보여드려요.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("분석 대학가", f"{len(비교)}곳", help="거점 국립대 9곳")
    c2.metric("공공 인허가 기록", f"{sum(x['기록수'] for x in 비교) / 10000:,.0f}만 건")
    c3.metric("지금 빈 점포 추정", f"{sum(x.get('빈점포추정', 0) for x in 비교):,}곳", help="9개 대학 상권 합계")
    c4.metric("데이터 기준일", 비교[0]["데이터기준일"])

    # 선택한 대학이 한국부동산원 조사 상권이면(부산대·경북대·전남대·충북대) 공실률 추이를 보여준다
    if reb and 대학 in reb["대학상권"]:
        상권명, 지역명 = reb["대학상권"][대학]["상권"], reb["대학상권"][대학]["지역"]
        st.subheader(f"{대학} 앞 상권 공실률 추이")
        t = 시계열([(상권명, f"{상권명} 상권"), (지역명, f"{지역명} 평균"), ("전국", "전국 평균")])
        st.altair_chart(시계열_차트(t, "공실률", "소규모 상가 공실률 (%)", [파랑, 주황, 회색]), width="stretch")
        st.caption(f"출처: {reb['출처']}. {reb['주의']}. 임대료 추이와 다른 지표는 ① 상권 건강 대시보드에서 볼 수 있어요.")


    st.subheader("누가, 어떻게 쓰나요?")
    카드 = [("🏛️", "지자체 · 상인회 · 대학", "상권이 얼마나 건강한지 한눈에", "공실률·임대료 추이, 개업·폐업 순증감, 빈 점포 지도, 9개 대학가 비교", 대시),
           ("🧑‍🍳", "예비 창업자", "이 자리에서 3년 버틸 수 있을까?", "AI 5단계 등급, 자리 경고, 월세 감당 진단, 대안 업종·입지, 전문 리포트", 진단페이지),
           ("🏢", "건물주 · 공인중개사", "빈 점포에 어떤 업종을 받아야 할까?", "빈 점포별 살아남을 업종 Top 5와 월세 부담", 빈점페이지)]
    for col, (아이콘, 누구, 질문, 설명, 목적지) in zip(st.columns(3), 카드):
        with col:
            st.markdown(f"""<div style="border:1px solid #e5e5e5;border-radius:10px;padding:14px 16px;min-height:170px">
                <div style="font-size:26px">{아이콘}</div><div style="font-weight:700;margin:4px 0">{누구}</div>
                <div style="font-size:15px;color:{파랑};margin-bottom:4px">“{질문}”</div>
                <div style="font-size:13px;color:#555">{설명}</div></div>""", unsafe_allow_html=True)
            st.button(f"{목적지} 바로가기", key=f"홈_{목적지}", on_click=이동, args=(목적지,), width="stretch",
                      type="primary" if 목적지 == 진단페이지 else "secondary")

    st.subheader("무엇이 다른가요?")
    st.markdown("""
- 기존 상권분석 서비스는 **구·동 단위 평균**을 보여줘요. 이 앱은 **지도에서 찍은 바로 그 자리**를 진단해요.
- **그 자리의 과거**(같은 업종이 몇 번 망했는지)를 경고 배지로 알려줘요.
- AI 폐업확률에 **월세·손익분기**를 더해 "버틸 수 있는 월세인가"까지 계산해요.
- 빈 점포 입장에서 **어떤 업종을 받아야 오래가는지** 거꾸로 추천해요.
""")
    with st.expander("ℹ️ 이용 안내"):
        st.markdown(f"""
- 이 서비스는 **수업·연구 및 상권 관계자의 참고**를 위해 만들어졌어요. 예측은 참고 자료일 뿐, 결정의 책임은 이용자에게 있어요.
- 매출·유동인구·운영 역량처럼 **공공데이터에 없는 요인은 반영되지 않아요.**
- 데이터 출처: 행정안전부 지방행정 인허가 데이터(공공데이터포털), 한국부동산원 상업용부동산 임대동향조사(R-ONE),
  소상공인 실태조사(창업·폐업 비용 근거)
- 개발: {개발자} · {과목}
""")

# =====================================================================
# ① 상권 건강 대시보드
# =====================================================================
elif 페이지 == 대시:
    st.header(f"① {대학} 상권 건강 대시보드")
    st.caption("지자체·상인회·대학이 상권 상태를 점검하고 지원 우선순위를 정할 때 쓰는 화면이에요. "
               f"상권 범위: " + " + ".join(f"{z['이름']} 반경 {z['반경']}m" for z in 상권구역))
    보기 = st.radio("보기", [f"{대학} 상권 자세히", "9개 대학가 비교"], horizontal=True, label_visibility="collapsed")

    if 보기 != "9개 대학가 비교":
        d = 상권_데이터(대학)
        오늘 = e.오늘
        영업중 = d[~d["문닫음"]]
        작년 = 오늘 - pd.DateOffset(years=1)
        학 = 학습구간(d)
        상권생존 = 1 - 학["3년내폐업"].mean()
        빈 = 빈점포(대학)
        개업수, 폐업수 = int((d["개업일"] > 작년).sum()), int((d["종료일"] > 작년).sum())
        최근폐업 = d[(d["종료일"] > 오늘 - pd.DateOffset(years=3))]
        건강 = 대학_건강표().set_index("대학").loc[대학]

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("지금 영업 중인 가게", f"{len(영업중):,}곳")
        c2.metric("최근 1년 순증감", f"{개업수 - 폐업수:+,}곳", help=f"개업 {개업수}곳 − 폐업 {폐업수}곳",
                  delta=f"개업 {개업수} · 폐업 {폐업수}", delta_color="off", delta_arrow="off")
        c3.metric("빈 점포 추정", f"{len(빈)}곳", help="최근 2년 안에 문을 닫았는데 같은 자리(10m)에 지금 영업 중인 가게가 없는 곳")
        c4.metric("3년 생존율", 퍼센트(상권생존),
                  delta=f"{(상권생존 - (1 - e.지역평균폐업률)) * 100:+.1f}%p vs {지역} 평균")
        c5.metric("폐업 가게 평균 수명", f"{최근폐업['영업일수'].median() / 365:.1f}년" if len(최근폐업) else "-",
                  help="최근 3년 사이 문 닫은 가게들이 문을 열고 닫기까지 걸린 기간 (중앙값)")

        st.markdown(f"""<div style="background:#f6f8fb;border-radius:10px;padding:12px 16px;margin:4px 0 8px">
            <b>9개 대학가 중 건강 순위</b> · 3년 생존율 <b>{건강['생존율 순위']}위</b> · 최근 1년 순증감률 <b>{건강['순증감 순위']}위</b>
            · 빈 점포가 적은 순 <b>{건강['빈 점포 순위']}위</b> → 종합 점수 <b>{건강['종합 점수']:.0f}점</b> / 100
            <span style="color:#666;font-size:12px">(세 순위를 평균해 100점으로 환산, 1위 셋이면 100점)</span></div>""",
                    unsafe_allow_html=True)

        왼, 오 = st.columns([1.15, 1])
        with 왼:
            st.subheader("가게 지도 · 빈 점포")
            빈표시 = st.checkbox("빈 점포 추정 위치 보기", value=True)
            m = 기본_지도()
            for r in 영업중.itertuples():
                folium.CircleMarker([r.위도, r.경도], radius=3, weight=0, fill=True, fill_opacity=0.7,
                                    fill_color=그룹색[r.그룹], tooltip=f"{r.사업장명} · {r.세부업종}").add_to(m)
            if 빈표시:
                for r in 빈.itertuples():
                    folium.CircleMarker([r.위도, r.경도], radius=7, color="white", weight=2, fill=True,
                                        fill_color="#dc3c3d", fill_opacity=0.95,
                                        tooltip=f"빈 점포 추정 · 전 {r._4}({r._3}) · {r.폐업일} 폐업").add_to(m)
            st_folium(m, height=440, use_container_width=True, returned_objects=[], key="현황지도")
            범례 = " ".join(f'<span style="color:{c}">●</span> {g}' for g, c in 그룹색.items())
            st.markdown(범례 + ' &nbsp; <span style="color:#dc3c3d;font-size:16px">⬤</span> 빈 점포 추정'
                        f" &nbsp; <span style='color:#555'>점선 = {대학} 상권 경계</span>", unsafe_allow_html=True)
        with 오:
            st.subheader("부동산원 상가 공실률 · 임대료")
            if reb and 대학 in reb["대학상권"]:
                상권명, 지역명 = reb["대학상권"][대학]["상권"], reb["대학상권"][대학]["지역"]
                t = 시계열([(상권명, f"{상권명} 상권"), (지역명, f"{지역명} 평균"), ("전국", "전국 평균")])
                st.altair_chart(시계열_차트(t, "공실률", "소규모 상가 공실률 (%)", [파랑, 주황, 회색]), width="stretch")
                st.altair_chart(시계열_차트(t, "임대료", "1층 임대료 (천 원/㎡·월)", [파랑, 주황, 회색]), width="stretch")
                st.caption(f"{reb['주의']}.")
            elif 임대지표:
                st.info(f"{대학} 앞은 한국부동산원 조사 대상 상권이 아니에요. 참고로 **{임대지표['이름']}** 평균을 보여드려요: "
                        f"공실률 {임대지표['공실률']:.1f}%, 1층 임대료 {임대지표['임대료_천원㎡']:.1f}천 원/㎡ ({임대지표['분기']}).")
                t = 시계열([(임대지표["이름"], f"{임대지표['이름']} 평균")] + ([("전국", "전국 평균")] if 임대지표["이름"] != "전국" else []))
                st.altair_chart(시계열_차트(t, "공실률", "소규모 상가 공실률 (%)", [주황, 회색]), width="stretch")

        st.subheader(f"연도별 개업 · 폐업 ({대학} 상권)")
        연 = pd.DataFrame({"개업": d.groupby(d["개업일"].dt.year).size(),
                          "폐업": d.groupby(d["종료일"].dt.year).size()}).loc[2010:오늘.year].fillna(0)
        연["순증감"] = 연["개업"] - 연["폐업"]
        연 = 연.reset_index(names="연도")
        a, b = st.columns(2)
        with a:
            긴 = 연.melt("연도", value_vars=["개업", "폐업"], var_name="구분", value_name="가게 수")
            st.altair_chart(alt.Chart(긴).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=40))
                            .encode(x=alt.X("연도:O", title=None), y=alt.Y("가게 수:Q"),
                                    color=alt.Color("구분:N", scale=alt.Scale(domain=["개업", "폐업"], range=[파랑, 빨강]),
                                                    legend=alt.Legend(orient="top", title=None)),
                                    tooltip=["연도", "구분", "가게 수"]).properties(height=260), width="stretch")
        with b:
            연["방향"] = np.where(연["순증감"] >= 0, "늘어남", "줄어듦")
            st.altair_chart(alt.Chart(연).mark_bar(cornerRadiusEnd=3)
                            .encode(x=alt.X("연도:O", title=None), y=alt.Y("순증감:Q", title="순증감 (개업 − 폐업)"),
                                    color=alt.Color("방향:N", scale=alt.Scale(domain=["늘어남", "줄어듦"], range=[파랑, 빨강]),
                                                    legend=alt.Legend(orient="top", title=None)),
                                    tooltip=["연도", "개업", "폐업", "순증감"]).properties(height=260), width="stretch")
        st.caption(f"※ {오늘.year}년은 {오늘.date()}까지의 값이에요. 순증감이 음수인 해는 상권이 줄어든 해예요.")

        왼, 오 = st.columns(2)
        with 왼:
            st.subheader("업종별 3년 생존율")
            업 = (학.groupby("세부업종", observed=True)["3년내폐업"]
                  .agg(가게수="size", 폐업률="mean").query("가게수 >= 20").reset_index())
            업["3년 생존율"] = 1 - 업["폐업률"]
            업["세부업종"] = 업["세부업종"].astype(str)
            평균선 = 1 - e.지역평균폐업률
            st.altair_chart(막대그래프(업, "세부업종", "3년 생존율", "3년 생존율 (2010년~ 개업, 20곳 이상 업종)",
                                     평균선, f"{지역} 평균 {평균선:.0%}"), width="stretch")
        with 오:
            st.subheader("지금 영업 중인 업종 구성")
            구성 = 영업중["세부업종"].astype(str).value_counts().head(12).rename_axis("세부업종").reset_index(name="가게 수")
            st.altair_chart(막대그래프(구성, "세부업종", "가게 수", "영업 중 가게 수 (상위 12개 업종)", 포맷=","), width="stretch")
            st.caption(f"영업 중인 세부 업종 {영업중['세부업종'].nunique()}종. 한두 업종에 몰릴수록 같은 손님을 두고 경쟁해요.")

        st.subheader(f"빈 점포 추정 목록 ({len(빈)}곳)")
        if len(빈):
            st.dataframe(빈.drop(columns=["위도", "경도"]), hide_index=True, width="stretch",
                         column_config={"면적": st.column_config.NumberColumn("면적(㎡)", format="%.0f")})
            c1, c2 = st.columns([1, 2])
            c1.download_button("⬇️ 빈 점포 목록 (CSV)", csv_바이트(빈), file_name=f"{대학}_빈점포추정.csv", mime="text/csv")
            c2.button("🏢 빈 점포에 맞는 업종 추천 보기", on_click=이동, args=(빈점페이지,))
        st.caption("※ 인허가가 필요 없는 업종(옷가게·편의점 등)이 들어온 자리는 빈 곳처럼 보일 수 있어 '추정'이에요.")

    else:
        표 = 대학_건강표()
        st.caption(f"지금 선택한 대학: **{대학}** · 3년 생존율은 2010년~ 개업해 3년 결과를 알 수 있는 가게 기준")
        st.subheader("상권 건강 종합 순위")
        순위 = 표.sort_values("종합 점수", ascending=False)
        보일표 = 순위[["대학", "종합 점수", "상권 3년 생존율", "순증감률", "빈 점포 비율", "영업 중 가게", "순증감", "빈 점포 추정"]]
        st.dataframe(보일표, hide_index=True, width="stretch",
                     column_config={"종합 점수": st.column_config.ProgressColumn("종합 점수", min_value=0, max_value=100, format="%d"),
                                    "상권 3년 생존율": st.column_config.NumberColumn(format="percent"),
                                    "순증감률": st.column_config.NumberColumn("최근1년 순증감률", format="percent"),
                                    "빈 점포 비율": st.column_config.NumberColumn(format="percent")})
        st.caption("종합 점수 = 3년 생존율 순위 · 최근 1년 순증감률 순위 · 빈 점포 비율 순위(적을수록 좋음)의 평균을 100점으로 환산.")

        st.subheader("3년 생존율: 대학가 vs 그 지역 전체")
        순서 = 표.sort_values("상권 3년 생존율", ascending=False)["대학"].tolist()
        긴표 = 표.melt(id_vars="대학", value_vars=["상권 3년 생존율", "지역 3년 생존율"], var_name="구분", value_name="생존율")
        y축 = alt.Y("대학:N", sort=순서, title=None)
        선 = (alt.Chart(표).mark_rule(color="#c8c8c8", strokeWidth=3)
             .encode(y=y축, x=alt.X("지역 3년 생존율:Q", scale=alt.Scale(zero=False, padding=20)), x2="상권 3년 생존율:Q"))
        점 = (alt.Chart(긴표).mark_point(filled=True, size=140, stroke="white", strokeWidth=2)
             .encode(y=y축, x=alt.X("생존율:Q", axis=alt.Axis(format="%"), scale=alt.Scale(zero=False, padding=20), title="3년 생존율"),
                     color=alt.Color("구분:N", scale=alt.Scale(domain=["상권 3년 생존율", "지역 3년 생존율"], range=[파랑, 회색]),
                                     legend=alt.Legend(orient="top", title=None)),
                     tooltip=["대학", "구분", alt.Tooltip("생존율:Q", format=".1%")]))
        st.altair_chart((선 + 점).properties(height=alt.Step(34)), width="stretch")
        st.caption("파란 점이 회색 점보다 오른쪽이면 그 대학가가 지역 평균보다 오래 버티는 상권이에요. 점 그래프라서 축을 0이 아닌 곳에서 시작했어요.")

        st.subheader("같은 조건으로 진단하면? (대학가 중심 자리)")
        비교 = 비교자료()
        시나 = pd.DataFrame([{"대학": x["대학"], "시나리오": k, "폐업확률": v,
                             "등급": x.get("진단등급", {}).get(k, "")} for x in 비교 for k, v in x["진단"].items()])
        시나리오들 = list(dict.fromkeys(시나["시나리오"]))
        st.altair_chart(
            alt.Chart(시나).mark_bar(cornerRadiusEnd=3, size=8)
            .encode(y=alt.Y("대학:N", sort=순서, title=None), yOffset="시나리오:N",
                    x=alt.X("폐업확률:Q", axis=alt.Axis(format="%"), title="3년 내 폐업확률"),
                    color=alt.Color("시나리오:N", scale=alt.Scale(domain=시나리오들, range=[파랑, 주황, 청록][:len(시나리오들)]),
                                    legend=alt.Legend(orient="top", title=None)),
                    tooltip=["대학", "시나리오", alt.Tooltip("폐업확률:Q", format=".1%"), "등급"]).properties(height=420),
            width="stretch")
        st.caption("등급은 각 대학이 속한 지역 안에서의 상대 등급이라, 막대 길이(확률)와 등급이 대학마다 조금씩 다를 수 있어요.")

        st.subheader("대학가별 위험 업종 · 안전 업종 (3년 내 폐업률, 가게 20곳 이상)")
        rows = [{"대학": x["대학"],
                 "위험 업종 Top 3": ", ".join(f"{r['세부업종']}({r['폐업률']:.0%})" for r in x["위험업종"]),
                 "안전 업종 Top 3": ", ".join(f"{r['세부업종']}({r['폐업률']:.0%})" for r in x["안전업종"])} for x in 비교]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

        if reb:
            st.subheader("부동산원 조사 대학 상권 공실률 비교")
            t = 시계열([(v["상권"], f"{k} ({v['상권']})") for k, v in reb["대학상권"].items()] + [("전국", "전국 평균")])
            st.altair_chart(시계열_차트(t, "공실률", "소규모 상가 공실률 (%)", [파랑, 주황, 청록, 노랑, 회색]), width="stretch")
            st.caption(f"9곳 중 4곳만 한국부동산원 조사 상권이 있어요. {reb['주의']}.")

        with st.expander("전체 숫자 표 / CSV"):
            st.dataframe(표, hide_index=True, width="stretch")
            st.download_button("⬇️ 9개 대학 비교표 (CSV)", csv_바이트(표), file_name="9개대학_상권비교.csv", mime="text/csv")

# =====================================================================
# ② 창업 진단
# =====================================================================
elif 페이지 == 진단페이지:
    st.header(f"② {대학} 상권 창업 진단")
    st.caption("예비 창업자를 위한 화면이에요. 자리 → 업종·면적 → AI 진단 → 월세 감당 진단 → 리포트 순서로 진행해요.")
    st.subheader("1. 창업 계획 입력")
    왼, 오 = st.columns([1.2, 1])
    with 왼:
        st.markdown("**지도에서 가게를 열 자리를 클릭하세요.**")
        점 = st.session_state.get("점")
        m = 기본_지도(17, 위치=list(점) if 점 else None)
        if 점:
            folium.Marker(점, icon=folium.Icon(color="red", icon="star")).add_to(m)
        결과 = st_folium(m, height=420, use_container_width=True, returned_objects=["last_clicked"], key="진단지도")
        if 결과 and 결과.get("last_clicked"):
            새점 = (결과["last_clicked"]["lat"], 결과["last_clicked"]["lng"])
            if 새점 != 점:
                st.session_state["점"] = 새점
                st.rerun()
    with 오:
        업종표 = e.업종표.copy()
        대분류들 = [x for x in ["일반음식점", "휴게음식점", "제과점", "미용실", "노래방", "PC방", "헬스장"]
                if x in set(업종표["대분류"])]
        기본업종 = st.session_state.get("추천업종")
        기본대 = 업종표.set_index("세부업종").loc[기본업종, "대분류"] if 기본업종 in set(업종표["세부업종"]) else 대분류들[0]
        대 = st.selectbox("업종 (대분류)", 대분류들, index=대분류들.index(기본대))
        세부들 = 업종표.loc[업종표["대분류"] == 대].sort_values("가게수", ascending=False)["세부업종"].tolist()
        세 = st.selectbox("세부 업종", 세부들, index=세부들.index(기본업종) if 기본업종 in 세부들 else 0)
        보통면적 = float(업종표.set_index("세부업종").loc[세, "면적중앙"])
        면적 = st.number_input("가게 면적 (㎡)", min_value=3.0, max_value=1000.0,
                             value=float(st.session_state.get("추천면적") or round(보통면적)), step=1.0)
        st.caption(f"약 {면적 / 3.3058:.1f}평 · {지역} {세} 보통 면적은 {보통면적:.0f}㎡")
        if 점:
            안 = e.구역_이름(*점)
            st.info(f"📍 선택한 자리: {가까운_주소(*점) or f'{점[0]:.5f}, {점[1]:.5f}'} "
                    + (f"({대학} 상권 · {안})" if 안 else f"({대학} 상권 밖 — 진단은 가능해요)"))
        진단 = st.button("🔍 진단하기", type="primary", disabled=점 is None, width="stretch")
        if 점 is None:
            st.caption("먼저 지도에서 자리를 골라주세요.")

    if 진단:
        st.session_state["진단"] = {"점": 점, "세부업종": 세, "면적": 면적}
        st.session_state["리포트받음"] = False

    입력 = st.session_state.get("진단")
    if 입력:
        lat, lon = 입력["점"]
        with st.spinner("AI가 진단하는 중..."):
            v = e.변수_계산(lat, lon, 입력["세부업종"], 입력["면적"])
            p = e.예측(v)
            등급, 색 = e.등급(p)
            이유, 보통 = e.위험_이유(v)
            이력 = e.자리_이력(lat, lon)
            배지 = e.자리_경고(lat, lon, 입력["세부업종"], v["대분류"])
            경쟁 = e.주변_가게(lat, lon, 300, 입력["세부업종"])
            업종평균 = float(e.업종표.set_index("세부업종").loc[입력["세부업종"], "폐업률"])

        st.divider()
        st.subheader("2. AI 진단 결과")
        a, b = st.columns([1, 1.6])
        a.markdown(f"""<div style="border-left:6px solid {색};padding:10px 16px;background:#fafafa;border-radius:6px">
            <div style="font-size:15px;color:#666">{입력['세부업종']} · {입력['면적']:.0f}㎡</div>
            <div style="font-size:30px;font-weight:700;color:{색}">{e.등급아이콘[e.등급번호(p)]} {등급}</div>
            <div style="font-size:14px;color:#444">3년 안에 문 닫을 확률 <b>{퍼센트(p)}</b> · {순위글(p)}</div>
            <div style="font-size:13px;color:#666">{지역} {입력['세부업종']} 평균 폐업률 {퍼센트(업종평균)}
            ({(p - 업종평균) * 100:+.1f}%p)</div></div>""", unsafe_allow_html=True)
        with b:
            st.markdown(게이지(p, 업종평균), unsafe_allow_html=True)
        if 배지:
            st.markdown(배지_HTML(배지), unsafe_allow_html=True)
        with st.expander("ℹ️ 5단계 등급은 어떻게 정했나요?"):
            st.markdown(f"{지역} 평가용 가게 {e.평가수:,}곳을 AI 위험도 순으로 **5등분**했어요. "
                        "확률 숫자 자체보다 '같은 지역 가게들 사이에서 어느 쪽인가'가 더 믿을 만하기 때문이에요. "
                        "아래처럼 등급이 높을수록 **실제로** 더 많이 문을 닫았어요.")
            gt = pd.DataFrame(e.등급표)
            st.altair_chart(alt.Chart(gt).mark_bar(cornerRadiusEnd=4)
                            .encode(x=alt.X("등급:N", sort=e.등급이름, title=None, axis=alt.Axis(labelAngle=0)),
                                    y=alt.Y("실제폐업률:Q", axis=alt.Axis(format="%"), title="실제 3년 내 폐업률"),
                                    color=alt.Color("등급:N", scale=alt.Scale(domain=e.등급이름, range=e.등급색), legend=None),
                                    tooltip=["등급", alt.Tooltip("실제폐업률:Q", format=".1%"), "가게수"]).properties(height=220),
                            width="stretch")
            st.caption("자리 경고 배지는 등급과 별개로, 같은 자리에서 같은 업종이 문을 닫은 기록이 있으면 표시돼요.")

        st.write("")
        탭 = st.tabs(["🔍 왜 이런 결과?", "💰 월세 감당 진단", "🔄 대안 추천", "📄 컨설팅 리포트"],
                     key="진단탭", on_change="rerun")
        with 탭[0]:
            # ---- 위험 이유 ----
            st.markdown("##### 어떤 요인이 위험을 높이고 낮추나요?")
            이유표 = pd.DataFrame([{"요인": r["요인"], "영향": r["영향"]} for r in 이유])
            이유표["방향"] = np.where(이유표["영향"] > 0, "위험을 높임", "위험을 낮춤")
            st.altair_chart(
                alt.Chart(이유표).mark_bar(cornerRadiusEnd=4, size=16)
                .encode(y=alt.Y("요인:N", sort=alt.EncodingSortField("영향", op="sum", order="descending"), title=None),
                        x=alt.X("영향:Q", title="폐업확률에 주는 영향 (%p)", axis=alt.Axis(format="+%")),
                        color=alt.Color("방향:N", scale=alt.Scale(domain=["위험을 높임", "위험을 낮춤"], range=[빨강, 파랑]),
                                        legend=alt.Legend(orient="top", title=None)),
                        tooltip=["요인", alt.Tooltip("영향:Q", format="+.1%")])
                + alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#999").encode(x="x:Q"), width="stretch")

            문장 = []
            for r in 이유:
                if abs(r["영향"]) < 0.01:          # 1%p 미만은 잡음으로 보고 생략
                    continue
                방향 = "높이고" if r["영향"] > 0 else "낮추고"
                if r["요인"] == "주변 경쟁 가게 수":
                    설명 = f"반경 300m 안 같은 업종 {v['동종_300m']}곳 ({지역}의 같은 업종 가게는 보통 {보통['동종_300m']:.0f}곳)"
                elif r["요인"] == "최근 1년 주변 같은 업종 폐업":
                    설명 = f"최근 1년 반경 300m에서 같은 업종 {v['최근1년_동종폐업_300m']}곳 폐업 (보통 {보통['최근1년_동종폐업_300m']:.0f}곳)"
                elif r["요인"].startswith("가게 규모"):
                    설명 = (f"면적 {v['면적']:.0f}㎡ (같은 업종 보통 {r['보통 값']['면적']:.0f}㎡). 면적은 그 자체보다 "
                           "투입 자본·진입장벽을 대신 보여주는 값이에요")
                elif r["요인"] == "주변 상권 규모":
                    설명 = f"반경 300m 안 영업 중인 가게 {v['전체가게_300m']}곳 (보통 {보통['전체가게_300m']:.0f}곳)"
                elif v["같은자리_이전폐업수"] == 0:
                    설명 = "이 자리에서 문 닫은 가게 기록이 없어요 (처음 들어가는 자리)"
                else:
                    설명 = (f"이 자리에서 지금까지 {v['같은자리_이전폐업수']}곳이 문을 닫았고, "
                           f"그중 {v['같은자리_3년내폐업수']}곳은 3년도 못 버팀"
                           + (" · 대형 상가 건물" if v["대형상가"] else ""))
                문장.append(f"- **{r['요인']}** 요인이 위험을 **{abs(r['영향']) * 100:.1f}%p {방향}** 있어요 — {설명}")
            st.markdown("\n".join(문장) if 문장 else "- 특별히 두드러지는 위험 요인이 없어요.")

            x, y = st.columns(2)
            with x.expander(f"🏚️ 이 자리를 거쳐 간 가게들 ({len(이력)}곳)"):
                if len(이력):
                    st.dataframe(이력.assign(개업일=이력["개업일"].dt.date, 종료일=이력["종료일"].dt.date),
                                 hide_index=True, width="stretch")
                else:
                    st.write("이 자리에는 기록된 가게가 없어요. (처음 들어가는 자리)")
            with y.expander(f"🏪 반경 300m 같은 업종 가게 ({len(경쟁)}곳)"):
                st.dataframe(경쟁.assign(개업일=경쟁["개업일"].dt.date)[["사업장명", "상태", "거리(m)", "개업일", "면적"]],
                             hide_index=True, width="stretch")

        with 탭[1]:
            # ---- 월세 감당 진단 ----
            st.markdown("##### 이 월세로 버틸 수 있을까?")
            st.caption("AI 예측이 아닌 손익 계산이에요. 값은 예시 기본값이니 실제 계약 조건으로 바꿔 넣으세요. (단위: 만 원 / 월)")
            추정월세 = round(임대지표["임대료_천원㎡"] * 입력["면적"] / 10) if 임대지표 else 100
            if 임대지표:
                st.markdown(f"참고: **{임대지표['이름']}** 1층 평균 임대료 {임대지표['임대료_천원㎡']:.1f}천 원/㎡ "
                            f"({'대학 상권 조사값' if 임대지표['범위'] == '상권' else 임대지표['범위'] + ' 평균'}, {임대지표['분기']}) "
                            f"→ {입력['면적']:.0f}㎡면 **월 약 {추정월세:,}만 원** · 공실률 {임대지표['공실률']:.1f}%")
            k = f"{입력['세부업종']}_{입력['면적']:.0f}_{lat:.5f}"          # 진단이 바뀌면 입력칸 기본값도 바뀌도록
            c1, c2, c3, c4 = st.columns(4)
            월세 = c1.number_input("월세", 0, 5000, int(추정월세), 5, key=f"월세_{k}")
            관리비 = c2.number_input("관리비", 0, 1000, int(round(추정월세 * 0.1)), 5, key=f"관리비_{k}")
            인건비 = c3.number_input("직원 인건비 (사장 본인 제외)", 0, 5000, 0, 10, key=f"인건비_{k}")
            기타 = c4.number_input("기타 고정비 (공과금·통신·보험 등)", 0, 2000, 30, 5, key=f"기타_{k}")
            c1, c2, c3 = st.columns(3)
            원가율 = c1.slider("원가율 (매출 중 재료비 등 비율)", 0.0, 0.8, core.원가율_기본.get(v["대분류"], 0.3), 0.01,
                             key=f"원가_{k}", help="업종별 예시값이에요. 카드수수료·포장재도 여기에 넣어도 돼요.")
            예상매출 = c2.number_input("예상 월매출 (모르면 비워두세요)", 0, 100000, value=None, step=50,
                                   key=f"매출_{k}", placeholder="예: 1500")
            초기투자 = c3.number_input("초기 투자금 (인테리어·설비·권리금)", 0, 100000, core.창업비용_평균, 100, key=f"투자_{k}",
                                   help="기본값은 소상공인 평균 창업비용 8,300만 원 (보증금은 돌려받으니 제외)")
            월 = core.월세_진단(월세, 관리비, 인건비, 기타, 원가율, 예상매출 or None, 초기투자, p)
            월["입력"] = {"월세": 월세, "관리비": 관리비, "인건비": 인건비, "기타": 기타, "원가율": 원가율,
                        "예상매출": 예상매출, "초기투자": 초기투자}
            if 탭[1].open:
                st.session_state["월세확인"] = True

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("월 고정비", 만원(월["월고정비"]))
            c2.metric("손익분기 월매출", 만원(월["손익분기_월매출"]), help="이만큼 팔아야 적자가 아님",
                      delta=f"하루 {월['손익분기_일매출']:,.0f}만 원 (26일 영업)", delta_color="off", delta_arrow="off")
            if 월.get("예상_월이익") is not None:
                c3.metric("예상 월이익", 만원(월["예상_월이익"]), help="사장 본인 몫(인건비)이 포함된 금액이에요",
                          delta=f"월세 = 매출의 {퍼센트(월['월세_매출비중'])}", delta_color="red" if 월["월세_매출비중"] > 0.15 else "off", delta_arrow="off")
                c4.metric("투자금 회수 기간", f"{월['회수개월']:.0f}개월" if 월.get("회수개월") else "회수 어려움")
            else:
                c3.metric("예상 월이익", "매출 입력 필요")
                c4.metric("3년 내 폐업 시 기대손실", 만원(월["기대손실"]))

            if 월.get("예상_월이익") is None:
                판정 = "손익분기만 계산 (예상 매출 미입력)"
                st.info(f"이 조건이면 매달 **{만원(월['손익분기_월매출'])}** 이상 팔아야 적자가 아니에요. 예상 월매출을 넣으면 이익과 회수 기간도 계산해 드려요.")
            elif 월["예상_월이익"] <= 0:
                판정 = "감당 어려움 (적자)"
                st.error(f"예상 매출로는 매달 **{만원(-월['예상_월이익'])} 적자**예요. 월세·인건비를 줄이거나 다른 자리를 검토하세요.")
            elif 월["월세_매출비중"] > 0.15 or (월.get("회수개월") or 999) > 36:
                판정 = "빠듯함 (주의)"
                st.warning(f"흑자지만 월세가 매출의 {퍼센트(월['월세_매출비중'])}이고 투자금 회수에 {월['회수개월']:.0f}개월 걸려요. "
                           "보통 월세는 매출의 10~15% 이하, 회수는 3년(36개월) 안이 안전권이에요.")
            else:
                판정 = "감당 가능"
                st.success(f"월세가 매출의 {퍼센트(월['월세_매출비중'])}, 투자금 회수 {월['회수개월']:.0f}개월로 감당 가능한 수준이에요.")
            st.markdown(f"- **3년 내 폐업 시 기대손실 {만원(월['기대손실'])}** = AI 폐업확률 {퍼센트(p)} × "
                        f"(초기 투자 {만원(초기투자)} + 평균 폐업비용 {만원(core.폐업비용_평균)})")

            최대매출 = max(월["손익분기_월매출"] * 2, (예상매출 or 0) * 1.4)
            매출축 = np.linspace(0, 최대매출, 60)
            손익 = pd.DataFrame({"월매출": 매출축, "월이익": 매출축 * (1 - 원가율) - 월["월고정비"]})
            점들 = pd.DataFrame([{"월매출": 월["손익분기_월매출"], "월이익": 0, "이름": "손익분기"}]
                               + ([{"월매출": 예상매출, "월이익": 월["예상_월이익"], "이름": "내 예상 매출"}] if 예상매출 else []))
            st.altair_chart(
                alt.Chart(손익).mark_line(strokeWidth=2, color=파랑)
                .encode(x=alt.X("월매출:Q", title="월매출 (만 원)"), y=alt.Y("월이익:Q", title="월이익 (만 원)"),
                        tooltip=[alt.Tooltip("월매출:Q", format=",.0f"), alt.Tooltip("월이익:Q", format=",.0f")])
                + alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=회색, strokeDash=[4, 4]).encode(y="y:Q")
                + alt.Chart(점들).mark_point(size=110, filled=True, stroke="white", strokeWidth=2)
                .encode(x="월매출:Q", y="월이익:Q",
                        color=alt.Color("이름:N", scale=alt.Scale(domain=["손익분기", "내 예상 매출"], range=[주황, 빨강]),
                                        legend=alt.Legend(orient="top", title=None)),
                        tooltip=["이름", alt.Tooltip("월매출:Q", format=",.0f"), alt.Tooltip("월이익:Q", format=",.0f")])
                .properties(height=260), width="stretch")

        with 탭[2]:
            # ---- 대안 추천 ----
            st.markdown("##### 더 안전한 업종 · 더 안전한 자리")
            x, y = st.columns(2)
            대업 = e.대안_업종(lat, lon, 입력["면적"], 기준업종=입력["세부업종"])
            대업 = 대업[대업["세부업종"] != 입력["세부업종"]].reset_index(drop=True)
            대입 = e.대안_입지(입력["세부업종"], 입력["면적"], 후보_자리(대학))
            고른 = []
            for r in 대입.itertuples():           # 서로 50m 이상 떨어진 자리만 3곳
                if all(core.거리_m(r.위도, r.경도, q.위도, q.경도) >= 50 for q in 고른):
                    고른.append(r)
                if len(고른) == 3:
                    break
            with x:
                st.markdown(f"**같은 자리라면 이 업종이 더 안전해요** "
                            f"({core.업종_계열(v['대분류'])} 계열 · 면적 {입력['면적']:.0f}㎡ 기준)")
                더나음 = 대업[대업["폐업확률"] < p]
                for i, r in enumerate(더나음.head(3).itertuples(), 1):
                    st.markdown(f"{i}. **{r.세부업종}** ({r.대분류}) — {e.등급(r.폐업확률)[0]} · 폐업확률 {퍼센트(r.폐업확률)} "
                                f"({(r.폐업확률 - p) * 100:+.1f}%p), 주변 동종 {r._4}곳")
                if 더나음.empty:
                    st.markdown("같은 계열·비슷한 면적에서 지금 업종보다 안전한 업종이 없어요. 업종보다 **자리**를 바꾸는 쪽을 검토해 보세요.")
                st.download_button("⬇️ 대안 업종 전체 표 (CSV)",
                                   csv_바이트(대업.assign(폐업확률=대업["폐업확률"].round(4))),
                                   file_name=f"{대학}_대안업종_{입력['세부업종']}.csv", mime="text/csv")
            with y:
                st.markdown(f"**{입력['세부업종']}을(를) 하신다면 이 자리들이 더 안전해요** ({대학} 상권 안)")
                for i, r in enumerate(고른, 1):
                    st.markdown(f"{i}. {r.주소 or '주소 미상'} — {e.등급(r.폐업확률)[0]} · 폐업확률 {퍼센트(r.폐업확률)} "
                                f"({(r.폐업확률 - p) * 100:+.1f}%p)")
                st.download_button("⬇️ 대안 입지 상위 30곳 (CSV)",
                                   csv_바이트(대입.head(30)[["주소", "위도", "경도", "폐업확률", "주변 동종(300m)", "같은자리 이전폐업"]]
                                             .assign(폐업확률=lambda t: t["폐업확률"].round(4))),
                                   file_name=f"{대학}_대안입지_{입력['세부업종']}.csv", mime="text/csv")
                if 탭[2].open:
                    m2 = 기본_지도(16)
                    folium.Marker([lat, lon], tooltip="내가 고른 자리", icon=folium.Icon(color="red", icon="star")).add_to(m2)
                    for i, r in enumerate(고른, 1):
                        folium.Marker([r.위도, r.경도], tooltip=f"추천 {i}: {퍼센트(r.폐업확률)}",
                                      icon=folium.DivIcon(html=f'<div style="background:{파랑};color:white;border-radius:50%;'
                                                               f'width:22px;height:22px;text-align:center;font-weight:700;'
                                                               f'line-height:22px">{i}</div>')).add_to(m2)
                    st_folium(m2, height=300, use_container_width=True, returned_objects=[], key="추천지도")

        # ---- 리포트 (예시 앱 DCX 3.0처럼 HTML 보고서 내보내기) ----
        d = 상권_데이터(대학)
        학 = 학습구간(d)
        업학 = 학[학["세부업종"].astype(str) == 입력["세부업종"]]
        작년 = e.오늘 - pd.DateOffset(years=1)
        상권 = {"영업중": int((~d["문닫음"]).sum()), "개업": int((d["개업일"] > 작년).sum()),
               "폐업": int((d["종료일"] > 작년).sum()), "빈점포": len(빈점포(대학)),
               "생존율": 1 - 학["3년내폐업"].mean(),
               "업종생존": f"{퍼센트(1 - 업학['3년내폐업'].mean())} ({len(업학)}곳 기준)" if len(업학) >= 20 else None}
        주소 = 가까운_주소(lat, lon)
        R = {"입력": 입력, "v": v, "p": p, "등급": 등급, "색": 색, "순위": 순위글(p), "업종평균": 업종평균,
             "배지": 배지, "이유": 이유, "보통": 보통, "문장": 문장, "이력": 이력, "경쟁": 경쟁,
             "대안업종": 대업, "대안입지": [(r.주소, r.폐업확률) for r in 고른],
             "구역": e.구역_이름(lat, lon), "대학": 대학, "AUC": 랜포["AUC"], "주소": 주소,
             "보통면적": float(e.업종표.set_index("세부업종").loc[입력["세부업종"], "면적중앙"]),
             "상권": 상권, "임대지표": 임대지표, "월세": 월, "월세판정": 판정, "기대손실": 월["기대손실"],
             "일시": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
             "번호": dt.datetime.now().strftime("%Y%m%d-%H%M%S")}
        with 탭[3]:
            st.markdown("##### 전문 컨설팅 리포트")
            st.markdown("표지·한 장 요약부터 경쟁 현황, 자리 이력, AI 진단 상세, 손익, 대안, 실행 체크리스트, 방법론까지 "
                        "**10개 항목**으로 정리한 리포트예요.")
            html = 리포트_HTML(R)
            st.download_button("📥 컨설팅 리포트 내려받기 (HTML)", html.encode("utf-8"),
                               file_name=f"{대학}상권_컨설팅리포트_{입력['세부업종']}.html", mime="text/html",
                               type="primary", on_click=lambda: st.session_state.update(리포트받음=True))
            st.caption("내려받은 파일을 브라우저로 열고 '인쇄 → PDF로 저장'하면 PDF로도 만들 수 있어요.")
            with st.expander("리포트 미리보기"):
                st.iframe(html, height=1000)

# =====================================================================
# ③ 빈 점포 업종 추천
# =====================================================================
elif 페이지 == 빈점페이지:
    st.header(f"③ {대학} 상권 빈 점포 업종 추천")
    st.caption("건물주·공인중개사를 위한 화면이에요. 비어 있는 점포에 **어떤 업종을 받아야 오래 버틸지** 거꾸로 추천해요.")
    빈 = 빈점포(대학)
    if 빈.empty:
        st.info(f"{대학} 상권에서 최근 2년 안에 비게 된 점포를 찾지 못했어요. ② 창업 진단에서 원하는 자리를 직접 진단해 보세요.")
        st.stop()

    st.subheader(f"1. 빈 점포 고르기 (추정 {len(빈)}곳)")
    이름들 = [f"{i + 1}. {r.주소 or '주소 미상'} · 전 {r._4} · {r.폐업일} 폐업 · 이 자리 폐업 {r._9}회"
            for i, r in enumerate(빈.itertuples())]
    왼, 오 = st.columns([1.2, 1])
    if "빈점_요청" in st.session_state:          # 지도에서 번호를 누르면 → 목록 선택을 그 번호로 바꾼다
        st.session_state["빈점"] = st.session_state.pop("빈점_요청")
    with 오:
        고름 = st.selectbox("빈 점포 (지도에서 번호를 눌러도 골라져요)", range(len(빈)), format_func=lambda i: 이름들[i], key="빈점")
        r = 빈.iloc[고름]
        기본면적 = float(r["면적"]) if pd.notna(r["면적"]) and r["면적"] > 0 else 33.0
        면적 = st.number_input("점포 면적 (㎡)", 3.0, 1000.0, float(round(기본면적)), 1.0, key=f"빈면적_{고름}",
                             help="기본값은 마지막 가게의 신고 면적이에요.")
        st.markdown(f"""<div style="background:#f6f8fb;border-radius:8px;padding:10px 14px;font-size:14px">
            📍 <b>{r['주소'] or '주소 미상'}</b><br>마지막 가게: {r['마지막 가게']} ({r['마지막 업종']}) · {r['폐업일']} 폐업
            · 비어 있은 지 {'1개월 미만' if r['비어 있은 개월'] < 1 else f"약 {r['비어 있은 개월']}개월"}<br>이 자리에서 문 닫은 가게: {r['이 자리 폐업 횟수']}곳</div>""",
                    unsafe_allow_html=True)
    with 왼:
        m = 기본_지도(16)
        for i, q in enumerate(빈.itertuples()):
            선택 = i == 고름
            folium.Marker([q.위도, q.경도], tooltip=f"클릭해서 선택 · {이름들[i]}", z_index_offset=1000 if 선택 else 0,
                          icon=folium.DivIcon(icon_size=(26, 26), icon_anchor=(13, 13), html=f'<div style="background:{"#191919" if 선택 else "#dc3c3d"};color:white;'
                                                   f'border-radius:50%;width:{26 if 선택 else 20}px;height:{26 if 선택 else 20}px;'
                                                   f'text-align:center;font-size:11px;font-weight:700;line-height:{26 if 선택 else 20}px;'
                                                   f'border:2px solid white">{i + 1}</div>')).add_to(m)
        클릭 = st_folium(m, height=380, use_container_width=True, returned_objects=["last_object_clicked"],
                       key=f"빈점지도_{고름}")
        눌린 = (클릭 or {}).get("last_object_clicked")
        if 눌린:
            거리 = core.거리_m(눌린["lat"], 눌린["lng"], 빈["위도"].values, 빈["경도"].values)
            가까운 = int(np.argmin(거리))
            if 거리[가까운] < 15 and 가까운 != 고름:
                st.session_state["빈점_요청"] = 가까운
                st.rerun()
        st.caption("빨간 번호를 누르면 그 점포가 선택돼요 · 검은 원 = 지금 고른 빈 점포")

    lat, lon = float(r["위도"]), float(r["경도"])
    with st.spinner("이 자리에 모든 업종을 넣어 보는 중..."):
        후보 = e.대안_업종(lat, lon, 면적)
        후보["등급"] = [e.등급(x)[0] for x in 후보["폐업확률"]]
        후보["원가율"] = 후보["대분류"].map(core.원가율_기본).fillna(0.3)
        추정월세 = round(임대지표["임대료_천원㎡"] * 면적 / 10) if 임대지표 else None
        if 추정월세:
            후보["월세만 버는 데 필요한 월매출(만 원)"] = (추정월세 / (1 - 후보["원가율"])).round(0)
        def 같은업종_경고(s, 대):
            같은 = [k for k, t in e.자리_경고(lat, lon, s, 대) if t.startswith("이 자리에서")]
            if not 같은:
                return ""
            return ("⛔ " if 같은[0] == "위험" else "⚠️ ") + "이 자리에서 같은 업종 폐업 기록"
        후보["자리 경고"] = [같은업종_경고(s, 대) for s, 대 in zip(후보["세부업종"], 후보["대분류"])]
        이력 = e.자리_이력(lat, lon)

    st.subheader(f"2. 이 자리에서 오래 버틸 업종 Top {min(5, len(후보))}")
    st.caption(f"면적 {면적:.0f}㎡에 맞는 업종(보통 면적의 0.5~2배)만 넣어 봤어요. 등급은 {지역} 가게 중 상대 위치예요.")
    for col, rr in zip(st.columns(5), 후보.head(5).itertuples()):
        g = e.등급번호(rr.폐업확률)
        col.markdown(f"""<div style="border:1px solid #e5e5e5;border-top:5px solid {e.등급색[g]};border-radius:8px;padding:10px 12px;min-height:150px">
            <div style="font-size:12px;color:#666">{rr.대분류}</div><div style="font-weight:700;font-size:17px">{rr.세부업종}</div>
            <div style="color:{e.등급색[g]};font-weight:700">{rr.등급}</div>
            <div style="font-size:13px">폐업확률 {퍼센트(rr.폐업확률)}<br>주변 동종 {rr._4}곳</div>
            <div style="font-size:12px;color:#c62828">{후보.loc[rr.Index, '자리 경고']}</div></div>""",
                     unsafe_allow_html=True)

    st.write("")
    최선등급 = e.등급번호(후보.iloc[0]["폐업확률"])
    if 최선등급 >= 3:
        st.warning(f"이 자리는 {면적:.0f}㎡로 어떤 업종을 넣어도 '{e.등급이름[최선등급]}' 이상이에요. 자리 자체의 위험(작은 면적·잦은 폐업 이력 등)이 커서, "
                   "업종보다 임대 조건(월세 인하·렌트프리)이나 점포 합치기 같은 방법을 먼저 검토해 보세요.")
    if (후보.head(5)["자리 경고"] != "").any():
        st.caption("⚠️/⛔ 표시 업종은 이 자리에서 같은 업종이 이미 문을 닫은 기록이 있어요. 순위가 높아도 실패 이유를 먼저 확인하세요.")

    st.subheader("3. 전체 업종 비교")
    st.altair_chart(
        alt.Chart(후보).mark_bar(cornerRadiusEnd=4)
        .encode(y=alt.Y("세부업종:N", sort="x", title=None),
                x=alt.X("폐업확률:Q", axis=alt.Axis(format="%"), title="3년 내 폐업확률 (이 자리 · 이 면적)"),
                color=alt.Color("등급:N", scale=alt.Scale(domain=e.등급이름, range=e.등급색), legend=alt.Legend(orient="top", title=None)),
                tooltip=["세부업종", "대분류", alt.Tooltip("폐업확률:Q", format=".1%"), "등급", "주변 동종(300m)"])
        .properties(height=alt.Step(22)), width="stretch")
    if len(후보) > 5:
        피할 = 후보.tail(3).iloc[::-1]
        st.markdown("**피하는 게 좋은 업종**: " + ", ".join(f"{s} ({퍼센트(q)}, {g})" for s, q, g in
                                                     zip(피할["세부업종"], 피할["폐업확률"], 피할["등급"])))

    if 추정월세:
        st.subheader("4. 월세 부담")
        st.markdown(f"{임대지표['이름']} 1층 평균 임대료({임대지표['임대료_천원㎡']:.1f}천 원/㎡)로 계산하면 이 점포 월세는 "
                    f"**약 {추정월세:,}만 원**이에요. 업종마다 원가율이 달라서, 월세만 벌어 내는 데 필요한 매출도 달라요.")
        st.dataframe(후보[["세부업종", "등급", "원가율", "월세만 버는 데 필요한 월매출(만 원)", "자리 경고"]].head(10),
                     hide_index=True, width="stretch",
                     column_config={"원가율": st.column_config.NumberColumn(format="percent")})
        st.caption("공실이 길어지면 월세를 낮추거나 렌트프리(무상 임대 기간)를 주고 '오래 버틸 업종'을 받는 편이 "
                   "잦은 폐업·재공실보다 건물 가치에 유리할 수 있어요.")

    with st.expander(f"🏚️ 이 자리를 거쳐 간 가게들 ({len(이력)}곳)"):
        st.dataframe(이력.assign(개업일=이력["개업일"].dt.date, 종료일=이력["종료일"].dt.date), hide_index=True, width="stretch")

    c1, c2 = st.columns([1, 2])
    c1.download_button("⬇️ 이 점포 업종 추천표 (CSV)",
                       csv_바이트(후보.drop(columns=["원가율"]).assign(폐업확률=후보["폐업확률"].round(4))),
                       file_name=f"{대학}_빈점포{고름 + 1}_업종추천.csv", mime="text/csv")

    def 진단으로():
        st.session_state.update(점=(lat, lon), 추천업종=후보.iloc[0]["세부업종"], 추천면적=면적, 페이지=진단페이지)
        st.session_state.pop("진단", None)
    c2.button(f"🔍 1위 업종({후보.iloc[0]['세부업종']})으로 이 자리 자세히 진단하기", on_click=진단으로, type="primary")

# =====================================================================
# ④ 데이터·모델
# =====================================================================
elif 페이지 == 모델페이지:
    st.header(f"④ 데이터 · AI 모델 — {대학} ({지역} 데이터)")
    보기 = st.radio("보기", ["📊 데이터 탐색 (EDA)", "🤖 AI 모델"], horizontal=True, label_visibility="collapsed")

    if 보기.endswith("(EDA)"):
        E = e.EDA
        st.caption("모델을 만들기 전에 데이터를 살펴본 결과예요 (탐색적 데이터 분석, EDA). "
                   "모두 2010년~ 개업해 3년 결과를 알 수 있는 가게 기준이에요.")
        c1, c2, c3 = st.columns(3)
        c1.metric("학습에 쓴 가게", f"{E['가게수']:,}곳")
        c2.metric("3년 안에 문 닫은 비율", 퍼센트(E["전체폐업률"]))
        c3.metric("면적 빈칸이라 뺀 기록", f"{e.면적빈칸:,}곳", help="면적이 빈 기록은 폐업률이 비정상적으로 높아 데이터 누수 방지를 위해 제외")
        평균 = E["전체폐업률"]

        def 구간차트(키, 제목, 해석):
            t = pd.DataFrame(E[키])
            t["구간"] = t["구간"].astype(str)
            st.markdown(f"**{제목}**")
            st.altair_chart(막대그래프(t, "구간", "폐업률", "3년 내 폐업률", 평균, f"평균 {평균:.0%}",
                                     정렬=list(t["구간"])), width="stretch")
            st.caption(해석)

        왼, 오 = st.columns(2)
        with 왼:
            t = pd.DataFrame(E["대분류"])
            st.markdown("**업종(대분류)별 3년 내 폐업률**")
            st.altair_chart(막대그래프(t, "대분류", "폐업률", "3년 내 폐업률", 평균, f"평균 {평균:.0%}"), width="stretch")
            st.caption("PC방·카페·제과점처럼 진입이 쉬운 업종일수록 3년을 못 버티는 비율이 높아요.")
        with 오:
            면 = pd.DataFrame(E["면적"])
            구간차트("면적", "가게 면적별 3년 내 폐업률",
                   f"가장 작은 구간 {면.iloc[0]['폐업률']:.0%} → 가장 큰 구간 {면.iloc[-1]['폐업률']:.0%}. "
                   "면적은 원인이라기보다 투입 자본·진입장벽을 대신 보여주는 값(대리 변수)이에요. "
                   "작게 시작하면 쉽게 열고 쉽게 닫아요.")

        왼, 오 = st.columns(2)
        with 왼:
            동 = pd.DataFrame(E["동종_300m"])
            구간차트("동종_300m", "개업 당시 반경 300m 같은 업종 가게 수별 폐업률",
                   f"경쟁 가게 수에 따른 차이는 {동['폐업률'].min():.0%}~{동['폐업률'].max():.0%}로 생각보다 작아요. "
                   "가게가 몰린 곳은 손님도 많은 상권이기 때문이에요 (직관과 다른 발견).")
        with 오:
            최 = pd.DataFrame(E["최근1년_동종폐업_300m"])
            구간차트("최근1년_동종폐업_300m", "개업 직전 1년간 주변(300m) 같은 업종 폐업 수별 폐업률",
                   f"주변에서 최근 같은 업종이 많이 망했다면 {최.iloc[-1]['폐업률']:.0%}까지 올라가요. 상권이 식는 신호예요.")

        왼, 오 = st.columns(2)
        with 왼:
            같 = pd.DataFrame(E["같은자리_이전폐업수"])
            구간차트("같은자리_이전폐업수", "같은 자리(10m)에서 먼저 문 닫은 가게 수별 폐업률",
                   f"처음 들어가는 자리 {같.iloc[0]['폐업률']:.0%} vs 주인이 5번 넘게 바뀐 자리 {같.iloc[-1]['폐업률']:.0%}. "
                   "그래서 '자리 경고 배지'를 만들었어요.")
        with 오:
            구간차트("대형상가", "대형 상가 건물(백화점·쇼핑몰·시장) 입점 여부",
                   "같은 좌표에 가게가 30곳 넘게 있었던 건물을 대형 상가로 봤어요. 회전이 빨라 폐업률이 높아요.")

        st.markdown("**개업 연도별 3년 내 폐업률**")
        연 = pd.DataFrame(E["개업연도"])
        st.altair_chart(alt.Chart(연).mark_line(strokeWidth=2, color=파랑, point=alt.OverlayMarkDef(size=40, color=파랑))
                        .encode(x=alt.X("개업연도:O", title=None), y=alt.Y("폐업률:Q", axis=alt.Axis(format="%"), title="3년 내 폐업률"),
                                tooltip=["개업연도", alt.Tooltip("폐업률:Q", format=".1%"), "가게수"]), width="stretch")
        st.caption("최근에 문을 연 가게일수록 3년을 버티기 어려워지는 추세예요. 그래서 모델에 '개업연도'를 넣었어요.")

        with st.expander("세부 업종별 폐업률 표 (가게 100곳 이상)"):
            세 = pd.DataFrame(E["세부업종"]).sort_values("폐업률", ascending=False)
            st.dataframe(세.style.format({"폐업률": "{:.1%}"}), hide_index=True, width="stretch")

    else:
        st.subheader("어떤 데이터로 만들었나요?")
        st.markdown(f"""
- **행정안전부 지방행정 인허가 데이터 ({지역})** — 일반음식점·휴게음식점·제과점·미용실·노래방·PC방·헬스장 {len(e.df):,}건의 개업일·폐업일·면적·위치
- **한국부동산원 상업용부동산 임대동향조사** — 소규모 상가 공실률·1층 임대료 (상권 건강 대시보드, 월세 감당 진단에 사용)
- 학습 대상: 2010-01-01 ~ {(e.오늘 - pd.DateOffset(years=3)).date()} 개업한 가게 (3년이 지나 결과를 알 수 있는 가게)
- 정답: **개업 후 3년(1,095일) 안에 폐업·등록취소**했으면 1, 아니면 0
- 전체 {e.학습수 + e.평가수:,}곳 중 70%({e.학습수:,}곳)로 학습, 30%({e.평가수:,}곳)로 평가
""")
        st.subheader("AI는 무엇을 보고 판단하나요?")
        st.markdown("""
| 변수 | 뜻 |
|---|---|
| 면적 | 가게 크기 (㎡) — 투입 자본·진입장벽의 대리 변수 |
| 주변 동종·같은 대분류·전체 가게 수 | **개업 당시** 반경 300m 안에서 영업 중이던 가게 수 |
| 최근 1년 주변 동종 폐업 수 | 개업 직전 1년 동안 반경 300m에서 문 닫은 같은 업종 수 (상권이 식는 신호) |
| 같은 자리 이전 폐업 수 / 3년 내 폐업 수 | 반경 10m 안에서 먼저 문 닫은 가게 수 ("주인이 자주 바뀌는 자리") |
| 대형상가 | 같은 자리에 가게가 30곳 넘게 있었던 백화점·쇼핑몰·시장 건물 |
| 업종 · 구 · 개업연도 · 개업월 | 업종 특성, 지역, 시기 |
""")

        st.subheader(f"4개 AI 모델 비교 (평가용 {e.평가수:,}곳)")
        성능 = pd.DataFrame(e.평가).rename(columns={"망할가게_적중률": "재현율", "가게당평균비용(만원)": "가게당 평균 손실(만 원)"})
        st.dataframe(성능[["모델", "AUC", "정확도", "정밀도", "재현율", "F1", "가게당 평균 손실(만 원)"]]
                     .style.format({"AUC": "{:.3f}", "정확도": "{:.1%}", "정밀도": "{:.1%}", "재현율": "{:.1%}",
                                    "F1": "{:.3f}", "가게당 평균 손실(만 원)": "{:,.0f}"})
                     .highlight_max(subset=["AUC"], color="#e3f6e6").highlight_min(subset=["가게당 평균 손실(만 원)"], color="#e3f6e6"),
                     hide_index=True, width="stretch")
        st.markdown("""
- **AUC**: 망한 가게와 살아남은 가게를 하나씩 뽑았을 때 망한 쪽에 더 높은 점수를 줄 확률 (0.5 = 동전 던지기)
- **정확도(Accuracy)**: 전체 중 맞힌 비율 · **정밀도(Precision)**: '위험'이라 한 가게 중 실제로 망한 비율
- **재현율(Recall)**: 실제로 망한 가게 중 '위험'이라고 미리 맞힌 비율 · **F1**: 정밀도와 재현율의 조화평균
- 💡 **정확도가 낮아 보이는 이유**: 망할 가게를 놓치는 비용(9,686만 원)이 괜한 경고 비용(2,500만 원)보다 약 4배 커서,
  평가할 때 폐업확률 20.5%만 넘어도 '위험'으로 보도록 기준을 낮췄어요. 대신 **재현율이 높고 실제 손실(비용)이 가장 작아요.**
  그래서 이 앱은 정확도가 아니라 **AUC와 가게당 평균 손실**로 모델을 골랐어요.
""")

        왼, 오 = st.columns(2)
        with 왼:
            st.markdown("**ROC 곡선 (위로 볼록할수록 좋은 모델)**")
            ROC = pd.concat([pd.DataFrame({"모델": k, "거짓 경보율(FPR)": v["fpr"], "적중률(TPR)": v["tpr"]})
                             for k, v in e.ROC.items()])
            모델들 = list(e.ROC.keys())
            auc = {r["모델"]: r["AUC"] for r in e.평가}
            ROC["모델"] = ROC["모델"].map(lambda k: f"{k} (AUC {auc[k]:.3f})")
            범례 = [f"{k} (AUC {auc[k]:.3f})" for k in 모델들]
            st.altair_chart(
                alt.Chart(ROC).mark_line(strokeWidth=2)
                .encode(x=alt.X("거짓 경보율(FPR):Q", scale=alt.Scale(domain=[0, 1])),
                        y=alt.Y("적중률(TPR):Q", scale=alt.Scale(domain=[0, 1])),
                        color=alt.Color("모델:N", scale=alt.Scale(domain=범례, range=[파랑, 주황, 청록, 노랑][:len(범례)]),
                                        legend=alt.Legend(orient="bottom", columns=1, title=None)),
                        tooltip=["모델", alt.Tooltip("거짓 경보율(FPR):Q", format=".2f"), alt.Tooltip("적중률(TPR):Q", format=".2f")])
                + alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[4, 4], color=회색).encode(x="x:Q", y="y:Q"),
                width="stretch")
            st.caption("회색 점선 = 동전 던지기 수준 (AUC 0.5)")
        with 오:
            st.markdown("**혼동행렬 — 랜덤포레스트 (비용 기준 20.5%)**")
            cm = pd.DataFrame([
                {"실제": "실제로 3년 버팀", "예측": "AI: 안전", "가게 수": 랜포["TN"]},
                {"실제": "실제로 3년 버팀", "예측": "AI: 위험", "가게 수": 랜포["FP"]},
                {"실제": "실제로 3년 내 폐업", "예측": "AI: 안전", "가게 수": 랜포["FN"]},
                {"실제": "실제로 3년 내 폐업", "예측": "AI: 위험", "가게 수": 랜포["TP"]}])
            기본 = alt.Chart(cm).encode(x=alt.X("예측:N", title=None, axis=alt.Axis(orient="top", labelAngle=0)),
                                       y=alt.Y("실제:N", title=None, sort=["실제로 3년 버팀", "실제로 3년 내 폐업"]))
            st.altair_chart(
                (기본.mark_rect(stroke="white", strokeWidth=2).encode(
                    color=alt.Color("가게 수:Q", scale=alt.Scale(range=["#eaf2fc", "#257de0"]), legend=None),
                    tooltip=["실제", "예측", alt.Tooltip("가게 수:Q", format=",")])
                 + 기본.mark_text(fontSize=16, fontWeight="bold", color="#191919").encode(text=alt.Text("가게 수:Q", format=",")))
                .properties(height=260), width="stretch")
            st.caption(f"실제로 망한 {랜포['FN'] + 랜포['TP']:,}곳 중 {랜포['TP']:,}곳({랜포['망할가게_적중률']:.0%})을 미리 '위험'으로 잡아냈어요. "
                       f"놓친 가게는 {랜포['FN']:,}곳이에요.")

        st.subheader("화면의 5단계 등급은 어떻게 정했나요?")
        왼, 오 = st.columns([1, 1.2])
        with 왼:
            gt = pd.DataFrame(e.등급표)
            st.altair_chart(alt.Chart(gt).mark_bar(cornerRadiusEnd=4)
                            .encode(x=alt.X("등급:N", sort=e.등급이름, title=None, axis=alt.Axis(labelAngle=0)),
                                    y=alt.Y("실제폐업률:Q", axis=alt.Axis(format="%"), title="실제 3년 내 폐업률"),
                                    color=alt.Color("등급:N", scale=alt.Scale(domain=e.등급이름, range=e.등급색), legend=None),
                                    tooltip=["등급", alt.Tooltip("실제폐업률:Q", format=".1%"), "가게수"]).properties(height=240),
                            width="stretch")
        with 오:
            st.markdown(f"""
- 처음에는 확률 20.5% / 35%로 안전·주의·위험 3단계를 나눴는데, **대부분 '주의'로 나오는 문제**가 있었어요.
  AUC 0.65~0.68 수준의 모델은 확률이 평균 근처에 몰리기 때문이에요.
- 그래서 평가용 가게 {e.평가수:,}곳을 AI 위험도 순으로 **5등분**한 **상대 등급**으로 바꿨어요.
- 왼쪽 그래프처럼 '매우 안전' → '매우 위험'으로 갈수록 **실제 폐업률이 꾸준히 올라가서**, 등급이 의미가 있다는 걸 확인했어요.
- 비용 기준 20.5%는 모델 비교(혼동행렬·평균 손실)에 그대로 써요.
""")

        st.subheader("랜덤포레스트가 중요하게 본 변수")
        원래 = core.숫자변수 + core.범주변수
        중요 = pd.Series(e.rf.feature_importances_, index=e.설정["컬럼"])
        묶음 = {c: 중요[[k for k in 중요.index if k == c or k.startswith(c + "_")]].sum() for c in 원래}
        중요표 = pd.DataFrame({"변수": list(묶음), "중요도": list(묶음.values())})
        st.altair_chart(막대그래프(중요표, "변수", "중요도", "랜덤포레스트 변수 중요도", 포맷="%"), width="stretch")
        st.caption("면적이 가장 중요하게 나오지만, 면적을 바꾸라는 뜻이 아니에요. 자본 규모·진입장벽을 대신 보여주는 값이라 "
                   "앱에서는 '면적 시뮬레이션' 대신 이유 설명에만 써요.")
        with st.expander("깊이 3 의사결정나무가 찾은 규칙 (설명용)"):
            st.code(e.나무규칙 or "", language=None)
            st.caption("class 1 = 3년 내 폐업 쪽, class 0 = 생존 쪽. 수업에서 배운 의사결정나무로 판단 규칙을 사람이 읽을 수 있게 보여줘요.")

        st.subheader("비대칭 비용 근거")
        st.markdown("""
- 망할 가게를 '안전'이라고 하면: 창업비용 평균 8,300만 원 + 폐업비용 평균 1,386만 원 = **9,686만 원** 손실
- 살아남을 가게를 '위험'이라고 하면: 창업이 1년 늦어져 놓치는 영업이익 **2,500만 원** (앱이 대안을 함께 추천하므로 1년치로 봄)
- → 비용 비율 약 3.9 : 1 → **폐업확률 20.5% 이상이면 경고**하는 기준으로 모델을 평가
- 월세 감당 진단의 '기대손실'도 같은 근거로 계산해요: 폐업확률 × (초기 투자 + 폐업비용 1,386만 원)
- 출처: 중소벤처기업부 소상공인실태조사, 중소기업중앙회 폐업 소상공인 실태조사
""")
        st.subheader("한계와 개선 방향")
        st.markdown("""
- 매출·유동인구·사장님 경험처럼 **데이터에 없는 요인**은 반영되지 않아요. 그래서 AUC는 0.65~0.68 수준이에요.
- 면적이 비어 있는 기록(폐업률 84%)은 **데이터 누수**를 막기 위해 학습에서 제외했어요.
- 학습은 시·도 전체 데이터로 일반 규칙을 배우고, 진단은 대학 상권 그 자리의 실제 값으로 해요.
  (부산대 상권 가게만으로 학습한 모델보다 시·도 전체로 학습한 모델이 부산대 상권 평가에서 AUC가 더 높았어요: 0.651 vs 0.631)
- 빈 점포는 인허가 기록으로 추정해서, 인허가가 필요 없는 업종이 들어온 자리를 빈 곳으로 볼 수 있어요.
- 부동산원 임대료·공실률은 9곳 중 4곳만 대학 상권 값이 있고, 나머지는 지역·전국 평균을 써요.
- 앞으로: 대학 정문까지 거리, 지하철역 거리, 유동인구 데이터를 더하면 성능을 높일 수 있어요.
""")


# ---------------- 사이드바: 진단 진행 상태 (예시 앱 '개인신용평가 1.0'의 진행 표시 참고) ----------------
if 페이지 == 진단페이지:
    with 진행칸.container():
        st.divider()
        st.markdown("**📋 진단 진행 상태**")
        for 이름, 완료 in [("자리 선택", "점" in st.session_state),
                         ("업종·면적 입력 후 진단", "진단" in st.session_state),
                         ("월세 감당 진단", st.session_state.get("월세확인", False)),
                         ("리포트 내려받기", st.session_state.get("리포트받음", False))]:
            st.markdown(f"{'✅' if 완료 else '⬜'} {이름}")
