"""품생품사 선택적 검사 대시보드 v2 (Streamlit) — 현장 작업자용 간략 화면.

실행: streamlit run presentation/공모전/dashboard/app.py
- 모델 · 검사 구분 규칙 · 가상 가공품 목록은 v1(app_v1.py)과 같다. 화면 구성만 바꿨다.
  - 모델: RandomForestRegressor(n_estimators=100, random_state=42), 입력 5개, share/train_122.csv 전체로 학습.
  - 오늘의 가공품 40개는 가상 데이터다(학습 조건에서 무작위 37개 + 새 조건 3개, 고객 필수 2개). 예측 Ra만 실제 모델 출력.
  - 예상 누락률은 내부 교차검증 곡선(results/contest_skip_curve_fine.csv, RF 회귀 5var)의 참고값이다.
- 화면 원칙(현장 HMI 지침 참고): 할 일(검사 목록) 중심, 회색 바탕에 포인트 초록(정상 · 진행 · 승인)과
  빨강(필수검사 · 불합격 · 경고)만 색, 색과 함께 기호(▲ ◆ ●)를 써서 색만으로 구분하지 않음,
  자주 쓰는 조작(생략률 · 승인)은 화면 아래 고정 바.
- v2.1: 관제 화면 참고 — 헤더 바, 제목줄 카드, 반원 게이지, 상태 타일, 공정 흐름 줄, 패널 구획.
  이전 화면은 backup/app_v2_minimal_20261201.py.
- private/test_31.csv는 읽지 않는다.
"""

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
# 배포본(Streamlit Cloud)은 앱 옆 data/ 에 필요한 CSV 2개만 둔다. 없으면 프로젝트 폴더 구조에서 읽는다.
if (HERE / "data").is_dir():
    TRAIN_CSV, CURVE_CSV = HERE / "data" / "train_122.csv", HERE / "data" / "contest_skip_curve_fine.csv"
else:
    TRAIN_CSV, CURVE_CSV = ROOT / "share" / "train_122.csv", ROOT / "results" / "contest_skip_curve_fine.csv"
F5 = ["RPM", "Feedrate", "Feed_per_tooth", "Cutting_depth", "Clamping_torque"]
LABEL = {"RPM": "회전수", "Feedrate": "이송", "Feed_per_tooth": "날당이송", "Cutting_depth": "절입", "Clamping_torque": "토크"}
THRESHOLD = 0.8
SAFE, LIMIT = 12, 33      # 내부 CV: 4반복 모두 누락 0건 한계 · 허용 누락률 3% 한계 (results/feedback_1125.md B)
LOG = Path(__file__).resolve().parent / "inspection_log.csv"

# 색: 회색 바탕 + 포인트 초록(발표자료와 같은 색) = 정상 · 진행 · 승인, 빨강 = 필수검사 · 불합격 · 경고
GREEN, RED, INK, MUTED, LINE = "#00A765", "#C0392B", "#1F2933", "#6B7482", "#E4E7EB"
# 구분별 기호 · 색 (회색 계열 기본, 필수검사만 빨강)
KIND = {"필수검사": ("▲", RED), "우선검사": ("◆", "#3E4652"), "확인검사": ("●", MUTED),
        "일반검사": ("", MUTED), "생략": ("", "#D5D9DF")}

st.set_page_config(page_title="선택적 검사", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""<style>
html, body, [class*="css"] {font-family: 'Pretendard', 'Malgun Gothic', sans-serif;}
.stApp {background:#EEF1F4;}
header[data-testid="stHeader"], [data-testid="stSidebarCollapsedControl"] {display:none;}
.block-container {padding-top:1rem; padding-bottom:230px; max-width:1500px;}
/* 상단 헤더 바 */
.hdr {background:#FFFFFF; border:1px solid #E4E7EB; border-radius:12px; padding:12px 20px; display:flex;
  align-items:center; justify-content:space-between;}
.hdr .logo {width:38px; height:38px; border-radius:9px; background:#00A765; color:#FFFFFF; font-weight:800;
  display:flex; align-items:center; justify-content:center; font-size:16px;}
.hdr .t {font-size:22px; font-weight:800; color:#1F2933;} .hdr .s {color:#6B7482; font-size:14px;}
/* 제목줄 있는 카드 */
.card {background:#FFFFFF; border:1px solid #E4E7EB; border-radius:12px; height:148px; overflow:hidden;}
.card .h {padding:8px 14px; border-bottom:1px solid #EEF0F2; font-size:13px; font-weight:700; color:#6B7482;
  display:flex; justify-content:space-between;}
.card .b {padding:10px 14px; display:flex; align-items:center; gap:12px;}
.card .big {font-size:36px; font-weight:800; color:#1F2933; line-height:1.1;}
.card small {color:#6B7482; font-size:12.5px; line-height:1.5;}
.bar {height:8px; background:#E4E7EB; border-radius:4px; margin-top:6px; overflow:hidden;} .bar i {display:block; height:100%;}
/* 상태 타일: 색을 칠한 큰 칸 */
.tile {border-radius:12px; height:148px; color:#FFFFFF; padding:16px 18px; display:flex; flex-direction:column;
  justify-content:center;}
.tile b {font-size:24px; line-height:1.3;} .tile span {font-size:13.5px; opacity:.9;}
.tile.wait {background:#3E4652;} .tile.done {background:#00A765;} .tile.warn {background:#C0392B;}
/* 공정 흐름 줄 */
.flow {display:flex; gap:4px; margin:10px 0 4px;}
.step {flex:1; background:#FFFFFF; padding:7px 10px 7px 22px; color:#6B7482; font-size:12.5px;
  clip-path:polygon(0 0, calc(100% - 14px) 0, 100% 50%, calc(100% - 14px) 100%, 0 100%, 14px 50%);}
.step:first-child {padding-left:14px; clip-path:polygon(0 0, calc(100% - 14px) 0, 100% 50%, calc(100% - 14px) 100%, 0 100%);}
.step b {display:block; font-size:19px; color:#1F2933;}
/* 패널: 제목줄 + 흰 바탕 */
.st-key-p_list, .st-key-p_input {background:#FFFFFF; border:1px solid #E4E7EB; border-radius:12px; padding:0 14px 14px;}
.ph {margin:0 -14px 4px; padding:10px 14px; border-bottom:1px solid #EEF0F2; display:flex;
  justify-content:space-between; align-items:center; font-weight:800; color:#1F2933;}
.ph span {font-weight:400; font-size:13px; color:#6B7482;}
/* 판정 칸: 버튼(진한 초록)과 헷갈리지 않게 연한 바탕 + 테두리 */
.rt {border-radius:10px; padding:10px; font-size:26px; font-weight:800; text-align:center; margin-bottom:6px;}
.rt.pass {background:#E6F6EE; color:#00A765; border:2px solid #00A765;}
.rt.fail {background:#FBEAEA; color:#C0392B; border:2px solid #C0392B;}
.mini {display:flex; gap:8px; margin-top:4px;} .mini div {flex:1; background:#F4F6F8; border-radius:8px; padding:8px 10px;
  font-size:12.5px; color:#6B7482;} .mini b {display:block; font-size:22px;}
.st-key-bottombar {position:fixed; left:0; right:0; bottom:0; z-index:1000; background:#FFFFFF;
  border-top:1px solid #D5D9DF; box-shadow:0 -4px 12px rgba(31,41,51,.06);
  padding:10px max(2rem, calc((100vw - 1500px)/2 + 1rem)) 12px;}
.st-key-bottombar [data-testid="stVerticalBlock"] {gap:0.2rem;}
.st-key-bottombar .stButton button {height:52px; font-size:17px;}
</style>""", unsafe_allow_html=True)


def gauge(frac, color, center):
    """반원 게이지(SVG). frac = 0~1."""
    L = 157.08   # 반지름 50 반원 길이
    val = (f"<path d='M10 62 A50 50 0 0 1 110 62' fill='none' stroke='{color}' stroke-width='12' "
           f"stroke-linecap='round' stroke-dasharray='{frac * L:.1f} {L}'/>") if frac > 0 else ""
    return (f"<svg viewBox='0 0 120 68' width='118' height='67'><path d='M10 62 A50 50 0 0 1 110 62' fill='none' "
            f"stroke='{LINE}' stroke-width='12' stroke-linecap='round'/>{val}<text x='60' y='60' text-anchor='middle' "
            f"font-size='21' font-weight='800' fill='{INK}'>{center}</text></svg>")


# ---------------------------------------------------------------- 데이터 · 모델 (v1과 같음)

@st.cache_resource
def load_model():
    train = pd.read_csv(TRAIN_CSV)
    model = RandomForestRegressor(n_estimators=100, random_state=42).fit(train[F5], train["Avg_Ra"])
    known = set(map(tuple, train[F5].to_numpy()))
    curve = pd.read_csv(CURVE_CSV)
    curve = curve[curve["ranking"] == "RF 회귀(5var)"][["skip_rate", "miss_mean"]]
    return train, model, known, curve


@st.cache_data
def today_batch(n=40, seed=7):
    """가상 가공품 목록: 학습 데이터의 조건 조합 + 새 조건 3건, 고객 필수검사 품목 2건."""
    train, *_ = load_model()
    rng = np.random.default_rng(seed)
    rows = train[F5].iloc[rng.integers(0, len(train), n - 3)].reset_index(drop=True)
    new = pd.DataFrame({"RPM": [1500, 2500, 1200], "Feedrate": [300, 450, 260], "Cutting_depth": [0.8, 0.6, 0.9],
                        "Clamping_torque": [30, 18, 75]})
    new["Feed_per_tooth"] = (new["Feedrate"] / (4 * new["RPM"])).round(3)
    df = pd.concat([rows, new[F5]], ignore_index=True)
    df.insert(0, "제품ID", [f"P-{1101 + i}" for i in range(len(df))])
    df["고객 필수검사"] = False
    df.loc[rng.choice(len(df), 2, replace=False), "고객 필수검사"] = True
    return df


def classify(batch, skip, check_ratio):
    """제안 운영 정책(v1 · 발표 13장과 같은 규칙)으로 검사 구분을 정한다. batch는 예측 Ra 낮은 순."""
    n = len(batch)
    must = (batch["예측 Ra"] > THRESHOLD) | batch["고객 필수검사"]
    prio = ~must & (batch["신규 조건"] | (batch["예측 Ra"] > THRESHOLD - 0.1))
    eligible = batch.index[~must & ~prio]
    k = min(int(np.floor(skip / 100 * n)), len(eligible))
    skip_idx = list(eligible[:k])
    n_check = int(round(len(skip_idx) * check_ratio / 100))
    rng = np.random.default_rng(42)
    check_idx = set(rng.choice(skip_idx, n_check, replace=False)) if n_check else set()
    kind = np.where(must, "필수검사", np.where(prio, "우선검사", "일반검사")).astype(object)
    for i in skip_idx:
        kind[i] = "확인검사" if i in check_idx else "생략"
    reason = np.select(
        [batch["고객 필수검사"], batch["예측 Ra"] > THRESHOLD, batch["신규 조건"], prio, kind == "확인검사"],
        ["고객 필수 품목", "예측 Ra 0.8 초과", "처음 보는 조건", "기준 근처(0.7~0.8)", "무작위 확인"], "")
    return kind, reason


train, model, known, curve = load_model()
batch = today_batch().copy()
batch["예측 Ra"] = model.predict(batch[F5]).round(3)
batch["신규 조건"] = [tuple(r) not in known for r in batch[F5].to_numpy()]
batch = batch.sort_values("예측 Ra").reset_index(drop=True)   # 띠의 x축: 예측 Ra 낮은 순
n = len(batch)

ss = st.session_state
ss.setdefault("skip", 30)
ss.setdefault("allowed", 3.0)
ss.setdefault("check_ratio", 10)
ss.setdefault("approved", False)
ss.setdefault("results", {})


def reset_approval():
    # 생략 기준이 바뀌면 승인은 다시 받아야 한다
    ss.approved = False


batch["구분"], batch["근거"] = classify(batch, ss.skip, ss.check_ratio)
skipped = batch["구분"] == "생략"
n_skip = int(skipped.sum())
# 내부 CV 곡선은 생략률 50%까지만 쓴다(그 위는 참고값도 없음)
exp_miss = (float(curve.loc[(curve["skip_rate"] - ss.skip / 100).abs().idxmin(), "miss_mean"]) * 100
            if ss.skip <= 50 else np.nan)
mode = "안전" if ss.skip <= SAFE else ("효율" if ss.skip <= LIMIT else "비권장")
warn = mode == "비권장" or exp_miss > ss.allowed

todo = batch[~skipped].sort_values("예측 Ra", ascending=False).reset_index(drop=True)
todo.insert(0, "순번", range(1, len(todo) + 1))
todo["구분 "] = [f"{KIND[k][0]} {k}".strip() for k in todo["구분"]]
measured = todo["제품ID"].map(ss.results)
todo["측정 Ra"] = measured.map(lambda r: "" if pd.isna(r) else f"{r:.2f}")   # 빈 칸은 글자 없이
todo["판정"] = measured.map(lambda r: "" if pd.isna(r) else ("불합격" if r > THRESHOLD else "합격"))
n_done = int(measured.notna().sum())
n_fail = int((measured > THRESHOLD).sum())
cnt = batch["구분"].value_counts()

# ---------------------------------------------------------------- 상단: 헤더 바 · 카드 4개 · 상태 타일

st.markdown(f"<div class='hdr'><div style='display:flex;gap:12px;align-items:center'><div class='logo'>Ra</div>"
            f"<div><div class='t'>오늘 검사 · 선택적 검사 대시보드</div>"
            f"<div class='s'>품생품사 · 가공품 {n}개 · 가상 데이터(MVP) · 예측 = RF 회귀(학습 122건)</div></div></div>"
            f"<div class='s'>판정 기준 Ra ≤ {THRESHOLD} µm</div></div>", unsafe_allow_html=True)
st.write("")

top = st.columns([1, 1, 1, 1, 1.15], gap="small")
top[0].markdown(f"<div class='card'><div class='h'>검사 대상</div><div class='b'><div>"
                f"<div class='big'>{n - n_skip}<span style='font-size:18px'>개</span></div>"
                f"<small><b style='color:{RED}'>▲ 필수 {cnt.get('필수검사', 0)}</b> · ◆ 우선 {cnt.get('우선검사', 0)} · "
                f"일반·확인 {cnt.get('일반검사', 0) + cnt.get('확인검사', 0)}</small></div></div></div>",
                unsafe_allow_html=True)
top[1].markdown(f"<div class='card'><div class='h'>생략<span>설정 {ss.skip}%</span></div><div class='b'>"
                f"{gauge(n_skip / n, MUTED, f'{n_skip / n:.0%}')}<div><div class='big' style='font-size:28px'>"
                f"{n_skip}개</div><small>실제 생략<br>(필수·우선 제외)</small></div></div></div>", unsafe_allow_html=True)
miss_txt = "—" if np.isnan(exp_miss) else f"{exp_miss:.1f}%"
miss_ok = not np.isnan(exp_miss) and exp_miss <= ss.allowed
fill = 100 if np.isnan(exp_miss) else min(exp_miss / ss.allowed, 1) * 100
top[2].markdown(f"<div class='card'><div class='h'>예상 누락률<span>내부 CV 참고값</span></div><div class='b'>"
                f"<div style='width:100%'><div class='big' style='color:{GREEN if miss_ok else RED}'>{miss_txt}</div>"
                f"<div class='bar'><i style='width:{fill:.0f}%;background:{GREEN if miss_ok else RED}'></i></div>"
                f"<small>허용 {ss.allowed:.1f}% {'이내' if miss_ok else '초과'}</small></div></div></div>",
                unsafe_allow_html=True)
top[3].markdown(f"<div class='card'><div class='h'>검사 진행<span>기록 {n_done}/{len(todo)}</span></div><div class='b'>"
                f"{gauge(n_done / len(todo), GREEN, f'{n_done / len(todo):.0%}')}<div>"
                f"<small>합격 <b style='color:{GREEN}'>{n_done - n_fail}</b><br>불합격 "
                f"<b style='color:{RED if n_fail else INK}'>{n_fail}</b></small></div></div></div>",
                unsafe_allow_html=True)
if warn:
    status = ("warn", "⚠ 승인 불가", f"허용 누락률 {ss.allowed:.1f}% 초과 — 생략률을 낮추세요" if exp_miss > ss.allowed
              else f"생략률 {LIMIT}% 초과 — 권장 범위 밖")
elif ss.approved:
    status = ("done", "✔ 승인됨", "아래 목록대로 검사")
else:
    status = ("wait", "승인 대기", "승인 전에는 전수검사 · 아래 바에서 승인")
top[4].markdown(f"<div class='tile {status[0]}'><span>검사 계획</span><b>{status[1]}</b><span>{status[2]}</span></div>",
                unsafe_allow_html=True)

# 공정 흐름 줄: 분류 결과 → 검사 결과
steps = [("가공품", n, INK), ("▲ 필수검사", cnt.get("필수검사", 0), RED), ("◆ 우선검사", cnt.get("우선검사", 0), INK),
         ("일반·확인", cnt.get("일반검사", 0) + cnt.get("확인검사", 0), INK), ("생략", n_skip, MUTED),
         ("검사 기록", n_done, GREEN), ("불합격", n_fail, RED if n_fail else INK)]
st.markdown("<div class='flow'>" + "".join(f"<div class='step'>{s}<b style='color:{c}'>{v}</b></div>"
                                           for s, v, c in steps) + "</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------- 가운데: 검사할 목록 + 결과 입력

view = todo[["순번", "제품ID", "구분 ", "근거", "예측 Ra", "측정 Ra", "판정"]]
styled = (view.style.format({"예측 Ra": "{:.2f}"})
          .map(lambda v: f"color:{RED};font-weight:700" if str(v).startswith("▲") or v == "불합격"
               else (f"color:{GREEN};font-weight:700" if v == "합격" else ""), subset=["구분 ", "판정"]))

left, right = st.columns([2.6, 1], gap="medium")
with left, st.container(key="p_list"):
    st.markdown(f"<div class='ph'>▤ 검사할 목록 {len(todo)}개<span>위에서부터 검사 · 행을 눌러 결과 입력</span></div>",
                unsafe_allow_html=True)
    sel = st.dataframe(styled, hide_index=True, width="stretch", height=min(36 * len(todo) + 40, 470),
                       on_select="rerun", selection_mode="single-row", key="todo")
    with st.expander(f"생략 {n_skip}개 보기"):
        st.dataframe(batch.loc[skipped, ["제품ID", "예측 Ra"]].sort_values("예측 Ra"), hide_index=True,
                     width="stretch")

with right, st.container(key="p_input"):
    st.markdown("<div class='ph'>✎ 결과 입력<span>측정 Ra → 자동 판정</span></div>", unsafe_allow_html=True)
    rows = sel.selection.rows if sel is not None else []
    if rows:
        item = todo.iloc[rows[0]]
        st.markdown(f"<span style='color:{MUTED}'>{item['순번']}번째 · {item['구분 ']}</span>"
                    f"<div style='font-size:30px;font-weight:800;color:{INK}'>{item['제품ID']}</div>"
                    f"<span style='color:{MUTED}'>예측 Ra {item['예측 Ra']:.2f} µm · {item['근거'] or '—'}</span>",
                    unsafe_allow_html=True)
        ra = st.number_input("측정 Ra (µm)", 0.0, 3.0, value=None, step=0.01, format="%.2f",
                             placeholder="측정값 입력", key=f"ra_{item['제품ID']}")
        if ra is not None:
            ok = ra <= THRESHOLD
            st.markdown(f"<div class='rt {'pass' if ok else 'fail'}'>{'✔ 합격' if ok else '▲ 불합격'}</div>",
                        unsafe_allow_html=True)
        if st.button("저장", type="primary", width="stretch", disabled=ra is None):
            ss.results[item["제품ID"]] = ra
            pd.DataFrame([{"제품ID": item["제품ID"], "예측Ra": item["예측 Ra"], "검사구분": item["구분"],
                           "측정Ra": ra, "판정": "불합격" if ra > THRESHOLD else "합격", "승인": ss.approved,
                           "생략률설정": ss.skip}]).to_csv(LOG, mode="a", header=not LOG.exists(), index=False,
                                                         encoding="utf-8-sig")
            st.rerun()
    else:
        st.markdown(f"<div style='color:{MUTED};padding:18px 0'>목록에서 제품을 누르면<br>측정 Ra를 입력할 수 있습니다.</div>",
                    unsafe_allow_html=True)
    st.markdown(f"<div class='mini'><div>합격<b style='color:{GREEN}'>{n_done - n_fail}</b></div>"
                f"<div>불합격<b style='color:{RED if n_fail else INK}'>{n_fail}</b></div>"
                f"<div>남음<b style='color:{INK}'>{len(todo) - n_done}</b></div></div>", unsafe_allow_html=True)

# ---------------------------------------------------------------- 자세히 (설정 · 근거 · 가공조건)

with st.expander("자세히 — 기준 설정 · 누락률 곡선 · 가공조건"):
    c1, c2 = st.columns(2)
    c1.slider("허용 불량 누락률 (%)", 1.0, 10.0, step=0.5, key="allowed", on_change=reset_approval)
    c2.slider("생략 후보 중 확인검사 비율 (%)", 0, 30, step=5, key="check_ratio", on_change=reset_approval)
    cv = curve[curve["skip_rate"] <= 0.5].assign(**{"생략률(%)": lambda d: d["skip_rate"] * 100,
                                                     "누락률(%)": lambda d: d["miss_mean"] * 100,
                                                     "무작위(%)": lambda d: d["skip_rate"] * 100})
    st.line_chart(cv.set_index("생략률(%)")[["누락률(%)", "무작위(%)"]], height=220, color=["#1F2933", "#BFC5CD"])
    st.caption("검사 생략률별 불량 누락률 — RF 회귀, 학습 122건 내부 교차검증(5-Fold × 4반복). 실제 운영 성능은 낮을 수 있음. "
               "판정 기준 Ra > 0.8 µm는 팀 실험 기준이며 실제 적용 시 도면 기준을 쓴다.")
    st.dataframe(batch[["제품ID", "예측 Ra", "구분", "근거"] + F5].rename(columns=LABEL), hide_index=True,
                 width="stretch", height=260)

# ---------------------------------------------------------------- 하단 고정 바: 제품 띠 + 생략률 슬라이더 + 승인

strip = batch[["제품ID", "예측 Ra", "구분"]].assign(x=np.arange(n), x2=np.arange(n) + 0.9,
                                                    sym=[KIND[k][0] for k in batch["구분"]])
color = alt.Color("구분:N", scale=alt.Scale(domain=list(KIND), range=[v[1] for v in KIND.values()]), legend=None)
bars = alt.Chart(strip).mark_rect(cornerRadius=2).encode(
    x=alt.X("x:Q", scale=alt.Scale(domain=[0, n]), axis=None), x2="x2:Q", y=alt.value(7), y2=alt.value(33),
    color=color, tooltip=["제품ID", "예측 Ra", "구분"])
marks = alt.Chart(strip[strip.sym != ""]).mark_text(color="white", fontSize=11).encode(
    x=alt.X("xm:Q", scale=alt.Scale(domain=[0, n])), y=alt.value(20), text="sym:N").transform_calculate(
    xm="datum.x + 0.45")
layers = [bars, marks]
# 점선 = 슬라이더 설정 위치(규칙 없을 때의 경계), 실선 = 필수 · 우선 규칙을 적용한 실제 생략 경계
setting = np.floor(ss.skip / 100 * n)
layers.append(alt.Chart(pd.DataFrame({"c": [setting]})).mark_rule(color="#6B7482", strokeWidth=2, strokeDash=[3, 3]
                                                                ).encode(x="c:Q", y=alt.value(0), y2=alt.value(40)))
if n_skip:
    cut = float(batch.index[skipped].max()) + 0.95   # 생략되는 마지막 제품 바로 오른쪽 = 생략 경계
    layers.append(alt.Chart(pd.DataFrame({"c": [cut]})).mark_rule(color="#1F2933", strokeWidth=3).encode(
        x="c:Q", y=alt.value(0), y2=alt.value(40)))
strip_chart = alt.layer(*layers).properties(height=40, padding={"left": 0, "right": 0, "top": 0, "bottom": 0}
                                            ).configure_view(strokeWidth=0)

with st.container(key="bottombar"):
    b1, b2 = st.columns([5, 1], vertical_alignment="center", gap="medium")
    with b1:
        # 띠와 슬라이더를 같은 너비로 둔다: 띠 = 오늘 제품(예측 Ra 순), 슬라이더 = 생략률 설정
        st.altair_chart(strip_chart, width="stretch")
        st.slider("생략률", 0, 100, step=1, key="skip", on_change=reset_approval, format="%d%%",
                  label_visibility="collapsed")
        tone = "#C0392B" if mode == "비권장" else "#1F2933"
        st.markdown(f"<div style='display:flex;justify-content:space-between;gap:12px;color:#6B7482;font-size:13px'>"
                    f"<span>← 예측 Ra 낮음 · <b style='color:#1F2933'>생략 {n_skip}</b></span>"
                    f"<span>▲ 필수 · ◆ 우선 · ● 확인검사 · ┆ 설정 · ┃ 실제 생략 경계</span>"
                    f"<span><b style='color:{tone}'>설정 {ss.skip}% · {mode}</b> (안전 ≤{SAFE} · 효율 ≤{LIMIT})</span>"
                    f"<span><b style='color:#1F2933'>검사 {n - n_skip}</b> · 높음 →</span></div>",
                    unsafe_allow_html=True)
    with b2:
        if ss.approved:
            st.button("승인 취소", width="stretch", on_click=reset_approval)
        else:
            st.button("검사 계획 승인", type="primary", width="stretch", disabled=warn,
                      on_click=lambda: ss.update(approved=True))
