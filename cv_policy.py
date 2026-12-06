"""대시보드 기준(불량 기준 Ra · 생략률 · 확인검사 비율)을 학습 122건 내부 교차검증 예측값(OOF)에 적용한 결과.

- OOF = results/team_oof_predictions_reproduced.csv 의 RF 회귀 · 5개 입력 (5-Fold × 4반복, fold 20개). 모델을 다시 학습하지 않는다.
- 규칙은 app.py classify와 같다(기준 T를 바꿀 수 있게 일반화):
    필수검사 = 예측 Ra > T / 우선검사 = 예측 Ra가 T−0.1 초과 또는 학습 fold에 없던 가공조건
    나머지 중 예측 Ra 낮은 순 floor(설정 × fold 건수)건(부족하면 있는 만큼) = 생략 후보, 그중 round(후보 × 확인검사 비율)건은 검사
  실제 불량 = 실측 Ra > T. 경계 동점 묶음 · 무작위 확인검사는 기댓값으로 센다.
- T = 0.8에서 experiments/13_feedback_1125.py [C]와 같은 값이 나오는지 __main__에서 확인한다.
- 고객 필수검사 품목은 데이터에 없어 반영하지 않는다. private/test_31.csv는 쓰지 않는다.
"""
import numpy as np
import pandas as pd

F5 = ["RPM", "Feedrate", "Feed_per_tooth", "Cutting_depth", "Clamping_torque"]


def prepare(oof, train):
    """OOF(RF 회귀 5var)에 '학습 fold에 없던 조건' 표시를 붙인다. 기준 T와 무관해서 한 번만 계산한다."""
    g = oof[(oof["model"] == "RandomForest") & (oof["task"] == "reg") & (oof["feature_set"] == "5var")] \
        if "model" in oof else oof
    g = g[["repeat", "fold", "run_id", "y_ra", "score"]].copy()
    cond = dict(zip(train["run_id"], map(tuple, train[F5].to_numpy())))
    g["cond"] = g["run_id"].map(cond)
    new = pd.Series(False, index=g.index)
    for (rep, fold), d in g.groupby(["repeat", "fold"]):
        seen = set(g.loc[(g["repeat"] == rep) & (g["fold"] != fold), "cond"])
        new.loc[d.index] = ~d["cond"].isin(seen)
    g["new"] = new
    return g.drop(columns="cond")


def _lowest(score, bad, k):
    """점수 낮은 순 k건에 든 불량 수(기댓값). 경계 동점 묶음은 묶음 안 무작위로 본다."""
    if k <= 0 or len(score) == 0:
        return 0.0
    d = pd.DataFrame({"s": np.round(score, 10), "b": bad.astype(float)}).groupby("s")["b"].agg(["size", "sum"])
    cn = np.concatenate([[0], d["size"].cumsum()])
    b = np.searchsorted(cn, k, side="right") - 1
    full = d["sum"].iloc[:b].sum()
    return full + ((k - cn[b]) / d["size"].iloc[b] * d["sum"].iloc[b] if b < len(d) else 0.0)


def evaluate(g, T, skip_pct, check_pct, border=0.1):
    """기준을 OOF에 적용. 건수는 반복(122건) 합산의 평균 · 최악, 포착률은 fold 평균(불량 0건 fold 제외)."""
    rows = []
    for (rep, fold), d in g.groupby(["repeat", "fold"]):
        pred, ra, new = d["score"].to_numpy(), d["y_ra"].to_numpy(), d["new"].to_numpy()
        bad = ra > T
        must = pred > T
        elig = ~must & ~new & ~(pred > T - border)
        n = len(d)
        k = min(int(np.floor(skip_pct / 100 * n + 1e-9)), int(elig.sum()))
        n_check = int(round(k * check_pct / 100))
        keep = (1 - n_check / k) if k else 0.0
        rows.append({"repeat": rep, "n": n, "skip": k - n_check, "nb": int(bad.sum()),
                     "miss": _lowest(pred[elig], bad[elig], k) * keep})
    f = pd.DataFrame(rows)
    fold_rate = (f["miss"] / f["nb"].replace(0, np.nan)).mean()
    rep = f.groupby("repeat")[["n", "skip", "nb", "miss"]].sum()
    return {"skip_rate": float((rep["skip"] / rep["n"]).mean()), "skip_n": float(rep["skip"].mean()),
            "n_bad": float(rep["nb"].mean()), "miss_mean": float(rep["miss"].mean()),
            "miss_worst": float(rep["miss"].max()), "hit": float(1 - fold_rate),
            "hit_pooled": float(1 - rep["miss"].sum() / rep["nb"].sum())}


if __name__ == "__main__":
    from pathlib import Path
    root = Path(__file__).resolve().parents[3]
    g = prepare(pd.read_csv(root / "results" / "team_oof_predictions_reproduced.csv"),
                pd.read_csv(root / "share" / "train_122.csv"))
    print("반복당 신규 조건", g.groupby("repeat")["new"].sum().mean())
    # experiments/13 [C] 기준값: 30%·10% → 실제 19.5건(16.0%), 놓친 불량 1.62·최악 2.00, Hit 97.6% (합산 1-2.8%)
    for s, c in [(10, 10), (20, 10), (30, 0), (30, 10)]:
        r = evaluate(g, 0.8, s, c)
        print(s, c, {k: round(v, 4) for k, v in r.items()})
    for T in (0.7, 0.9, 1.0, 1.2):
        print("T", T, {k: round(v, 4) for k, v in evaluate(g, T, 30, 10).items()})
