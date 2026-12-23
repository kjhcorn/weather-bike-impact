"""비가 오면 따릉이 대여가 얼마나 줄어드는가: 단순 비교 → 통제 회귀 → 검증

데이터: UCI Seoul Bike Sharing Demand (서울 열린데이터광장 대여 건수 + 기상청 관측, 2017-12 ~ 2018-11, 시간 단위)
실행: python -m src.analysis
"""
from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

RAW = Path("data/raw/SeoulBikeData.csv")
OUT = Path("results")


def load() -> pd.DataFrame:
    b = pd.read_csv(RAW, encoding="latin1")
    b.columns = ["date", "rentals", "hour", "temp", "humidity", "wind", "visibility", "dew",
                 "solar", "rain", "snow", "season", "holiday", "functioning"]
    b["date"] = pd.to_datetime(b["date"], format="%d/%m/%Y")
    b = b.sort_values(["date", "hour"]).reset_index(drop=True)
    # 앞뒤 시간의 비: 운영 중단일을 빼기 전에 만들어야 시간 순서가 끊기지 않음
    b["rain_prev1"] = (b["rain"].shift(1) > 0).astype(int)
    b["rain_prev2_3"] = ((b["rain"].shift(2) > 0) | (b["rain"].shift(3) > 0)).astype(int)
    b["rain_lead3"] = (b["rain"].shift(-3) > 0).astype(int)  # 3시간 뒤의 비: 위약(placebo) 검사용
    for k in (1, 2, 3):  # 사건 연구용: k시간 뒤/전에 비가 왔는지 각각
        b[f"lead{k}"] = (b["rain"].shift(-k) > 0).astype(int)
        b[f"lag{k}"] = (b["rain"].shift(k) > 0).astype(int)
    b = b[b["functioning"] == "Yes"].copy()               # 운영 안 한 날 13일(295시간)은 대여 0이라 제외
    b["rained"] = (b["rain"] > 0).astype(int)
    b["rain_level"] = pd.cut(b["rain"], [-0.01, 0, 1, 4, 100], labels=["없음", "약(1mm 이하)", "보통(1~4mm)", "강(4mm 초과)"])
    b["snowed"] = (b["snow"] > 0).astype(int)
    b["weekend"] = b["date"].dt.dayofweek >= 5
    b["daytype"] = np.where(b["holiday"] == "Holiday", "휴일", np.where(b["weekend"], "주말", "평일"))
    b["month"] = b["date"].dt.month
    # 기온 3도 구간. 양 끝은 표본이 적어 -11도 이하, 34도 초과로 묶음
    b["temp_bin"] = pd.cut(b["temp"].clip(-11, 34.9), [-99] + list(range(-8, 35, 3)) + [99]).astype(str)
    b["log_rentals"] = np.log1p(b["rentals"])
    return b


def pct(coef: float) -> float:
    """로그 모형 계수 → 퍼센트 변화"""
    return float(np.exp(coef) - 1)


def fit(formula: str, df: pd.DataFrame):
    """포아송 회귀(대여 건수를 그대로 씀). 계수 b → exp(b)-1 = 퍼센트 변화.
    로그 변환 회귀와 달리 원래 단위로 되돌릴 때 보정이 필요 없어 '줄어든 건수' 계산에 맞음.
    같은 날의 시간끼리는 오차가 묶여 있으므로 날짜 단위 군집 표준오차."""
    return smf.glm(formula, df, family=sm.families.Poisson()).fit(
        cov_type="cluster", cov_kwds={"groups": df["date"].dt.strftime("%Y%m%d").astype(int)})


def effect(model, term: str) -> dict:
    lo, hi = model.conf_int().loc[term]
    return {"pct": round(pct(model.params[term]) * 100, 1),
            "ci_low": round(pct(lo) * 100, 1), "ci_high": round(pct(hi) * 100, 1),
            "p": float(model.pvalues[term])}


def main() -> dict:
    OUT.mkdir(exist_ok=True)
    df = load()
    res = {"rows": len(df), "days": int(df["date"].nunique()), "rain_hours": int(df["rained"].sum()),
           "rain_hour_share": round(df["rained"].mean() * 100, 1)}

    # 0) 단순 비교
    m = df.groupby("rained")["rentals"].mean()
    res["naive"] = {"no_rain_mean": round(m[0]), "rain_mean": round(m[1]), "pct": round((m[1] / m[0] - 1) * 100, 1)}

    controls = "C(hour) * C(daytype) + C(month) + C(temp_bin) + snowed"
    # 같은 날 안에서만 비교. 휴일·주말 여부는 날짜 고정효과에 흡수되므로 시간대별 기울기로만 넣음
    df["offday"] = (df["daytype"] != "평일").astype(int)
    for h in range(1, 24):  # 0시는 기준. 24개를 다 넣으면 휴일 여부(날짜에 흡수됨)와 겹쳐 계수가 정해지지 않음
        df[f"off_h{h}"] = df["offday"] * (df["hour"] == h)
    within = "C(date_id) + C(hour) + " + " + ".join(f"off_h{h}" for h in range(1, 24)) + " + C(temp_bin) + snowed"
    df["date_id"] = df["date"].dt.strftime("%Y%m%d")

    # 1) 통제 회귀: 시간대×요일유형, 월, 기온 구간, 눈
    m1 = fit(f"rentals ~ rained + {controls}", df)
    res["adjusted"] = effect(m1, "rained")

    # 2) 위약 검사: 3시간 '뒤'의 비는 지금 대여에 영향이 없어야 정상
    m2 = fit(f"rentals ~ rain_lead3 + rained + rain_prev1 + rain_prev2_3 + {controls}", df)
    res["placebo_lead3_adjusted"] = effect(m2, "rain_lead3")
    del m2; gc.collect()

    # 3) 같은 날 안에서 비교(날짜 고정효과): 날씨가 나쁜 날 전체의 분위기(예보, 흐림)를 걷어냄
    m3 = fit(f"rentals ~ rained + rain_prev1 + rain_prev2_3 + {within}", df)
    res["within_day"] = {k: effect(m3, k) for k in ["rained", "rain_prev1", "rain_prev2_3"]}
    m4 = fit(f"rentals ~ rain_lead3 + rained + rain_prev1 + rain_prev2_3 + {within}", df)
    res["placebo_lead3_within_day"] = effect(m4, "rain_lead3")
    del m4; gc.collect()

    # 3-1) 사건 연구: 비 오기 3시간 전부터 그친 뒤 3시간까지 각각의 효과를 한 모형에서
    ev_terms = ["lead3", "lead2", "lead1", "rained", "lag1", "lag2", "lag3"]
    m_ev = fit(f"rentals ~ {' + '.join(ev_terms)} + {within}", df)
    res["event_study_within_day"] = {k: effect(m_ev, k) for k in ev_terms}
    del m_ev; gc.collect()
    # 3-2) 비 오기 전 하락이 '예보를 보고 안 나감'인지 '비 오기 전 흐린 날씨'인지: 습도·일사량을 넣으면 줄어드는지
    m_ev2 = fit(f"rentals ~ {' + '.join(ev_terms)} + humidity + solar + {within}", df)
    res["event_study_with_humidity_solar"] = {k: effect(m_ev2, k) for k in ["lead3", "lead2", "lead1"]}
    del m_ev2; gc.collect()

    # 4) 비의 세기별 (같은 날 안 비교)
    m5 = fit(f"rentals ~ C(rain_level, Treatment('없음')) + rain_prev1 + rain_prev2_3 + {within}", df)
    res["by_level_within_day"] = {lvl: effect(m5, f"C(rain_level, Treatment('없음'))[T.{lvl}]")
                                  for lvl in ["약(1mm 이하)", "보통(1~4mm)", "강(4mm 초과)"]}
    del m5; gc.collect()

    # 5) 나쁜 통제의 예: 습도·가시거리·일사량은 비 때문에 바뀌는 값이라 넣으면 비의 효과를 깎아 먹음
    m6 = fit(f"rentals ~ rained + rain_prev1 + rain_prev2_3 + humidity + visibility + solar + {within}", df)
    res["over_controlled_within_day"] = effect(m6, "rained")
    del m6; gc.collect()

    # 6) 비 오는 시간 + 그친 뒤 3시간 동안 줄어든 대여: 비 변수를 모두 0으로 바꾼 예측과 실제 예측의 차이
    affected = df[(df["rained"] + df["rain_prev1"] + df["rain_prev2_3"]) > 0]
    no_rain = affected.assign(rained=0, rain_prev1=0, rain_prev2_3=0)
    with_rain_pred = m3.predict(affected).sum()
    no_rain_pred = m3.predict(no_rain).sum()
    res["lost_rides_within_day"] = {
        "affected_hours": len(affected),
        "actual": int(affected["rentals"].sum()),
        "model_with_rain": int(with_rain_pred),
        "model_no_rain": int(no_rain_pred),
        "lost": int(no_rain_pred - with_rain_pred),
        "share_of_year_pct": round((no_rain_pred - with_rain_pred) / (df["rentals"].sum() + no_rain_pred - with_rain_pred) * 100, 1),
    }

    # 7) 기온 곡선(같은 날 안 비교로는 기온 효과가 대부분 흡수되므로, 월 통제 모형 m1에서 읽음)
    temp = {k.split("[T.")[1].rstrip("]") + "]": round(pct(v) * 100, 1)
            for k, v in m1.params.items() if k.startswith("C(temp_bin)")}
    res["temp_reference_bin"] = sorted(df["temp_bin"].unique())[0]
    res["temp_curve_vs_coldest_bin"] = temp
    res["pseudo_r2_adjusted"] = round(1 - m1.deviance / m1.null_deviance, 3)
    res["pseudo_r2_within_day"] = round(1 - m3.deviance / m3.null_deviance, 3)

    (OUT / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    df.to_csv(OUT / "clean.csv", index=False)
    return res


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, indent=1))
