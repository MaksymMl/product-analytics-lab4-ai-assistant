"""Розрахунок продуктових метрик pandas-ом. LLM ці числа не рахує, а лише читає."""
from __future__ import annotations

import numpy as np
import pandas as pd

AGE_BINS = [17, 24, 34, 44, 54, 120]
AGE_LABELS = ["18-24", "25-34", "35-44", "45-54", "55+"]


def users_table(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Один рядок на нового користувача (зареєстрованого в періоді даних) з його поведінкою."""
    reg, ses, pay = t["registrations"], t["sessions"].drop_duplicates(), t["payments"]
    start = ses["session_start_dt"].min().floor("D")
    u = reg[reg["reg_dt"] >= start].copy()
    u["reg_day"] = u["reg_dt"].dt.floor("D")
    u["age_group"] = pd.cut(u["age"], AGE_BINS, labels=AGE_LABELS).astype(str)
    u["reg_weekday"] = u["reg_dt"].dt.day_name()
    # у ЛР3 видно стрибок трафіку з 19 квітня: ділимо нових користувачів на дві когорти
    u["cohort"] = np.where(u["reg_dt"] < "2024-04-19", "до 19 квітня", "з 19 квітня")
    if "country_info_dict" in t:
        u = u.merge(t["country_info_dict"], on="country_code", how="left")
    else:
        u["country_name"] = u["country_code"]

    s = ses.merge(u[["user_id", "reg_day"]], on="user_id")
    s["day_n"] = (s["session_start_dt"].dt.floor("D") - s["reg_day"]).dt.days
    agg = s.groupby("user_id").agg(sessions=("duration", "size"), minutes=("duration", lambda x: x.sum() / 60),
                                   active_days=("day_n", "nunique"))
    d1 = s.loc[s["day_n"] == 1, "user_id"].unique()
    d7 = s.loc[s["day_n"] == 7, "user_id"].unique()
    p = pay.groupby("user_id").agg(payments=("amount_usd", "size"), revenue=("amount_usd", "sum"))
    u = u.merge(agg, on="user_id", how="left").merge(p, on="user_id", how="left")
    u[["sessions", "minutes", "active_days", "payments", "revenue"]] = (
        u[["sessions", "minutes", "active_days", "payments", "revenue"]].fillna(0))
    u["payer"] = u["payments"] > 0
    last = ses["session_start_dt"].max().floor("D")
    # утримання рахуємо лише для тих, у кого день 1 / день 7 вже настав
    u["d1"] = np.where(u["reg_day"] + pd.Timedelta(days=1) < last, u["user_id"].isin(d1), np.nan)
    u["d7"] = np.where(u["reg_day"] + pd.Timedelta(days=7) < last, u["user_id"].isin(d7), np.nan)
    return u


def segment_metrics(u: pd.DataFrame, by: str, min_users: int = 300) -> pd.DataFrame:
    """Стандартний набір метрик для кожного значення розрізу `by`."""
    g = u.groupby(by, observed=True)
    m = pd.DataFrame({
        "users": g.size(),
        "conversion": g["payer"].mean(),
        "arpu": g["revenue"].mean(),
        "sessions_per_user": g["sessions"].mean(),
        "minutes_per_user": g["minutes"].mean(),
        "d1_retention": g["d1"].mean(),
        "d7_retention": g["d7"].mean(),
    })
    m["share_of_users"] = m["users"] / m["users"].sum()
    m["share_of_revenue"] = g["revenue"].sum() / u["revenue"].sum()
    return m[m["users"] >= min_users].sort_values("users", ascending=False)


def daily(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Денні ряди: нові користувачі, DAU, сесії, виручка, платники."""
    ses, pay, reg = t["sessions"].drop_duplicates(), t["payments"], t["registrations"]
    day = lambda s: s.dt.floor("D")
    d = pd.DataFrame({
        "new_users": reg.groupby(day(reg["reg_dt"]))["user_id"].nunique(),
        "dau": ses.groupby(day(ses["session_start_dt"]))["user_id"].nunique(),
        "sessions": ses.groupby(day(ses["session_start_dt"])).size(),
        "revenue": pay.groupby(day(pay["pay_dt"]))["amount_usd"].sum(),
        "payers": pay.groupby(day(pay["pay_dt"]))["user_id"].nunique(),
    })
    d = d.loc[d.index >= ses["session_start_dt"].min().floor("D")].fillna(0)
    d.index.name = "day"
    return d


def anomalous_days(d: pd.DataFrame, z: float = 3.5, min_rel: float = 0.15) -> pd.DataFrame:
    """Дні, де метрика відхиляється від ковзної медіани за 7 днів більш ніж на z робастних сигм
    і водночас більш ніж на min_rel (15 %), щоб не ловити дрібні коливання."""
    rows = []
    for col in d.columns:
        s = d[col]
        med = s.rolling(7, center=True, min_periods=4).median()
        mad = (s - med).abs().rolling(7, center=True, min_periods=4).median() * 1.4826
        score = (s - med) / mad.clip(lower=0.05 * med)
        rel = (s - med) / med
        for day, sc in score[(score.abs() > z) & (rel.abs() > min_rel)].items():
            rows.append({"day": str(day.date()), "metric": col, "value": round(float(s[day]), 2),
                         "rolling_median": round(float(med[day]), 2), "change_vs_median": round(float(rel[day]), 3),
                         "robust_z": round(float(sc), 1)})
    return pd.DataFrame(rows)
