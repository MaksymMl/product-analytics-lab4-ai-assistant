"""Функція 4. Пояснення зміни метрики: який сегмент дав найбільший внесок.

Для адитивної метрики (сума по сегментах = загальне значення) внесок сегмента
= його зміна / загальна зміна. Якщо загальне DAU впало на 10 000, а DAU
android-користувачів упало на 6 000, внесок android = 60 %.
Усе рахує pandas; LLM отримує готову таблицю внесків і формулює гіпотези.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import pandas as pd

from . import metrics as M
from . import prompts
from .factcheck import Check, check_numbers, report
from .llm import LLM

METRICS = {  # метрика -> (таблиця подій, колонка дати, як рахувати за день)
    "new_users": ("registrations", "reg_dt", "nunique"),
    "dau": ("sessions", "session_start_dt", "nunique"),
    "sessions": ("sessions", "session_start_dt", "size"),
    "payers": ("payments", "pay_dt", "nunique"),
    "revenue": ("payments", "pay_dt", "sum"),
}
DIMS = ["app", "country_name", "age_group", "gender", "user_age"]


def _events(t: dict[str, pd.DataFrame], metric: str) -> pd.DataFrame:
    """Події метрики з атрибутами користувача з registrations."""
    table, dt, _ = METRICS[metric]
    reg = t["registrations"]
    attrs = reg[["user_id", "reg_dt", "app", "gender", "age", "country_code"]]
    if "country_info_dict" in t:
        attrs = attrs.merge(t["country_info_dict"], on="country_code", how="left")
    else:
        attrs = attrs.assign(country_name=attrs["country_code"])
    ev = t[table]
    if table == "sessions":
        ev = ev.drop_duplicates()
    ev = ev[["user_id", dt] + (["amount_usd"] if metric == "revenue" else [])]
    if table != "registrations":
        ev = ev.merge(attrs, on="user_id", how="left")
    else:
        ev = ev.merge(attrs.drop(columns="reg_dt"), on="user_id", how="left")
    ev["day"] = ev[dt].dt.floor("D")
    ev["age_group"] = pd.cut(ev["age"], M.AGE_BINS, labels=M.AGE_LABELS).astype(str)
    days = (ev["day"] - ev["reg_dt"].dt.floor("D")).dt.days
    ev["user_age"] = pd.cut(days, [-1, 6, 29, 10**6], labels=["0-6 днів", "7-29 днів", "30+ днів"]).astype(str)
    return ev


def _per_day(ev: pd.DataFrame, metric: str, keys: list[str]):
    """Середнє значення метрики за день (у розрізі keys, якщо вони задані)."""
    how = METRICS[metric][2]
    g = ev.groupby(["day", *keys], observed=True)
    daily = g["user_id"].nunique() if how == "nunique" else g.size() if how == "size" else g["amount_usd"].sum()
    n_days = ev["day"].nunique()
    if not keys:
        return daily.sum() / n_days
    return daily.groupby(level=keys).sum() / n_days


def contributions(t, metric: str, base: tuple[str, str], test: tuple[str, str],
                  dims=DIMS, top: int = 6) -> tuple[dict, pd.DataFrame]:
    """Таблиця внесків сегментів у зміну середньоденного значення метрики."""
    if metric not in METRICS:
        raise ValueError(f"Невідома метрика {metric}. Доступні: {', '.join(METRICS)}")
    ev = _events(t, metric)
    pick = lambda p: ev[(ev["day"] >= p[0]) & (ev["day"] <= p[1])]
    b, s = pick(base), pick(test)
    if b.empty or s.empty:
        raise ValueError("В одному з періодів немає даних. Перевірте дати.")
    tot_b, tot_s = _per_day(b, metric, []), _per_day(s, metric, [])
    delta = tot_s - tot_b
    rows = []
    for dim in dims:
        vb, vs = _per_day(b, metric, [dim]), _per_day(s, metric, [dim])
        seg = pd.concat({"base": vb, "test": vs}, axis=1).fillna(0)
        seg["delta"] = seg["test"] - seg["base"]
        seg["contribution"] = seg["delta"] / delta if delta else 0
        seg["change"] = seg["delta"] / seg["base"].where(seg["base"] > 0)
        seg["share_base"], seg["share_test"] = seg["base"] / seg["base"].sum(), seg["test"] / seg["test"].sum()
        seg = seg.reindex(seg["delta"].abs().sort_values(ascending=False).index).head(top)
        seg.insert(0, "dimension", dim)
        rows.append(seg.rename_axis("segment").reset_index())
    table = pd.concat(rows, ignore_index=True).round(4)
    total = {"metric": metric, "base_period": f"{base[0]} – {base[1]}", "test_period": f"{test[0]} – {test[1]}",
             "base_per_day": round(float(tot_b), 2), "test_per_day": round(float(tot_s), 2),
             "delta_per_day": round(float(delta), 2),
             "change": round(float(delta / tot_b), 4) if tot_b else None}
    return total, table


@dataclass
class Explanation:
    total: dict
    table: pd.DataFrame
    ai: dict
    checks: list[Check] = field(default_factory=list)

    def markdown(self) -> str:
        a, t = self.ai, self.total
        lines = [f"### Чому змінилась метрика `{t['metric']}`", "",
                 f"{t['base_period']}: **{t['base_per_day']:,.0f}** на день → {t['test_period']}: "
                 f"**{t['test_per_day']:,.0f}** на день ({t['change']:+.1%})".replace(",", " ").replace(".", ",").replace("%", " %"), "",
                 a["headline"], "", "**Головні сегменти змін**", ""]
        lines += [f"- **{d['segment']}**: {d['comment']}" for d in a["top_drivers"]]
        lines += ["", "**Гіпотези причини**", ""]
        lines += [f"{i}. {h['cause']} *Доказ:* {h['evidence']} *Як перевірити:* {h['how_to_check']}"
                  for i, h in enumerate(a["hypotheses"], 1)]
        if a.get("caveats"):
            lines += ["", "**Застереження:** " + " ".join(a["caveats"])]
        lines += ["", f"> {report(self.checks)}"]
        return "\n".join(lines)

    _repr_markdown_ = markdown


def explain_change(t, metric: str, base: tuple[str, str], test: tuple[str, str], llm: LLM) -> Explanation:
    total, table = contributions(t, metric, base, test)
    ai = llm.ask_json("explain_change", prompts.ANOM_SYSTEM,
                      prompts.ANOM_USER.format(total=json.dumps(total, ensure_ascii=False),
                                               table=table.to_csv(index=False)),
                      prompts.ANOM_SCHEMA)
    facts = {f"total | {k}": v for k, v in total.items() if isinstance(v, (int, float))}
    for r in table.itertuples():
        for c in ["base", "test", "delta", "contribution", "change", "share_base", "share_test"]:
            facts[f"{r.dimension}={r.segment} | {c}"] = getattr(r, c)
    facts["total | change"] = total["change"] or 0
    text = json.dumps(ai, ensure_ascii=False)
    return Explanation(total, table, ai, check_numbers(text, facts))
