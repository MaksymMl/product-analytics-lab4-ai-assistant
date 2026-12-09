"""Функція 1. Автоматичний EDA: pandas рахує профіль таблиці, LLM його пояснює."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import prompts
from .data import DESCRIPTIONS
from .factcheck import Check, check_numbers, report
from .llm import LLM


def _r(x, nd=4):
    """Округлення для JSON: numpy-типи -> звичайні числа."""
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else round(float(x), nd)
    return x


def profile(df: pd.DataFrame, name: str = "table") -> dict:
    """Профіль таблиці. Усі числа тут – від pandas, не від LLM."""
    p = {"table": name, "rows": len(df), "columns": df.shape[1],
         "exact_duplicate_rows": int(df.duplicated().sum()), "cols": {}}
    for c in df.columns:
        s = df[c]
        info = {"description": DESCRIPTIONS.get(name, {}).get(c, ""), "dtype": str(s.dtype), "nulls": int(s.isna().sum()),
                "null_share": _r(s.isna().mean()), "unique": int(s.nunique())}
        if pd.api.types.is_datetime64_any_dtype(s):
            per_day = s.dt.floor("D").value_counts().sort_index()
            # денні показники рахуємо за останні 30 днів: давній рідкий «хвіст» дат не має
            # робити звичайний день «аномальним» (у v2 медіана за весь діапазон дала 7 на день)
            recent = per_day[per_day.index > per_day.index.max() - pd.Timedelta(days=30)]
            full = recent.iloc[:-1] if len(recent) > 1 else recent
            last_day_ratio = recent.iloc[-1] / full.median() if len(recent) > 1 else 1
            monthly = s.dt.to_period("M").value_counts().sort_index().tail(6)
            info.update(min=str(s.min()), max=str(s.max()), days_with_rows=int(per_day.size),
                        rows_last_30_days_share=_r(recent.sum() / len(s)),
                        rows_per_day_last_30_min=int(full.min()), rows_per_day_last_30_median=_r(full.median()),
                        rows_per_day_last_30_max=int(full.max()),
                        busiest_day=str(full.idxmax().date()), quietest_day_last_30=str(full.idxmin().date()),
                        rows_by_month_last_6={str(k): int(v) for k, v in monthly.items()},
                        last_day_is_partial=bool(last_day_ratio < 0.6), last_timestamp=str(s.max()))
        elif pd.api.types.is_numeric_dtype(s) and not c.endswith("_id"):
            q1, q3 = s.quantile([0.25, 0.75])
            iqr = q3 - q1
            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            info.update(min=_r(s.min()), p25=_r(q1), median=_r(s.median()), p75=_r(q3), max=_r(s.max()),
                        mean=_r(s.mean()), std=_r(s.std()), zeros=int((s == 0).sum()),
                        negatives=int((s < 0).sum()),
                        iqr_outliers_low=int((s < lo).sum()), iqr_outliers_high=int((s > hi).sum()),
                        iqr_fence_high=_r(hi))
        elif c.endswith("_id"):
            info.update(is_unique=bool(s.is_unique), max_rows_per_id=int(s.value_counts().max()))
        else:
            top = s.value_counts(normalize=True).head(6)
            info["top_values"] = {str(k): _r(v) for k, v in top.items()}
        p["cols"][c] = info
    return p


def integrity(tables: dict[str, pd.DataFrame]) -> dict:
    """Перевірки між таблицями: «сироти» і події до реєстрації."""
    out = {}
    reg = tables.get("registrations")
    if reg is None:
        return out
    users = set(reg["user_id"])
    first = reg.set_index("user_id")["reg_dt"]
    for name, dt in (("sessions", "session_start_dt"), ("payments", "pay_dt")):
        t = tables.get(name)
        if t is None:
            continue
        orphan = ~t["user_id"].isin(users)
        before = t[dt] < t["user_id"].map(first)
        out[name] = {"rows": len(t), "rows_without_registration": int(orphan.sum()),
                     "rows_before_registration": int(before.sum())}
    return out


def facts_of(prof: dict) -> dict[str, float]:
    """Плоский словник чисел профілю («колонка | метрика») для перевірки тексту LLM."""
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    out = {k: v for k, v in prof.items() if num(v)}
    for col, info in prof["cols"].items():
        for k, v in info.items():
            if num(v):
                out[f"{col} | {k}"] = v
        for month, v in info.get("rows_by_month_last_6", {}).items():
            out[f"{col}={month} | rows"] = v
        for val, share in info.get("top_values", {}).items():
            out[f"{col}={val} | share"] = share
    for table, info in prof.get("integrity", {}).items():
        out.update({f"{table} | {k}": v for k, v in info.items()})
    return out


@dataclass
class EDAResult:
    profile: dict
    ai: dict
    checks: list[Check] = field(default_factory=list)

    def markdown(self) -> str:
        a = self.ai
        lines = [f"### EDA: `{self.profile['table']}`", "", a["summary"], "", "**Проблеми якості даних**", ""]
        for i in a["quality_issues"]:
            lines.append(f"- **[{i['severity']}] {i['column']}**: {i['issue']} *Доказ:* {i['evidence']} "
                         f"*Що робити:* {i['action']}")
        lines += ["", "**Розподіли**", ""] + [f"- {x}" for x in a["distribution_notes"]]
        lines += ["", "**Наступні кроки**", ""] + [f"- {x}" for x in a["next_steps"]]
        lines += ["", f"> {report(self.checks)}"]
        return "\n".join(lines)

    _repr_markdown_ = markdown


def auto_eda(df: pd.DataFrame, name: str, llm: LLM, extra: dict | None = None) -> EDAResult:
    """Профіль від pandas -> пояснення від LLM -> перевірка чисел у поясненні."""
    if df.empty:
        raise ValueError(f"Таблиця {name} порожня: аналізувати нічого")
    prof = profile(df, name)
    if extra:
        prof["integrity"] = extra
    ai = llm.ask_json("auto_eda", prompts.EDA_SYSTEM,
                      prompts.EDA_USER.format(profile=json.dumps(prof, ensure_ascii=False, indent=1)),
                      prompts.EDA_SCHEMA)
    text = json.dumps(ai, ensure_ascii=False)
    return EDAResult(prof, ai, check_numbers(text, facts_of(prof)))
