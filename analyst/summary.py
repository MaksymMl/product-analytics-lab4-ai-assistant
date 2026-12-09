"""Функція 5. Executive summary: метрики від pandas -> короткий текст для керівника."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import pandas as pd

from . import metrics as M
from . import prompts
from .factcheck import Check, check_numbers, report
from .llm import LLM


def kpi_snapshot(t: dict[str, pd.DataFrame], days: int = 7) -> dict:
    """Ключові метрики за останні `days` повних днів проти попередніх `days` днів."""
    d = M.daily(t)
    d = d[d.index < d.index.max()]  # останній день у вигрузці неповний
    cur, prev = d.iloc[-days:], d.iloc[-2 * days:-days]
    u = M.users_table(t)

    def block(x: pd.DataFrame) -> dict:
        new = u[u["reg_day"].isin(x.index)]
        return {
            "period": f"{x.index.min().date()} – {x.index.max().date()}",
            "new_users_total": int(x["new_users"].sum()),
            "dau_avg": round(float(x["dau"].mean()), 1),
            "revenue_total_usd": round(float(x["revenue"].sum()), 2),
            "payers_avg_per_day": round(float(x["payers"].mean()), 1),
            "arpdau_usd": round(float(x["revenue"].sum() / x["dau"].sum()), 4),
            "new_user_d1_retention": round(float(new["d1"].mean()), 4),
        }

    c, p = block(cur), block(prev)
    change = {k: round(c[k] / p[k] - 1, 4) for k in c if k != "period" and p[k]}
    whole = M.segment_metrics(u.assign(all="all"), "all", min_users=1).iloc[0]
    return {"current": c, "previous": p, "change_vs_previous": change,
            "whole_period": {"new_users": int(whole["users"]), "conversion_to_payer": round(float(whole["conversion"]), 4),
                             "d7_retention": round(float(whole["d7_retention"]), 4),
                             "revenue_from_new_users_usd": round(float(u["revenue"].sum()), 2)}}


def _facts(snap: dict) -> dict[str, float]:
    out = {}
    for block, vals in snap.items():
        for k, v in vals.items():
            if isinstance(v, (int, float)):
                out[f"{block} | {k}"] = v
    return out


@dataclass
class Summary:
    metrics: dict
    ai: dict
    checks: list[Check] = field(default_factory=list)

    def markdown(self) -> str:
        a = self.ai
        lines = [f"### {a['title']}", "", f"**Що сталось.** {a['what_happened']}", "",
                 f"**Чому це важливо.** {a['why_it_matters']}", "", "**Що робити далі**", ""]
        lines += [f"{i}. {s['action']} *({s['owner']})*" for i, s in enumerate(a["next_steps"], 1)]
        lines += ["", f"> {report(self.checks)}"]
        return "\n".join(lines)

    _repr_markdown_ = markdown


def executive_summary(metrics: dict, llm: LLM, context: str = "") -> Summary:
    """metrics – будь-який словник уже порахованих чисел (наприклад, з kpi_snapshot)."""
    if not metrics:
        raise ValueError("Немає метрик для підсумку")
    body = json.dumps(metrics, ensure_ascii=False, indent=1)
    if context:
        body += f"\n\nДодатковий контекст від аналітика: {context}"
    ai = llm.ask_json("executive_summary", prompts.SUM_SYSTEM, prompts.SUM_USER.format(metrics=body),
                      prompts.SUM_SCHEMA)
    text = json.dumps(ai, ensure_ascii=False)
    return Summary(metrics, ai, check_numbers(text, _facts(metrics)))
