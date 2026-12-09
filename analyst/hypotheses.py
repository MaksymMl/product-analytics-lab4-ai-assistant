"""Функція 2. Генерація гіпотез, кожна з яких спирається на пронумеровані факти з даних."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from . import metrics as M
from . import prompts
from .factcheck import Check, check_numbers, report
from .llm import LLM

DIMS = ["app", "age_group", "gender", "country_name", "cohort", "reg_weekday"]
SEG_METRICS = ["users", "share_of_users", "share_of_revenue", "conversion", "arpu",
               "d1_retention", "d7_retention", "minutes_per_user"]


def fact_pack(t: dict[str, pd.DataFrame], top_countries: int = 8) -> pd.DataFrame:
    """Таблиця фактів: id, сегмент, метрика, значення, кількість користувачів у сегменті."""
    u = M.users_table(t)
    rows = []
    overall = M.segment_metrics(u.assign(all="всі нові користувачі"), "all", min_users=1)
    for dim in ["all", *DIMS]:
        seg = overall if dim == "all" else M.segment_metrics(u, dim)
        if dim == "country_name":
            seg = seg.head(top_countries)
        for value, r in seg.iterrows():
            for m in SEG_METRICS:
                if m == "share_of_users" and dim == "all":
                    continue
                rows.append({"segment": f"{dim}={value}", "metric": m, "value": r[m], "users": int(r["users"])})
    # тижневі ряди: видно зсуви рівня, яких не видно в середніх за весь період
    d = M.daily(t)
    d = d[d.index < d.index.max()]  # останній день неповний
    w = d.resample("W-SUN").mean()
    for week, r in w.iterrows():
        for m in ["new_users", "dau", "sessions", "revenue", "payers"]:
            rows.append({"segment": f"тиждень до {week.date()}", "metric": f"{m}_per_day", "value": r[m], "users": None})
    for _, a in M.anomalous_days(d).iterrows():  # d – без неповного останнього дня
        rows.append({"segment": f"день {a['day']}", "metric": f"{a['metric']}_change_vs_7d_median",
                     "value": a["change_vs_median"], "users": None})
    f = pd.DataFrame(rows)
    f.insert(0, "id", [f"F{i:03d}" for i in range(1, len(f) + 1)])
    f["value"] = f["value"].astype(float).round(4)
    return f


def facts_dict(f: pd.DataFrame) -> dict[str, float]:
    return {f"{r.segment} | {r.metric}": r.value for r in f.itertuples()}


@dataclass
class Hypotheses:
    facts: pd.DataFrame
    ai: dict
    checks: list[Check] = field(default_factory=list)
    bad_refs: list[str] = field(default_factory=list)

    def markdown(self) -> str:
        known = set(self.facts["id"])
        lines = ["### Гіпотези для перевірки", ""]
        for i, h in enumerate(self.ai["hypotheses"], 1):
            refs = ", ".join(r if r in known else f"~~{r}~~" for r in h["fact_ids"])
            lines += [f"**{i}. {h['title']}** (пріоритет: {h['priority']})", "",
                      f"- *Що бачимо:* {h['observation']}", f"- *Можлива причина:* {h['possible_cause']}",
                      f"- *Як перевірити:* {h['how_to_test']}", f"- *Факти:* {refs}", ""]
        if self.bad_refs:
            lines.append(f"> Увага: посилання на неіснуючі факти {', '.join(self.bad_refs)}.")
        lines.append(f"> {report(self.checks)}")
        return "\n".join(lines)

    _repr_markdown_ = markdown


def suggest_hypotheses(t: dict[str, pd.DataFrame], llm: LLM, n: int = 7) -> Hypotheses:
    f = fact_pack(t)
    table = f.to_csv(index=False)
    ai = llm.ask_json("suggest_hypotheses", prompts.HYP_SYSTEM, prompts.HYP_USER.format(n=n, facts=table),
                      prompts.HYP_SCHEMA)
    known = set(f["id"])
    bad = sorted({r for h in ai["hypotheses"] for r in h["fact_ids"] if r not in known})
    fd = facts_dict(f)
    key = {r.id: f"{r.segment} | {r.metric}" for r in f.itertuples()}
    checks = []
    for h in ai["hypotheses"]:  # кожну гіпотезу перевіряємо разом із фактами, які вона цитує
        text = " ".join([h["title"], h["observation"], h["possible_cause"]])
        checks += check_numbers(text, fd, cited=[key[i] for i in h["fact_ids"] if i in key])
    return Hypotheses(f, ai, checks, bad)
