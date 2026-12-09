"""Проганяє всі функції асистента і зберігає відповіді в runs/<версія>_*.md (для prompts.md)."""
import sys
from pathlib import Path

from analyst import (LLM, ask, auto_eda, executive_summary, explain_change, integrity, kpi_snapshot, load,
                     suggest_hypotheses)

tag = sys.argv[1] if len(sys.argv) > 1 else "v1"
only = set(sys.argv[2:])
out = Path("runs")
out.mkdir(exist_ok=True)
llm, t = LLM(), load()
jobs = {
    "eda_registrations": lambda: auto_eda(t["registrations"], "registrations", llm, extra=integrity(t)),
    "eda_sessions": lambda: auto_eda(t["sessions"], "sessions", llm),
    "hypotheses": lambda: suggest_hypotheses(t, llm, n=7),
    "ask_top10": lambda: ask("Покажи топ-10 країн за виручкою у квітні 2024", t, llm),
    "ask_conversion": lambda: ask("Яка частка нових користувачів кожної платформи зробила хоча б один платіж?", t, llm),
    "ask_power": lambda: ask("Хто такі power users: візьми топ-5% користувачів за кількістю сесій і порівняй їх з "
                             "рештою за кількістю сесій, тривалістю, конверсією в платника і виручкою на користувача", t, llm),
    "ask_weather": lambda: ask("Яка погода була в Києві 20 квітня?", t, llm),
    "ask_channels": lambda: ask("Які рекламні канали принесли найбільше реєстрацій?", t, llm),
    "explain_dau": lambda: explain_change(t, "dau", ("2024-04-22", "2024-04-28"), ("2024-04-29", "2024-05-05"), llm),
    "explain_revenue": lambda: explain_change(t, "revenue", ("2024-04-12", "2024-04-18"), ("2024-04-19", "2024-04-25"), llm),
    "summary": lambda: executive_summary(kpi_snapshot(t), llm),
}
for name, job in jobs.items():
    if only and name not in only:
        continue
    try:
        text = job().markdown()
    except Exception as e:  # фіксуємо і помилки – це теж результат прогону
        text = f"ПОМИЛКА: {type(e).__name__}: {e}"
    (out / f"{tag}_{name}.md").write_text(text, encoding="utf-8")
    print(f"--- {name}: {text.splitlines()[-1][:160]}", flush=True)
print(llm.cost_report())
