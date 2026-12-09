"""CLI: python -m analyst <команда> [аргументи]

  eda <таблиця>                       – звіт про якість даних
  hypotheses [N]                      – N гіпотез із фактами
  ask "<питання>"                     – питання природною мовою -> pandas-код -> відповідь
  explain <метрика> <б1> <б2> <т1> <т2> – чому змінилась метрика (дати YYYY-MM-DD)
  summary                             – executive summary за останній тиждень
"""
import sys

from . import (LLM, LLMError, ask, auto_eda, executive_summary, explain_change, integrity, kpi_snapshot, load,
               suggest_hypotheses)


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd, args = argv[0], argv[1:]
    try:
        llm, t = LLM(), load()
        if cmd == "eda":
            name = args[0] if args else "registrations"
            res = auto_eda(t[name], name, llm, extra=integrity(t) if name == "registrations" else None)
        elif cmd == "hypotheses":
            res = suggest_hypotheses(t, llm, n=int(args[0]) if args else 7)
        elif cmd == "ask":
            res = ask(" ".join(args), t, llm)
        elif cmd == "explain":
            m, b1, b2, t1, t2 = args
            res = explain_change(t, m, (b1, b2), (t1, t2), llm)
        elif cmd == "summary":
            res = executive_summary(kpi_snapshot(t), llm)
        else:
            print(f"Невідома команда {cmd}\n{__doc__}")
            return 2
    except (LLMError, ValueError, KeyError) as e:
        print(f"Помилка: {e}")
        return 1
    print(res.markdown())
    print("\n" + llm.cost_report())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
