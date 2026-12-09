"""Збирає demo.ipynb (без виводів). Виконати: jupyter nbconvert --to notebook --execute --inplace demo.ipynb"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# AI-асистент продуктового аналітика: демонстрація

Мельник М.І., ІП-32. Лабораторна робота №4.

**Принцип роботи:** pandas рахує всі числа → модель Gemini отримує готові числа і пояснює їх українською
у вигляді JSON за схемою → модуль `factcheck` знаходить у тексті моделі кожне число і перевіряє, чи
воно справді є в даних.

**Датасет:** мобільний застосунок (той самий, що в ЛР3). Сесії і платежі – 5 квітня – 11 травня 2024;
реєстрації (202 382 рядки) містять і давніх користувачів, а нових за цей період – 139 793.
Також сесії (1 507 685 рядків), платежі (11 330) і довідники країн і типів покупок.
""")
code("""
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
from analyst import *

pd.set_option("display.width", 200, "display.max_columns", 20)
llm = LLM()            # ключ береться з .env (GEMINI_API_KEY)
t = load()             # усі таблиці з data/*.csv.gz
print("Ланцюжок моделей:", ", ".join(llm.models))
pd.DataFrame({n: [len(d), d.shape[1]] for n, d in t.items()}, index=["рядків", "колонок"]).T
""")

md("""
## Функція 1. Автоматичний EDA

`profile()` рахує pandas-ом типи, пропуски, квантилі, викиди за правилом IQR (міжквартильного
розмаху), топ-значення і діапазони дат. `integrity()` перевіряє зв'язки між таблицями.
LLM отримує лише цей профіль і пише висновки про якість даних.
""")
code("""
prof = profile(t["registrations"], "registrations")
pd.DataFrame(prof["cols"]).T
""")
code("""
eda_reg = auto_eda(t["registrations"], "registrations", llm, extra=integrity(t))
eda_reg
""")
code("""
eda_ses = auto_eda(t["sessions"], "sessions", llm)
eda_ses
""")
code("""
fig, ax = plt.subplots(1, 3, figsize=(15, 3.5))
t["registrations"]["age"].plot.hist(bins=40, ax=ax[0], color="#2563eb", title="Вік користувачів")
(t["sessions"]["duration"] / 60).clip(upper=90).plot.hist(bins=45, ax=ax[1], color="#2563eb",
                                                         title="Тривалість сесії, хв (90 = 90+)")
r = t["registrations"]
r[r["reg_dt"] >= "2024-04-05"].set_index("reg_dt").resample("D").size().plot(ax=ax[2], color="#2563eb",
                                                                             title="Реєстрацій за день")
for a in ax: a.set_ylabel("")
plt.tight_layout()
""")

md("""
## Функція 2. Генерація гіпотез

`fact_pack()` рахує ~270 фактів: метрики нових користувачів у розрізах платформи, віку, статі, країни,
когорти реєстрації і дня тижня, тижневі середні і аномальні дні. Кожен факт має id (F001…).
Модель має посилатися на id, і ми перевіряємо, що такі факти існують, а числа в тексті з ними збігаються.
""")
code("""
facts = fact_pack(t)
print(len(facts), "фактів")
facts[facts["segment"].str.startswith("app=")].pivot(index="segment", columns="metric", values="value").round(3)
""")
code("""
hyp = suggest_hypotheses(t, llm, n=7)
hyp
""")

md("""
## Функція 3. Питання природною мовою → pandas

Модель бачить лише схему таблиць (колонки, типи, пояснення і 3 рядки-приклади), генерує код,
код перевіряється (без import, файлів, eval) і виконується. Якщо код падає, помилка повертається
моделі на виправлення (до 3 спроб). Код завжди показується, щоб аналітик міг перевірити логіку.
""")
code("""
a1 = ask("Покажи топ-10 країн за виручкою у квітні 2024", t, llm)
a1
""")
code("""
a2 = ask("Яка частка нових користувачів кожної платформи зробила хоча б один платіж?", t, llm)
a2
""")
code("""
# питання CEO з умови: «що ти думаєш про сегмент power users?»
a3 = ask("Хто такі power users: візьми топ-5% користувачів за кількістю сесій і порівняй їх з рештою "
         "за кількістю сесій, тривалістю, конверсією в платника і виручкою на користувача", t, llm)
a3
""")
md("**Крайні випадки:** питання не про дані і питання про колонку, якої немає.")
code("""
ask("Яка погода була в Києві 20 квітня?", t, llm)
""")
code("""
ask("Які рекламні канали принесли найбільше реєстрацій?", t, llm)
""")

md("""
## Функція 4. Пояснення аномалій

У ЛР3 на дашборді було видно, що після піку 28 квітня DAU падає, хоча реєстрацій більшає.
Порівнюємо тиждень 22–28 квітня з тижнем 29 квітня – 5 травня. Внесок сегмента = його зміна /
загальна зміна (рахує pandas), модель лише формулює гіпотези.
""")
code("""
exp = explain_change(t, "dau", ("2024-04-22", "2024-04-28"), ("2024-04-29", "2024-05-05"), llm)
exp
""")
code("""
top = exp.table.reindex(exp.table["contribution"].abs().sort_values(ascending=False).index).head(10)
ax = top.assign(label=top["dimension"] + ": " + top["segment"]).set_index("label")["contribution"][::-1] \\
        .plot.barh(figsize=(8, 4), color="#2563eb", title="Внесок сегмента у падіння DAU (1 = 100 %)")
ax.set_ylabel("")
plt.tight_layout()
""")
code("""
exp_rev = explain_change(t, "revenue", ("2024-04-12", "2024-04-18"), ("2024-04-19", "2024-04-25"), llm)
exp_rev
""")

md("""
## Функція 5. Executive summary

`kpi_snapshot()` рахує ключові метрики за останній повний тиждень проти попереднього.
Модель пише короткий текст для керівника: що сталось, чому це важливо, що робити.
""")
code("""
snap = kpi_snapshot(t)
pd.DataFrame({"поточний": snap["current"], "попередній": snap["previous"]}).assign(
    зміна=pd.Series(snap["change_vs_previous"]))
""")
code("""
summ = executive_summary(snap, llm)
summ
""")

md("""
## Функція 6 (власна). Перевірка чисел у відповідях LLM

Кожне число з тексту моделі шукається серед чисел, порахованих pandas: напряму, як частка × 100 (відсоток),
або як відношення / зміна двох фактів однієї метрики, якщо поруч стоїть «раз» або «%». Нижче – підсумок
перевірок за всіма викликами і тест на навмисно вигаданих числах.
""")
code("""
results = {"EDA registrations": eda_reg, "EDA sessions": eda_ses, "Гіпотези": hyp, "Топ-10 країн": a1,
           "Конверсія платформ": a2, "Power users": a3, "Аномалія DAU": exp, "Аномалія виручки": exp_rev,
           "Executive summary": summ}
pd.DataFrame([{"функція": k, "чисел у тексті": len(r.checks), "підтверджено": sum(c.ok for c in r.checks),
               "не знайдено": ", ".join(c.text for c in r.checks if not c.ok)} for k, r in results.items()])
""")
code("""
fake = ("Конверсія на android 14,6 %, це у 3,1 раза вище, ніж загалом. "
        "Виручка зросла на 47 %, а DAU сягнув 52 000.")   # 47 % і 52 000 вигадані
facts_d = {f"{r.segment} | {r.metric}": r.value for r in facts.itertuples()}
for c in check_numbers(fake, facts_d):
    print(f"{c.text:>8}  {'OK ' if c.ok else 'НІ '} {c.match}")
""")

md("""
**Наскільки перевірка строга.** Підставляємо 500 випадкових чисел і дивимось, яка частка з них
«випадково» знайдеться серед фактів. Це частка хибних підтверджень, тобто межа надійності перевірки.
""")
code("""
import random
random.seed(1)
def accept_rate(gen, n=500):
    r = [check_numbers(gen(), facts_d) for _ in range(n)]
    r = [x[0].ok for x in r if x]
    return round(sum(r) / len(r), 3)
pd.Series({
    "ціле 100–60 000": accept_rate(lambda: f"{random.randint(100, 60000)} користувачів"),
    "відсоток з 1 знаком": accept_rate(lambda: f"{random.uniform(0, 100):.1f} %".replace(".", ",")),
    "«у N раз» без якорів": accept_rate(lambda: f"у {random.uniform(1, 10):.1f} раза".replace(".", ",")),
    "гроші $0,10–5,00": accept_rate(lambda: "$" + f"{random.uniform(0.1, 5):.2f}".replace(".", ",")),
}, name="частка хибних підтверджень")
""")

md("## Крайні випадки без звернення до LLM")
code("""
for name, f in [("порожня таблиця", lambda: auto_eda(t["payments"].iloc[0:0], "payments", llm)),
                ("невідома метрика", lambda: explain_change(t, "ltv", ("2024-04-01", "2024-04-07"),
                                                            ("2024-04-08", "2024-04-14"), llm)),
                ("період без даних", lambda: explain_change(t, "dau", ("2023-01-01", "2023-01-07"),
                                                            ("2023-01-08", "2023-01-14"), llm))]:
    try:
        f()
    except ValueError as e:
        print(f"{name}: {e}")
""")
code("""
print(llm.cost_report())
pd.DataFrame([vars(c) for c in llm.log])
""")
code("""
# зберігаємо відповіді цього прогону для документації промптів (prompts.md)
from pathlib import Path
Path("runs/v2").mkdir(parents=True, exist_ok=True)
for k, r in results.items():
    Path(f"runs/v2/{k}.md").write_text(r.markdown(), encoding="utf-8")
print("збережено", len(results), "відповідей у runs/v2")
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "demo.ipynb")
print("demo.ipynb:", len(C), "клітинок")
