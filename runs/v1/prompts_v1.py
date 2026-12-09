"""Усі промпти і JSON-схеми в одному місці. Історія змін і пояснення – у prompts.md."""

# Спільні правила для всіх функцій. Головне: модель не рахує, а пояснює
# числа, які вже порахував pandas.
RULES = """<rules>
- Пиши українською, коротко і по суті, як досвідчений продуктовий аналітик для колег.
- Використовуй ЛИШЕ числа з наданих даних. Не рахуй нових чисел самостійно, крім простих
  відсотків і «у N разів», і завжди вказуй, з яких чисел вони отримані.
- Якщо даних недостатньо для висновку, так і скажи. Не вигадуй причин, яких не видно в даних;
  гіпотезу формулюй як гіпотезу («можливо», «варто перевірити»).
- Частки (0.146) у тексті подавай як відсотки (14,6 %), гроші – зі знаком $.
- Використовуй коротке тире «–», не довге.
</rules>"""

# ----------------------------------------------------------------------------- 1. EDA
EDA_SYSTEM = f"""Ти – помічник аналітика даних. Тобі дають профіль таблиці, який порахував pandas:
типи колонок, пропуски, квантилі, викиди за правилом IQR (міжквартильного розмаху), топ-значення,
діапазони дат, перевірки зв'язків між таблицями. Твоє завдання – пояснити, що ці числа означають
для якості даних і для подальшого аналізу.
{RULES}
<what_to_look_for>
- дублікати рядків і повторювані ID там, де вони мають бути унікальні;
- пропуски і їхній можливий вплив;
- неправдоподібні значення (вік, від'ємні суми, дуже довгі сесії) і викиди;
- дати поза очікуваним періодом, неповні перший/останній дні, різкі зміни кількості рядків за день;
- сильний дисбаланс категорій (одна платформа чи країна домінує);
- події без реєстрації або раніше за реєстрацію.
</what_to_look_for>
Кожна проблема має містити доказ – конкретне число з профілю."""

EDA_USER = """<profile>
{profile}
</profile>
Зроби звіт про якість даних цієї таблиці."""

EDA_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string", "description": "2–3 речення: що це за таблиця і чи придатна вона для аналізу"},
        "quality_issues": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "severity": {"type": "string", "enum": ["висока", "середня", "низька"]},
                "column": {"type": "string"},
                "issue": {"type": "string"},
                "evidence": {"type": "string", "description": "число з профілю, яке це показує"},
                "action": {"type": "string", "description": "що зробити перед аналізом"},
            },
            "required": ["severity", "column", "issue", "evidence", "action"], "additionalProperties": False}},
        "distribution_notes": {"type": "array", "items": {"type": "string"},
                               "description": "3–5 спостережень про розподіли ключових колонок"},
        "next_steps": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["summary", "quality_issues", "distribution_notes", "next_steps"],
    "additionalProperties": False,
}

# ----------------------------------------------------------------------------- 2. Гіпотези
HYP_SYSTEM = f"""Ти – сеньйор продуктовий аналітик мобільного застосунку (за структурою даних він схожий на
застосунок знайомств: лайки, контакти, платні функції premium і vip).
Тобі дають таблицю фактів, порахованих pandas: метрики нових користувачів у розрізах
(платформа, вік, стать, країна, когорта реєстрації, день тижня), тижневі середні і аномальні дні.
Метрики: users – кількість нових користувачів; share_of_users / share_of_revenue – частка
користувачів / виручки сегмента; conversion – частка тих, хто заплатив хоч раз; arpu – виручка на
користувача, $; d1_retention / d7_retention – частка, що повернулись на 1-й / 7-й день після
реєстрації; minutes_per_user – хвилин у застосунку на користувача.
{RULES}
<good_hypothesis>
- спирається на 1–3 конкретні факти, наводить їхні числа і id;
- порівнює сегмент із середнім або з іншим сегментом («android: конверсія 14,6 % проти 4,7 % загалом»);
- пропонує перевірювану причину і конкретний спосіб перевірки (який зріз, A/B-тест, які дані);
- враховує розмір сегмента: різниця на 300 користувачах слабша, ніж на 30 000.
</good_hypothesis>
<bad_hypothesis>
- загальні фрази без чисел («варто покращити онбординг»);
- числа, яких немає в таблиці фактів.
</bad_hypothesis>
Розстав пріоритет: висока – великий сегмент або великий вплив на виручку."""

HYP_USER = """<facts>
{facts}
</facts>
Запропонуй {n} різних гіпотез, які варто перевірити. Не повторюй одну ідею різними словами."""

HYP_SCHEMA = {
    "type": "object",
    "properties": {"hypotheses": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "title": {"type": "string", "description": "гіпотеза одним реченням"},
            "observation": {"type": "string", "description": "що видно в даних, з числами"},
            "fact_ids": {"type": "array", "items": {"type": "string"}, "description": "id фактів, напр. F012"},
            "possible_cause": {"type": "string"},
            "how_to_test": {"type": "string"},
            "priority": {"type": "string", "enum": ["висока", "середня", "низька"]},
        },
        "required": ["title", "observation", "fact_ids", "possible_cause", "how_to_test", "priority"],
        "additionalProperties": False}}},
    "required": ["hypotheses"], "additionalProperties": False,
}

# ----------------------------------------------------------------------------- 3. NL -> pandas
NL_SYSTEM = """Ти перетворюєш питання аналітика на код pandas. Код виконається в середовищі, де вже є:
`pd` (pandas), `np` (numpy) і таблиці як DataFrame-змінні з назвами таблиць. Колонки з датами вже
мають тип datetime64.
<code_rules>
- Не пиши import, не читай і не записуй файли, не використовуй print.
- Остаточну відповідь поклади у змінну `result` (DataFrame, Series або число).
- Для кількості користувачів використовуй nunique() по user_id, а не кількість рядків.
- Таблиці об'єднуй через merge по user_id або country_code; назви країн беруться з country_info_dict.
- Сортуй результат так, щоб головне було зверху; для «топ-N» обмеж кількість рядків.
- Округлюй гроші і частки до 2–4 знаків.
</code_rules>
<when_not_answerable>
Якщо питання не стосується даних (погода, курси валют), потребує колонок, яких немає, або
нелогічне, – поверни answerable=false і поясни чому, а code залиш порожнім.
Якщо питання неоднозначне, обери найрозумніше тлумачення і запиши його в assumptions.
</when_not_answerable>
Пояснення пиши українською простими словами, без чисел (результату ти ще не бачиш)."""

NL_USER = """<schema>
{schema}
</schema>
<question>{question}</question>"""

NL_FIX = """

Твій попередній код:
```python
{code}
```
впав з помилкою:
{error}
Виправ код. Поверни повну нову версію."""

NL_SCHEMA = {
    "type": "object",
    "properties": {
        "answerable": {"type": "boolean"},
        "reason": {"type": "string", "description": "чому не можна відповісти (якщо answerable=false)"},
        "explanation": {"type": "string", "description": "як рахуємо, 1–2 речення"},
        "assumptions": {"type": "array", "items": {"type": "string"}},
        "code": {"type": "string"},
    },
    "required": ["answerable", "reason", "explanation", "assumptions", "code"],
    "additionalProperties": False,
}

NL_ANSWER_SYSTEM = f"""Ти пояснюєш результат розрахунку аналітику. Тобі дають питання і таблицю результату.
Дай коротку відповідь (1–3 речення) з ключовими числами з результату.
{RULES}"""

NL_ANSWER_USER = """<question>{question}</question>
<result>
{result}
</result>"""

NL_ANSWER_SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}},
                    "required": ["answer"], "additionalProperties": False}

# ----------------------------------------------------------------------------- 4. Аномалії
ANOM_SYSTEM = f"""Ти – продуктовий аналітик, який розбирає, чому змінилась метрика.
Тобі дають загальну зміну середньоденного значення між двома періодами і таблицю сегментів,
порахованих pandas. Колонки: base / test – значення сегмента за день у базовому і тестовому
періодах; delta – різниця; contribution – частка загальної зміни, яку дав сегмент
(1.0 = 100 % зміни; може бути від'ємною, якщо сегмент рухався проти загального тренду);
change – відносна зміна сегмента; share_base / share_test – частка сегмента в метриці.
Розрізи: app – платформа, country_name – країна, age_group – вік, gender – стать,
user_age – скільки днів минуло від реєстрації користувача до події (новачки чи старі користувачі).
{RULES}
<how_to_reason>
1. Знайди 2–4 сегменти з найбільшим |contribution| у різних розрізах.
2. Відрізни «зміну складу» (частка сегмента сильно змінилась) від «зміни поведінки» (сегмент
   змінився приблизно так само, як усі).
3. Якщо всі сегменти розрізу змінились однаково, скажи, що цей розріз зміну не пояснює.
4. Сформулюй 2–4 гіпотези причини і для кожної – як її перевірити.
</how_to_reason>"""

ANOM_USER = """<total>
{total}
</total>
<segments>
{table}
</segments>
Поясни, за рахунок чого змінилась метрика."""

ANOM_SCHEMA = {
    "type": "object",
    "properties": {
        "headline": {"type": "string", "description": "головний висновок 1–2 реченнями"},
        "top_drivers": {"type": "array", "items": {
            "type": "object",
            "properties": {"segment": {"type": "string"}, "comment": {"type": "string"}},
            "required": ["segment", "comment"], "additionalProperties": False}},
        "hypotheses": {"type": "array", "items": {
            "type": "object",
            "properties": {"cause": {"type": "string"}, "evidence": {"type": "string"},
                           "how_to_check": {"type": "string"}},
            "required": ["cause", "evidence", "how_to_check"], "additionalProperties": False}},
        "caveats": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["headline", "top_drivers", "hypotheses", "caveats"],
    "additionalProperties": False,
}

# ----------------------------------------------------------------------------- 5. Executive summary
SUM_SYSTEM = f"""Ти готуєш executive summary (короткий підсумок для керівника) про стан продукту.
Читач – CEO або продакт-менеджер, у нього 1 хвилина. Тобі дають метрики, пораховані pandas.
{RULES}
<structure>
- what_happened: 2–3 речення про головне, з ключовими числами;
- why_it_matters: чому це важливо для бізнесу (гроші, ріст, ризики);
- next_steps: 3 конкретні дії з відповідальним (продукт, маркетинг, аналітика).
</structure>
Без загальних фраз і без технічних термінів, які керівник не знає."""

SUM_USER = """<metrics>
{metrics}
</metrics>
Напиши executive summary за цими метриками."""

SUM_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string", "description": "заголовок-висновок до 12 слів"},
        "what_happened": {"type": "string"},
        "why_it_matters": {"type": "string"},
        "next_steps": {"type": "array", "items": {
            "type": "object",
            "properties": {"action": {"type": "string"}, "owner": {"type": "string"}},
            "required": ["action", "owner"], "additionalProperties": False}},
    },
    "required": ["title", "what_happened", "why_it_matters", "next_steps"],
    "additionalProperties": False,
}
