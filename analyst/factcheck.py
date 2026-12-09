"""Власна функція: програмна перевірка чисел у тексті від LLM.

LLM упевнено вигадує числа. Тому кожне число з її тексту ми шукаємо серед
чисел, які порахував pandas (`facts`). Число вважається підтвердженим, якщо
воно збігається з фактом із точністю до округлення, або з фактом × 100
(частка -> відсоток), або (коли поруч стоїть «раз» чи «%») з відношенням
чи зміною двох фактів однієї метрики («у 3 рази більше», «+25 %»).
Решта чисел позначаються як непідтверджені: аналітик має їх перевірити.
"""
from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass

MONTHS = r"(?:січ|лют|берез|квіт|трав|черв|лип|серп|верес|жовт|листоп|груд)"
NUM = re.compile(
    r"(?<![\w.])(\d{1,3}(?:[   ]\d{3})+|\d+)(?:[.,](\d+))?"  # 139 793 | 14,6 | 0.25
    r"(?:\s*(тис|млн|k|K))?"                                           # 5 тис.
)


@dataclass
class Check:
    text: str          # як число написане в тексті
    value: float       # розпізнане значення
    ok: bool           # знайдено серед фактів
    match: str = ""    # з яким фактом збіглось


# не метрики: дати 2024-04-19, id фактів F012, діапазони-мітки 35-44 / 0-6 днів / 20–25 хв, «топ-5»
LABELS = re.compile(r"\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2})?)?|\d{1,2}\.\d{2}\.\d{4}|\d{1,2}:\d{2}(?::\d{2})?|(?:останні|останніх|за)\s+\d+\s+дн\w*|\d+\s*%\s*сесій\s+тривають|\bF\d{3}\b|\d+\s*[-–]\s*\d+|"
                    r"\d+\+|(?i:топ|top)[- ]?\d+|\d+[-–]?(?:й|го|му|ий|ого)\b|\d+-денн\w*|\b0\d\b|\b[dDwW]\d+\b")


def _numbers(text: str):
    text = LABELS.sub(lambda m: " " * len(m.group(0)), text)
    for m in NUM.finditer(text):
        whole, frac, mult = m.group(1), m.group(2), m.group(3)
        after = text[m.end():m.end() + 8].lower()
        if re.match(r"\s*" + MONTHS, after):           # «19 квітня» – дата, не метрика
            continue
        v = float(re.sub(r"\D", "", whole) + ("." + frac if frac else ""))
        if not frac and not mult and (v <= 3 or 2000 <= v <= 2100):  # «2 рази», «1 платіж», роки
            continue
        if mult in ("тис", "k", "K"):
            v *= 1_000
        elif mult == "млн":
            v *= 1_000_000
        decimals = len(frac) if frac else 0
        yield m.group(0).strip(), v, decimals, bool(mult), after


def _close(x: float, c: float, decimals: int, rounded: bool, raw: str) -> bool:
    """Збіг із точністю, з якою число записане: 14,6 ~ 0.1459×100, 52 000 ~ 51 6xx…52 4xx."""
    if rounded:                                        # «~5 тис.» – грубе округлення
        return c != 0 and abs(x - c) / abs(c) <= 0.1
    tol = 0.5 * 10 ** -decimals
    if decimals == 0:                                  # 52 000 записано з точністю до тисяч
        digits = re.sub(r"\D", "", raw)
        zeros = len(digits) - len(digits.rstrip("0"))
        tol = 0.5 * 10 ** min(zeros, max(len(digits) - 2, 0))
        tol = max(tol, 0.5)
    return abs(x - c) <= tol + 1e-9


def _metric(key: str) -> str:
    """Ключі фактів мають вигляд «сегмент | метрика»."""
    return key.split("|")[-1].strip()


def check_numbers(text: str, facts: dict[str, float], cited: list[str] | None = None) -> list[Check]:
    """Повертає перевірку для кожного «значущого» числа в тексті.

    Відношення («у 3 рази») і зміни («+25 %») приймаються лише між фактами, які
    модель явно процитувала (`cited`) або які самі вже названі в цьому тексті.
    Інакше серед десятків тисяч пар будь-яке число «знайдеться» випадково.
    """
    base = {k: float(v) for k, v in facts.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)}
    # частки -> % (за модулем: «впала на 38,8 %» – це зміна −0.388)
    shares = {f"{k} ×100": abs(v) * 100 for k, v in base.items() if abs(v) <= 1.5}
    base = {**base, **{f"{k} (за модулем)": -v for k, v in base.items() if v < 0}}
    nums = list(_numbers(text))
    kind = lambda ctx: ("ratio" if re.match(r"\s*(раз|×|x\b)", ctx) else
                        "pct" if re.match(r"\s*(%|п\.\s*п|відсот)", ctx) else "value")

    # 1-й прохід: прямі збіги («14,6 %» шукаємо серед часток × 100, «52 000» – серед значень)
    out, anchors = [], set(cited or [])
    for raw, v, dec, rounded, ctx in nums:
        pool = {"value": base, "pct": shares, "ratio": {}}[kind(ctx)]
        hit = next((k for k, c in pool.items() if _close(v, c, dec, rounded, raw)), "")
        out.append(Check(raw, v, bool(hit), hit))
        if hit:
            anchors.add(hit.replace(" ×100", ""))
    # 2-й прохід: відношення і зміни між «якорями» – фактами, названими в тексті або процитованими
    anchors &= set(base)
    rel, pct = {}, {}
    for ka, kb in itertools.permutations(sorted(anchors), 2):
        a, b = base[ka], base[kb]
        if b:
            rel[f"{ka} / {kb}"] = a / b
            pct[f"({ka} / {kb} − 1) ×100"] = (a / b - 1) * 100
            if _metric(ka) == _metric(kb):
                pct[f"({ka} − {kb}) ×100"] = (a - b) * 100   # різниця часток у п.п.
    for chk, (raw, v, dec, rounded, ctx) in zip(out, nums):
        if chk.ok or kind(ctx) == "value":
            continue
        pool = rel if kind(ctx) == "ratio" else pct
        hit = next((k for k, c in pool.items() if _close(v, c, dec, rounded, raw)), "")
        chk.ok, chk.match = bool(hit), hit
    return out


def report(checks: list[Check]) -> str:
    """Короткий підсумок перевірки для виводу під текстом LLM."""
    if not checks:
        return "Перевірка чисел: у тексті немає чисел для перевірки."
    bad = [c for c in checks if not c.ok]
    s = f"Перевірка чисел: підтверджено {len(checks) - len(bad)} з {len(checks)}."
    if bad:
        s += " Не знайдено в даних: " + ", ".join(f"«{c.text}»" for c in bad) + " – перевірте вручну."
    return s
