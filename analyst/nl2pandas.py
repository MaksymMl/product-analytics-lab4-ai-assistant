"""Функція 3. Питання природною мовою -> pandas-код -> виконання -> результат.

Код завжди показується користувачу. Перед виконанням він проходить перевірку
через AST (дерево синтаксису Python): заборонені import, доступ до файлів,
eval/exec і «приховані» атрибути з подвійним підкресленням.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import prompts
from .data import schema_text
from .factcheck import Check, check_numbers, report
from .llm import LLM

FORBIDDEN_CALLS = {"eval", "exec", "compile", "open", "input", "__import__", "getattr", "setattr", "delattr",
                   "globals", "locals", "vars", "breakpoint", "exit", "quit"}
FORBIDDEN_ATTRS = ("to_csv", "to_excel", "to_pickle", "to_sql", "to_parquet", "to_json", "to_clipboard", "read_",
                   "load", "save", "fromfile", "tofile", "io", "os", "sys", "system", "popen")
SAFE_BUILTINS = {n: __builtins__[n] if isinstance(__builtins__, dict) else getattr(__builtins__, n)
                 for n in ["len", "min", "max", "sum", "round", "sorted", "range", "list", "dict", "set", "tuple",
                           "abs", "str", "int", "float", "bool", "zip", "enumerate", "any", "all", "isinstance"]}


class UnsafeCode(ValueError):
    pass


def validate(code: str) -> None:
    """Кидає UnsafeCode, якщо в коді є щось, крім роботи з таблицями."""
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
            raise UnsafeCode("import і global заборонені: pd, np і таблиці вже доступні")
        if isinstance(node, ast.Name) and (node.id in FORBIDDEN_CALLS or node.id.startswith("__")):
            raise UnsafeCode(f"заборонене ім'я: {node.id}")
        if isinstance(node, ast.Attribute) and (node.attr.startswith("__") or node.attr.startswith(FORBIDDEN_ATTRS)):
            raise UnsafeCode(f"заборонений атрибут: .{node.attr}")
    if not any(isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "result" for t in n.targets)
               for n in ast.walk(tree)):
        raise UnsafeCode("код має записати відповідь у змінну result")


def run(code: str, tables: dict[str, pd.DataFrame]):
    validate(code)
    env = {"__builtins__": SAFE_BUILTINS, "pd": pd, "np": np,
           **{k: v.copy() for k, v in tables.items()}}  # копії: код не зіпсує оригінальні дані
    exec(compile(code, "<llm>", "exec"), env)
    return env["result"]


def _as_facts(result) -> dict[str, float]:
    """Числа з результату для перевірки фінальної відповіді."""
    if isinstance(result, (int, float, np.number)):
        return {"result": float(result)}
    if isinstance(result, pd.Series):
        result = result.to_frame()
    if isinstance(result, pd.DataFrame):
        df = result.head(50).reset_index()
        return {f"{i}:{c} | {c}": float(v) for i, r in df.iterrows() for c, v in r.items()
                if isinstance(v, (int, float, np.number)) and not isinstance(v, bool)}
    return {}


@dataclass
class Answer:
    question: str
    ai: dict
    code: str = ""
    result: object = None
    error: str = ""
    attempts: int = 0
    answer: str = ""
    checks: list[Check] = field(default_factory=list)

    def markdown(self) -> str:
        lines = [f"**Питання:** {self.question}", ""]
        if not self.ai.get("answerable", True):
            return "\n".join(lines + [f"Не можу відповісти на основі цих даних: {self.ai['reason']}"])
        lines += [f"**Як рахую:** {self.ai['explanation']}", ""]
        if self.ai.get("assumptions"):
            lines += ["**Припущення:** " + "; ".join(self.ai["assumptions"]), ""]
        lines += ["```python", self.code, "```", ""]
        if self.error:
            lines.append(f"Помилка після {self.attempts} спроб: `{self.error}`")
        else:
            res = self.result
            if isinstance(res, (pd.DataFrame, pd.Series)):
                res = res.head(20).to_markdown() if hasattr(res, "to_markdown") else res.head(20).to_string()
            lines += ["**Результат:**", "", str(res), ""]
            if self.answer:
                lines += [f"**Відповідь:** {self.answer}", "", f"> {report(self.checks)}"]
        return "\n".join(lines)

    _repr_markdown_ = markdown


def ask(question: str, tables: dict[str, pd.DataFrame], llm: LLM, max_attempts: int = 3,
        interpret: bool = True) -> Answer:
    """Генерує код, виконує його; при помилці надсилає її моделі на виправлення."""
    schema = schema_text(tables)
    user = prompts.NL_USER.format(schema=schema, question=question)
    ai = llm.ask_json("nl2pandas", prompts.NL_SYSTEM, user, prompts.NL_SCHEMA)
    ans = Answer(question, ai)
    if not ai["answerable"]:
        return ans
    code = ai["code"]
    for attempt in range(1, max_attempts + 1):
        ans.attempts, ans.code = attempt, code
        try:
            ans.result, ans.error = run(code, tables), ""
            break
        except Exception as e:  # помилку показуємо моделі, щоб вона виправила код
            ans.error = f"{type(e).__name__}: {e}"
            if attempt == max_attempts:
                return ans
            fix = llm.ask_json("nl2pandas_fix", prompts.NL_SYSTEM,
                               user + prompts.NL_FIX.format(code=code, error=ans.error), prompts.NL_SCHEMA)
            code = fix.get("code") or code
            ai.update(explanation=fix.get("explanation", ai["explanation"]))
    if interpret:
        preview = ans.result.head(30).to_string() if isinstance(ans.result, (pd.DataFrame, pd.Series)) else str(ans.result)
        out = llm.ask_json("nl2pandas_answer", prompts.NL_ANSWER_SYSTEM,
                           prompts.NL_ANSWER_USER.format(question=question, result=preview), prompts.NL_ANSWER_SCHEMA)
        ans.answer = out["answer"]
        ans.checks = check_numbers(ans.answer, _as_facts(ans.result))
    return ans
