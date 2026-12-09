"""Тонка обгортка над Google Gemini API: один виклик = промпт + JSON-схема -> dict.

Числа в промпт потрапляють тільки з pandas. LLM лише пояснює їх, тому
відповідь завжди структурована (JSON за схемою) і потім перевіряється
модулем factcheck.
"""
from __future__ import annotations

import json
import os
import re
import time

try:  # google-genai працює через httpx2
    import httpx2 as httpx
except ImportError:
    import httpx
from dataclasses import dataclass, field
from pathlib import Path

from google import genai
from google.genai import errors, types

try:  # ключ можна покласти у файл .env поруч із README
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass

# Ланцюжок моделей: на безкоштовному тарифі кожна має свій денний ліміт (~20 запитів) і
# в години пік буває перевантажена, тому при 429/503/504 беремо наступну з ланцюжка.
MODELS = os.environ.get("ANALYST_MODELS", "gemini-3.5-flash-lite,gemma-4-31b-it,gemini-3.1-flash-lite").split(",")


class LLMError(RuntimeError):
    """Помилка, яку варто показати користувачу людською мовою."""


@dataclass
class CallLog:
    """Що відправили і що отримали: для прозорості і контролю лімітів."""
    name: str
    model: str
    input_tokens: int
    output_tokens: int
    seconds: float


@dataclass
class LLM:
    models: list[str] = field(default_factory=lambda: list(MODELS))
    log: list[CallLog] = field(default_factory=list)

    @property
    def model(self) -> str:
        return self.models[0]

    def __post_init__(self):
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise LLMError(
                "Немає ключа API. Створіть безкоштовний ключ на https://aistudio.google.com (Get API key) "
                "і запишіть його у файл .env як GEMINI_API_KEY=... (див. README)."
            )
        # 2 хвилини на відповідь: безкоштовні моделі в години пік іноді «зависають»
        self.client = genai.Client(api_key=key, http_options=types.HttpOptions(
            timeout=120_000, retry_options=types.HttpRetryOptions(attempts=1)))  # повтори робимо самі
        self.exhausted: set[str] = set()  # моделі, що вичерпали денний ліміт

    def _call(self, model: str, system: str, user: str, schema: dict):
        return self.client.models.generate_content(
            model=model,
            contents=user,
            config=types.GenerateContentConfig(
                system_instruction=system,
                response_mime_type="application/json",  # відповідь – лише JSON
                response_json_schema=schema,             # і саме за цією схемою
                temperature=0.2,                         # менше «фантазії»
            ),
        )

    def ask_json(self, name: str, system: str, user: str, schema: dict, rounds: int = 2) -> dict:
        """Один запит до моделі з гарантованим JSON на виході.

        Перебираємо моделі ланцюжка: 429 з денним лімітом -> модель більше не чіпаємо;
        429 «зачекай кілька секунд», 503/504 або тайм-аут -> пробуємо наступну, а по колу – ще раз.
        """
        t0, last = time.time(), None
        for rnd in range(rounds):
            for model in [m for m in self.models if m not in self.exhausted]:
                try:
                    resp = self._call(model, system, user, schema)
                except errors.APIError as e:
                    last = e
                    if e.code == 429:
                        m = re.search(r"retry in (?:(\d+)h)?(?:(\d+)m)?([\d.]+)s", str(e))
                        wait = (int(m[1] or 0) * 3600 + int(m[2] or 0) * 60 + float(m[3])) if m else 60
                        if "per day" in str(e) or wait > 120:
                            self.exhausted.add(model)  # денний ліміт – до завтра
                        else:
                            time.sleep(wait + 1)       # хвилинний ліміт – коротка пауза
                        continue
                    if e.code in (500, 503, 504):
                        continue
                    if e.code in (400, 403) and "API key" in str(e):
                        raise LLMError("Ключ API недійсний. Перевірте GEMINI_API_KEY у файлі .env.") from e
                    raise LLMError(f"API повернуло помилку {e.code}: {e.message}") from e
                except httpx.TimeoutException as e:
                    last = e
                    continue
                except (httpx.ConnectError, OSError) as e:
                    raise LLMError("Немає з'єднання з API. Перевірте інтернет.") from e
                return self._parse(name, model, resp, t0)
            time.sleep(10)
        if len(self.exhausted) == len(self.models):
            raise LLMError("Усі моделі ланцюжка вичерпали денний ліміт безкоштовного тарифу. Спробуйте завтра.")
        raise LLMError(f"Жодна модель не відповіла: {last}")

    def _parse(self, name: str, model: str, resp, t0: float) -> dict:
        u = resp.usage_metadata
        self.log.append(CallLog(name, model, u.prompt_token_count or 0,
                                (u.candidates_token_count or 0) + (u.thoughts_token_count or 0),
                                round(time.time() - t0, 1)))
        if not resp.text:
            reason = resp.candidates[0].finish_reason if resp.candidates else "немає відповіді"
            raise LLMError(f"Модель не повернула текст (причина: {reason}).")
        try:
            return json.loads(resp.text)
        except json.JSONDecodeError as e:
            raise LLMError("Модель повернула некоректний JSON (можливо, відповідь обрізана).") from e

    def cost_report(self) -> str:
        """Скільки токенів витратили за сесію (на безкоштовному тарифі – лише для контролю лімітів)."""
        i = sum(c.input_tokens for c in self.log)
        o = sum(c.output_tokens for c in self.log)
        return f"Викликів: {len(self.log)}, вхід: {i:,} токенів, вихід: {o:,} токенів (безкоштовний тариф Gemini)".replace(",", " ")
