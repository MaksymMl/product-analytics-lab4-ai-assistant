"""Завантаження датасету мобільного застосунку і короткий опис схеми для промптів."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATES = {"registrations": ["reg_dt"], "sessions": ["session_start_dt"], "payments": ["pay_dt"]}

# короткі пояснення колонок: LLM бачить їх у NL->pandas, щоб не вгадувати зміст
DESCRIPTIONS = {
    "registrations": {
        "user_id": "ID користувача", "reg_dt": "дата і час реєстрації", "gender": "стать (m/f)",
        "age": "вік", "app": "платформа: android, ios, mobile (мобільний веб), desktop",
        "country_code": "код країни ISO-2",
    },
    "sessions": {
        "user_id": "ID користувача", "session_start_dt": "початок сесії",
        "duration": "тривалість сесії в секундах", "session_number": "порядковий номер сесії користувача",
    },
    "payments": {
        "user_id": "ID користувача", "pay_dt": "дата і час платежу", "amount_usd": "сума платежу в доларах",
        "feature_type_id": "що купили: 1 = premium, 2 = vip",
    },
    "country_info_dict": {"country_code": "код країни ISO-2", "country_name": "назва країни англійською"},
    "feature_type_dict": {"feature_type_id": "ID типу покупки", "feature_type_name": "назва: premium або vip"},
}


def load(data_dir: Path | str = DATA_DIR) -> dict[str, pd.DataFrame]:
    """Читає всі таблиці з data/*.csv.gz (або *.csv) у словник {назва: DataFrame}."""
    data_dir = Path(data_dir)
    tables = {}
    for path in sorted(data_dir.glob("*.csv*")):
        name = path.name.split(".")[0]
        # keep_default_na=False: інакше код Намібії «NA» pandas прочитає як пропуск
        tables[name] = pd.read_csv(path, parse_dates=DATES.get(name, []), keep_default_na=False, na_values=[""])
    if not tables:
        raise FileNotFoundError(f"У {data_dir} немає CSV-файлів")
    return tables


def schema_text(tables: dict[str, pd.DataFrame], sample_rows: int = 3) -> str:
    """Схема для промпту: колонки, типи, пояснення і кілька рядків-прикладів."""
    parts = []
    for name, df in tables.items():
        desc = DESCRIPTIONS.get(name, {})
        cols = "\n".join(f"  - {c} ({df[c].dtype}): {desc.get(c, '')}".rstrip(": ") for c in df.columns)
        n = f"{len(df):,}".replace(",", " ")
        parts.append(f"Таблиця `{name}` ({n} рядків):\n{cols}\n"
                     f"  приклад:\n{df.head(sample_rows).to_string(index=False)}")
    return "\n\n".join(parts)
