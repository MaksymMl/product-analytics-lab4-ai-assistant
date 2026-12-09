"""AI-асистент продуктового аналітика: pandas рахує, Gemini пояснює, factcheck перевіряє."""
from .anomaly import contributions, explain_change
from .data import load, schema_text
from .eda import auto_eda, integrity, profile
from .factcheck import check_numbers, report
from .hypotheses import fact_pack, suggest_hypotheses
from .llm import LLM, LLMError
from .nl2pandas import ask
from .summary import executive_summary, kpi_snapshot

__all__ = ["LLM", "LLMError", "load", "schema_text", "auto_eda", "profile", "integrity", "suggest_hypotheses",
           "fact_pack", "ask", "explain_change", "contributions", "executive_summary", "kpi_snapshot",
           "check_numbers", "report"]
