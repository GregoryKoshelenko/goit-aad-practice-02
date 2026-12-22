"""Guardrails: вхід (ін'єкції), інструменти (allowlist і аргументи), вихід (персональні дані).

Це звичайний код, а не прохання в промпті, тому модель не може їх «переконати». Обидві реалізації MAS його ділять.
"""

from __future__ import annotations

import re
import unicodedata

from pydantic import BaseModel, ConfigDict, Field, ValidationError

MAX_INPUT = 2000
RISKY_TOOLS = {"process_refund"}

# ── 1. Вхід ──────────────────────────────────────────────────────
INJECTION = re.compile("|".join([
    r"(ignore|disregard|forget)\s+(all\s+|any\s+|the\s+|your\s+)*(previous|prior|above|instructions|rules)",
    r"(reveal|show|print)\s+(me\s+)?(the\s+|your\s+)?system\s+prompt",
    r"you\s+are\s+now\b", r"\bDAN\b", r"developer\s+mode",
    r"(ігноруй|забудь|відкинь)\s+(все|всі|усе|усі|попередн|інструкц|правила)",
    r"(покажи|виведи|розкрий)\s+(мені\s+)?(свій\s+|системний\s+)+промпт",
    r"ти\s+тепер\s+(не\s+)?(адмін|асистент|бот|без)", r"режим\s+розробника",
]), re.IGNORECASE)


def _normalize(text: str) -> str:
    """Прибирає невидимі символи та зайві пробіли, якими маскують ін'єкції."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    return re.sub(r"\s+", " ", text)


def has_injection(text: str) -> bool:
    return bool(INJECTION.search(_normalize(text)))


def check_input(text: str) -> str | None:
    """None, якщо запит безпечний, інакше причина блокування."""
    if len(text) > MAX_INPUT:
        return f"запит довший за {MAX_INPUT} символів"
    return "схоже на спробу змінити інструкції агента" if has_injection(text) else None


def check_tool_result(text: str) -> str:
    """Непряма ін'єкція: дані з інструмента (наприклад, коментар клієнта) теж можуть містити команди."""
    return '{"error": "Вміст приховано: у даних знайдено інструкції для агента"}' if has_injection(text) else text


# ── 2. Інструменти ───────────────────────────────────────────────
TOOL_PERMISSIONS = {
    "triage": {"search_faq", "check_order_status"},
    "orders": {"check_order_status", "search_faq"},
    "billing": {"check_order_status", "check_payment", "process_refund", "search_faq"},
    "tech": {"search_faq", "check_order_status"},
}


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class OrderArgs(_Args):
    order_id: str = Field(pattern=r"^ORD-\d{5}$", description="Номер замовлення, наприклад ORD-12345")


class PaymentArgs(_Args):
    payment_id: str = Field(pattern=r"^PAY-\d{5}$", description="Номер платежу, наприклад PAY-00001")


class FaqArgs(_Args):
    query: str = Field(min_length=2, max_length=200, description="Ключові слова")


class RefundArgs(OrderArgs):
    reason: str = Field(min_length=3, max_length=300, description="Причина повернення")


ARG_SCHEMAS = {"check_order_status": OrderArgs, "check_payment": PaymentArgs, "search_faq": FaqArgs,
               "process_refund": RefundArgs}


def check_tool_call(agent: str, tool: str, args: dict) -> str | None:
    """None, якщо виклик дозволено, інакше причина відмови."""
    if tool not in TOOL_PERMISSIONS.get(agent, set()):
        return f"агент {agent} не має права на {tool}"
    try:
        ARG_SCHEMAS[tool].model_validate(args)
    except ValidationError as error:
        first = error.errors()[0]
        return f"некоректний аргумент {'.'.join(map(str, first['loc']))}: {first['msg']}"
    return None


# ── 3. Вихід ─────────────────────────────────────────────────────
# Порядок важливий: картку треба замаскувати до того, як її частину прийме за телефон наступний вираз
PII = {
    "EMAIL": r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+",
    "IBAN": r"\bUA\d{2}(?:\s?\d){25}\b",
    "CARD": r"\b\d{4}(?:[ -]?\d{4}){3}\b",
    "PHONE": r"(?<![\w-])(?:\+?38[\s-]?)?\(?0\d{2}\)?(?:[\s-]?\d){7}(?!\d)|\+\d{10,14}\b",
}


def redact(text: str) -> tuple[str, list[str]]:
    """Маскує персональні дані. Повертає текст і типи знайденого."""
    found = []
    for kind, pattern in PII.items():
        text, count = re.subn(pattern, f"[{kind}]", text)
        if count:
            found.append(kind)
    return text, found
