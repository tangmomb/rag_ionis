from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Literal, Protocol, Sequence
from google import genai
from google.genai import types as google_types
from mistralai.client import Mistral
from openai import OpenAI

from interface.backend.telemetry import trace_operation



LLMProvider = Literal["openai", "mistral", "google"]
REQUEST_TIMEOUT_SECONDS = 300
LLM_REQUEST_TIMEOUT_ENV = "RAG_LLM_REQUEST_TIMEOUT_SECONDS"
LLM_MAX_RETRIES_ENV = "RAG_LLM_MAX_RETRIES"
OPENAI_SERVICE_TIER_ENV = "OPENAI_SERVICE_TIER"
DEFAULT_OPENAI_SERVICE_TIER = "fast"
LLM_COST_RATES_ENV = "RAG_LLM_COST_RATES_USD_PER_MILLION"
WEB_SEARCH_COST_ENV = "RAG_WEB_SEARCH_COST_USD_PER_CALL"
# Mistral web_search connector, billed per call on top of the tokens.
DEFAULT_WEB_SEARCH_COST_USD_PER_CALL = 0.03
# Prix standard USD / million de tokens. Les valeurs surchargeables par
# environnement évitent de figer les tarifs quand un fournisseur les modifie.
DEFAULT_LLM_COST_RATES_USD_PER_MILLION: dict[str, tuple[float, float]] = {
    "mistral-small-latest": (0.15, 0.6),
    "mistral-medium-latest": (1.5, 7.5),
    # Alias of mistral-large-4 since November 2026.
    "mistral-large-latest": (0.70, 2.10),
    # Price on docs.mistral.ai/models/mistral-large-4-0 (Nov. 2026).
    "mistral-large-4": (0.70, 2.10),
    # Hosted by Mistral (docs.mistral.ai/models/deepseek-v4-flash-1017, public preview).
    "deepseek-v4-1-flash-1017": (0.30, 1.20),
}
# Cached input tokens, USD / million, where the provider lists a price. A model absent
# here prices its cached tokens as ordinary input (DeepSeek V4.1 Flash: no cached price
# on docs.mistral.ai, Nov. 2026). Overridable with a "cached" key in LLM_COST_RATES_ENV.
DEFAULT_CACHED_INPUT_COST_RATES_USD_PER_MILLION: dict[str, float] = {
    "mistral-large-latest": 0.07,
    "mistral-large-4": 0.07,
}
EMBEDDING_COST_ENV = "RAG_EMBEDDING_COST_USD_PER_MILLION"
RERANK_COST_ENV = "RAG_RERANK_COST_USD_PER_SEARCH"
# OpenAI list price, input tokens only.
DEFAULT_EMBEDDING_COST_RATES_USD_PER_MILLION: dict[str, float] = {
    "text-embedding-3-large": 0.13,
}
# Cohere bills rerank per search unit: one query with up to 100 documents
# (longer documents are split and count as several). About $2 per 1,000.
DEFAULT_RERANK_COST_USD_PER_SEARCH = 0.002
GEMINI_THINKING_LEVELS = {
    "gemini-3.5-flash-lite": "low",
    "gemini-3.8-flash": "low",
}
GEMINI_38_FLASH_SERVICE_TIER = "priority"
GEMINI_PRIORITY_MODELS = frozenset(
    {"gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.8-flash"}
)
OPENAI_SERVICE_TIERS = frozenset(
    {"auto", "default", "flex", "scale", "priority", "fast"}
)

LLM_MODEL_CATALOG: dict[LLMProvider, dict[str, Any]] = {
    "openai": {
        "label": "OpenAI",
        "key_names": ("OPENAI_API_KEY",),
        "default_model_env": "OPENAI_LLM_TEST_MODEL",
        "default_model": "gpt-5.6-sol",
        "models": (
            ("Sol", "gpt-5.6-sol"),
            ("Terra", "gpt-5.6-terra"),
            ("Luna", "gpt-5.6-luna"),
        ),
    },
    "mistral": {
        "label": "Mistral",
        "key_names": ("MISTRAL_API_KEY",),
        "default_model_env": "MISTRAL_LLM_TEST_MODEL",
        "default_model": "mistral-large-latest",
        "models": (
            ("Medium", "mistral-medium-latest"),
            ("Small", "mistral-small-latest"),
            ("Large", "mistral-large-latest"),
            ("Large 4", "mistral-large-4"),
            ("DeepSeek V4.1 Flash", "deepseek-v4-1-flash-1017"),
        ),
    },
    "google": {
        "label": "Google",
        "key_names": ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
        "default_model_env": "GOOGLE_LLM_TEST_MODEL",
        "default_model": "gemini-3.5-flash-lite",
        "models": (
            ("Gemini 3.8 Flash", "gemini-3.8-flash"),
            ("Gemini 3.1 Flash-Lite", "gemini-3.1-flash-lite"),
            ("Gemini 3.6 Flash", "gemini-3.6-flash"),
            ("Gemini 3.5 Flash-Lite", "gemini-3.5-flash-lite"),
        ),
    },
}


class LLMProviderError(RuntimeError):
    def __init__(
        self,
        provider: str,
        message: str,
        *,
        status_code: int | None = None,
        payload: Any = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.payload = payload


@dataclass
class LLMCostTotals:
    prompt_usd: float = 0.0
    completion_usd: float = 0.0
    # Connector tokens and per-call tool fees (Mistral web search).
    tools_usd: float = 0.0
    # Question embedding and rerank, billed outside the LLM calls.
    retrieval_usd: float = 0.0
    priced_calls: int = 0
    # LLM calls whose model has no tariff: their cost is missing from the totals.
    unpriced_calls: int = 0

    @property
    def total_usd(self) -> float:
        return self.prompt_usd + self.completion_usd + self.tools_usd + self.retrieval_usd


_ACTIVE_LLM_COST_TOTALS: ContextVar[LLMCostTotals | None] = ContextVar(
    "active_llm_cost_totals", default=None
)


@contextmanager
def track_llm_costs() -> Iterator[LLMCostTotals]:
    """Collect the priced LLM calls issued within one request or experiment run.

    Nestable: an inner block (one question) also adds its costs to the outer one
    (the canary run that asked it) when it ends."""
    parent = _ACTIVE_LLM_COST_TOTALS.get()
    totals = LLMCostTotals()
    token = _ACTIVE_LLM_COST_TOTALS.set(totals)
    try:
        yield totals
    finally:
        _ACTIVE_LLM_COST_TOTALS.reset(token)
        if parent is not None:
            parent.prompt_usd += totals.prompt_usd
            parent.completion_usd += totals.completion_usd
            parent.tools_usd += totals.tools_usd
            parent.retrieval_usd += totals.retrieval_usd
            parent.priced_calls += totals.priced_calls
            parent.unpriced_calls += totals.unpriced_calls


def configured_request_timeout_seconds() -> float:
    raw_value = os.getenv(LLM_REQUEST_TIMEOUT_ENV, "").strip()
    if not raw_value:
        return float(REQUEST_TIMEOUT_SECONDS)
    try:
        value = float(raw_value)
    except ValueError:
        return float(REQUEST_TIMEOUT_SECONDS)
    return value if value > 0 else float(REQUEST_TIMEOUT_SECONDS)


def configured_max_retries() -> int | None:
    raw_value = os.getenv(LLM_MAX_RETRIES_ENV, "").strip()
    if not raw_value:
        return None
    try:
        value = int(raw_value)
    except ValueError:
        return None
    return value if value >= 0 else None


def add_runtime_limits(options: dict[str, Any]) -> dict[str, Any]:
    retries = configured_max_retries()
    if retries is not None:
        options["max_retries"] = retries
    return options


@dataclass(frozen=True)
class LLMResponse:
    provider: LLMProvider
    model: str
    output_text: str
    raw_payload: dict[str, Any]

    def to_json(self) -> str:
        return json.dumps(self.raw_payload, ensure_ascii=False)

    def model_dump(self, mode: str = "python") -> dict[str, Any]:
        del mode
        return self.raw_payload

    def model_dump_json(self) -> str:
        return self.to_json()


class ResponsesClientProtocol(Protocol):
    def create(self, **kwargs: Any) -> Any: ...


class LLMClientProtocol(Protocol):
    responses: ResponsesClientProtocol


def provider_api_key(provider: LLMProvider) -> str | None:
    for name in LLM_MODEL_CATALOG[provider]["key_names"]:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return None


def configured_openai_service_tier() -> str:
    service_tier = os.getenv(OPENAI_SERVICE_TIER_ENV, "").strip().lower()
    if not service_tier:
        return DEFAULT_OPENAI_SERVICE_TIER
    if service_tier not in OPENAI_SERVICE_TIERS:
        choices = ", ".join(sorted(OPENAI_SERVICE_TIERS))
        raise LLMProviderError(
            "openai",
            (
                f"{OPENAI_SERVICE_TIER_ENV} invalide : {service_tier!r}. "
                f"Valeurs acceptees : {choices}."
            ),
        )
    return service_tier


def configured_llm_provider_exists() -> bool:
    return any(provider_api_key(provider) for provider in LLM_MODEL_CATALOG)


def provider_for_model(model: str) -> LLMProvider:
    normalized = str(model or "").strip().casefold()
    if normalized.startswith(("gpt-", "o1", "o3", "o4", "chatgpt-")):
        return "openai"
    # DeepSeek models used here are hosted and billed by Mistral.
    if normalized.startswith(("mistral-", "ministral-", "codestral-", "pixtral-", "deepseek-")):
        return "mistral"
    if normalized.startswith("gemini-"):
        return "google"
    raise LLMProviderError(
        "unknown",
        (
            f"Fournisseur impossible à déduire du modèle {model!r}. "
            "Utilise un identifiant gpt-*, mistral-* ou gemini-*."
        ),
    )


def content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, Sequence) or isinstance(
        content,
        (str, bytes, bytearray),
    ):
        return str(content or "")

    pieces = []
    for part in content:
        if isinstance(part, str):
            pieces.append(part)
            continue
        if not isinstance(part, dict):
            continue
        text = part.get("text", part.get("content"))
        if isinstance(text, str):
            pieces.append(text)
    return "\n".join(pieces)


def normalize_messages(input_value: Any) -> list[dict[str, str]]:
    if isinstance(input_value, str):
        return [{"role": "user", "content": input_value}]
    if not isinstance(input_value, Sequence):
        return [{"role": "user", "content": str(input_value)}]

    messages = []
    for item in input_value:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "user").strip().lower()
        if role == "developer":
            role = "system"
        if role not in {"system", "user", "assistant"}:
            role = "user"
        messages.append(
            {
                "role": role,
                "content": content_text(item.get("content")),
            }
        )
    return messages or [{"role": "user", "content": ""}]


def validate_structured_response(
    value: Any,
    schema: dict[str, Any],
    provider_label: str,
    *,
    failure_reason: str | None = None,
) -> dict[str, Any]:
    """Apply the schema's object and required-key contract after generation.

    Providers can occasionally return valid JSON that omits required fields,
    even when JSON Schema mode was requested.  Reject it before it reaches the
    calling workflow rather than silently applying defaults.
    """
    required_keys = [str(key) for key in schema.get("required", [])]
    returned_keys = sorted(str(key) for key in value) if isinstance(value, dict) else []
    with trace_operation(
        "structured_output_validation",
        kind="CHAIN",
        input_value={
            "provider": provider_label.lower(),
            "required_keys": required_keys,
            "returned_keys": returned_keys,
        },
    ) as validation_span:
        if not isinstance(value, dict):
            validation_span.set_output(
                {"valid": False, "reason": failure_reason or "response_is_not_an_object"}
            )
            raise ValueError(
                f"{provider_label} n'a pas renvoyé l'objet JSON structuré attendu."
            )
        missing = [key for key in required_keys if key not in value]
        if missing:
            validation_span.set_output(
                {"valid": False, "reason": "missing_required_keys", "missing_keys": missing}
            )
            raise ValueError(
                f"{provider_label} a omis les champs JSON requis : {', '.join(missing)}."
            )
        validation_span.set_output({"valid": True})
    return value


def invoke_traced_model(
    provider: LLMProvider,
    model: str,
    messages: list[dict[str, str]],
    invoke: Callable[[], Any],
    *,
    invocation_parameters: dict[str, Any] | None = None,
) -> Any:
    """Create one provider-level Phoenix LLM span around a provider SDK call."""
    with trace_operation(
        model,
        kind="LLM",
        input_value=messages,
        attributes={
            "llm.provider": provider,
            "llm.system": provider,
            "llm.model_name": model,
            "llm.invocation_parameters": invocation_parameters or {"model": model},
        },
    ) as operation:
        add_llm_message_attributes(operation, "llm.input_messages", messages)
        response = invoke()
        operation.set_output(response)
        add_llm_message_attributes(
            operation,
            "llm.output_messages",
            [{"role": "assistant", "content": response_output_text(provider, response)}],
        )
        add_llm_usage_attributes(operation, response, model=model)
        return response


def add_llm_message_attributes(
    operation: Any,
    attribute_name: str,
    messages: list[dict[str, str]],
) -> None:
    """Write the flattened OpenInference attributes Phoenix renders as message cards."""
    for index, message in enumerate(messages):
        prefix = f"{attribute_name}.{index}.message"
        operation.set_attribute(f"{prefix}.role", message["role"])
        operation.set_attribute(f"{prefix}.content", message["content"])


def response_payload(response: Any) -> dict[str, Any]:
    if hasattr(response, "model_dump"):
        payload = response.model_dump(mode="json")
        if isinstance(payload, dict):
            return payload
    return response if isinstance(response, dict) else {}


def response_output_text(provider: LLMProvider, response: Any) -> str:
    if provider == "mistral":
        return extract_mistral_text(response_payload(response))
    # The OpenAI SDK exposes output_text as a property, absent from model_dump.
    output_text = getattr(response, "output_text", None)
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()
    return extract_openai_text(response_payload(response))


def add_llm_usage_attributes(
    operation: Any,
    response: Any,
    *,
    model: str | None = None,
) -> None:
    """Record usage from the provider SDK response shapes."""
    usage = usage_from_response(response)
    prompt_tokens = usage_value(usage, "input_tokens", "prompt_tokens")
    completion_tokens = usage_value(usage, "output_tokens", "completion_tokens")
    operation.set_attribute(
        "llm.token_count.prompt",
        prompt_tokens,
    )
    operation.set_attribute(
        "llm.token_count.completion",
        completion_tokens,
    )
    operation.set_attribute("llm.token_count.total", usage_value(usage, "total_tokens"))
    cached_tokens = usage_detail(usage, ("prompt_tokens_details", "input_tokens_details"), "cached_tokens")
    if cached_tokens:
        operation.set_attribute("llm.token_count.prompt_details.cache_read", cached_tokens)
    # Reasoning is part of completion_tokens (Mistral, OpenAI): recorded, not priced twice.
    reasoning_tokens = usage_detail(
        usage, ("completion_tokens_details", "output_tokens_details"), "reasoning_tokens"
    )
    if reasoning_tokens:
        operation.set_attribute("llm.token_count.completion_details.reasoning", reasoning_tokens)
    # Mistral connectors (web search): the fetched pages are reported as
    # connector_tokens, outside prompt_tokens, and each search is billed per call.
    connector_tokens = usage_value(usage, "connector_tokens") or 0
    web_search_calls = connector_call_count(usage, "web_search")
    if connector_tokens:
        operation.set_attribute("llm.token_count.connector", connector_tokens)
    if web_search_calls:
        operation.set_attribute("llm.web_search.calls", web_search_calls)
    costs = estimated_llm_cost_usd(model, prompt_tokens, completion_tokens, cached_tokens=cached_tokens)
    if costs is None:
        operation.set_attribute("llm.cost.unpriced", True)
        totals = _ACTIVE_LLM_COST_TOTALS.get()
        if totals is not None:
            totals.unpriced_calls += 1
    else:
        prompt_cost, completion_cost = costs
        connector_cost = (estimated_llm_cost_usd(model, connector_tokens, 0) or (0.0, 0.0))[0]
        web_search_cost = web_search_calls * configured_web_search_cost_usd()
        operation.set_attribute("llm.cost.prompt", prompt_cost)
        operation.set_attribute("llm.cost.completion", completion_cost)
        if connector_tokens:
            operation.set_attribute("llm.cost.connector", connector_cost)
        if web_search_calls:
            operation.set_attribute("llm.cost.web_search", web_search_cost)
        operation.set_attribute(
            "llm.cost.total",
            prompt_cost + completion_cost + connector_cost + web_search_cost,
        )
        totals = _ACTIVE_LLM_COST_TOTALS.get()
        if totals is not None:
            totals.prompt_usd += prompt_cost
            totals.completion_usd += completion_cost
            totals.tools_usd += connector_cost + web_search_cost
            totals.priced_calls += 1


def connector_call_count(usage: Any, connector: str) -> int:
    connectors = usage.get("connectors") if isinstance(usage, dict) else getattr(usage, "connectors", None)
    count = connectors.get(connector) if isinstance(connectors, dict) else None
    return count if isinstance(count, int) else 0


def _env_non_negative_float(name: str, default: float) -> float:
    raw_value = os.getenv(name, "").strip()
    try:
        value = float(raw_value) if raw_value else default
    except ValueError:
        return default
    return value if value >= 0 else default


def configured_web_search_cost_usd() -> float:
    return _env_non_negative_float(WEB_SEARCH_COST_ENV, DEFAULT_WEB_SEARCH_COST_USD_PER_CALL)


def _record_retrieval_cost(operation: Any, cost: float) -> None:
    operation.set_attribute("llm.cost.total", cost)
    totals = _ACTIVE_LLM_COST_TOTALS.get()
    if totals is not None:
        totals.retrieval_usd += cost
        totals.priced_calls += 1


def add_embedding_cost_attributes(operation: Any, response: Any, *, model: str) -> None:
    """Price a question embedding from the tokens the provider reports."""
    tokens = usage_value(usage_from_response(response), "prompt_tokens", "total_tokens")
    if tokens is None:
        return
    operation.set_attribute("embedding.token_count", tokens)
    default_rate = DEFAULT_EMBEDDING_COST_RATES_USD_PER_MILLION.get(model)
    rate = _env_non_negative_float(EMBEDDING_COST_ENV, default_rate if default_rate is not None else -1.0)
    if rate < 0:
        return
    _record_retrieval_cost(operation, tokens * rate / 1_000_000)


def rerank_search_units(response: Any) -> float:
    """Billed Cohere search units of a rerank response, one if unreported."""
    billed_units = getattr(getattr(response, "meta", None), "billed_units", None)
    search_units = getattr(billed_units, "search_units", None)
    if isinstance(search_units, bool) or not isinstance(search_units, (int, float)) or search_units <= 0:
        return 1
    return search_units


def add_rerank_cost_attributes(operation: Any, search_units: float) -> None:
    """Price a Cohere rerank from its billed search units."""
    operation.set_attribute("reranker.search_units", search_units)
    rate = _env_non_negative_float(RERANK_COST_ENV, DEFAULT_RERANK_COST_USD_PER_SEARCH)
    _record_retrieval_cost(operation, search_units * rate)


def configured_llm_cost_rates() -> dict[str, tuple[float, float]]:
    """Return per-model input/output USD rates, per one million tokens."""
    rates = dict(DEFAULT_LLM_COST_RATES_USD_PER_MILLION)
    raw_value = os.getenv(LLM_COST_RATES_ENV, "").strip()
    if not raw_value:
        return rates
    try:
        overrides = json.loads(raw_value)
    except json.JSONDecodeError:
        return rates
    if not isinstance(overrides, dict):
        return rates
    for model, value in overrides.items():
        if not isinstance(value, dict):
            continue
        try:
            prompt_rate = float(value["prompt"])
            completion_rate = float(value["completion"])
        except (KeyError, TypeError, ValueError):
            continue
        if prompt_rate >= 0 and completion_rate >= 0:
            rates[str(model).strip()] = (prompt_rate, completion_rate)
    return rates


def estimated_llm_cost_usd(
    model: str | None,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    *,
    cached_tokens: int | None = None,
) -> tuple[float, float] | None:
    """Estimate input/output cost from provider usage and configured tariffs.

    `cached_tokens` (part of prompt_tokens) are priced at the model's cached-input rate
    when it has one, as ordinary input otherwise."""
    if not model or prompt_tokens is None or completion_tokens is None:
        return None
    rates = configured_llm_cost_rates().get(model)
    if rates is None:
        return None
    prompt_rate, completion_rate = rates
    cached = min(max(cached_tokens or 0, 0), prompt_tokens)
    cached_rate = configured_cached_input_cost_rates().get(model, prompt_rate)
    prompt_cost = ((prompt_tokens - cached) * prompt_rate + cached * cached_rate) / 1_000_000
    return (prompt_cost, completion_tokens * completion_rate / 1_000_000)


def configured_cached_input_cost_rates() -> dict[str, float]:
    """Per-model cached-input USD rates per million tokens, with LLM_COST_RATES_ENV's "cached" keys."""
    rates = dict(DEFAULT_CACHED_INPUT_COST_RATES_USD_PER_MILLION)
    try:
        overrides = json.loads(os.getenv(LLM_COST_RATES_ENV, "").strip() or "{}")
    except json.JSONDecodeError:
        return rates
    if not isinstance(overrides, dict):
        return rates
    for model, value in overrides.items():
        if not isinstance(value, dict) or "cached" not in value:
            continue
        try:
            cached_rate = float(value["cached"])
        except (TypeError, ValueError):
            continue
        if cached_rate >= 0:
            rates[str(model).strip()] = cached_rate
    return rates


def usage_from_response(response: Any) -> Any:
    """Find a usage object without depending on a single provider SDK."""
    if response is None:
        return {}
    for attribute_name in ("usage_metadata", "usage"):
        usage = getattr(response, attribute_name, None)
        if usage is not None:
            return usage
    data = getattr(response, "data", None)
    if data is not None:
        usage = usage_from_response(data)
        if usage:
            return usage
    if hasattr(response, "model_dump"):
        try:
            payload = response.model_dump(mode="json")
        except (TypeError, ValueError):
            payload = None
        if isinstance(payload, dict):
            return payload.get("usage") or payload.get("usage_metadata") or {}
    if isinstance(response, dict):
        return response.get("usage") or response.get("usage_metadata") or {}
    return {}


def usage_detail(usage: Any, containers: tuple[str, ...], name: str) -> int | None:
    """A token count nested in a usage detail object (e.g. prompt_tokens_details.cached_tokens)."""
    for container in containers:
        details = usage.get(container) if isinstance(usage, dict) else getattr(usage, container, None)
        if details is not None:
            value = usage_value(details, name)
            if value is not None:
                return value
    return None


def usage_value(usage: Any, *names: str) -> int | None:
    for name in names:
        value = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
        if isinstance(value, int):
            return value
    return None


def extract_openai_text(payload: dict[str, Any]) -> str:
    top_level = payload.get("output_text")
    if isinstance(top_level, str) and top_level.strip():
        return top_level.strip()

    pieces = []
    for output in payload.get("output", []) or []:
        if not isinstance(output, dict) or output.get("type") != "message":
            continue
        for content in output.get("content", []) or []:
            if not isinstance(content, dict):
                continue
            if content.get("type") in {"output_text", "text"}:
                text = content.get("text")
                if isinstance(text, str) and text:
                    pieces.append(text)
    return "\n".join(pieces).strip()


def extract_mistral_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices", []) or []
    if not choices or not isinstance(choices[0], dict):
        return ""
    message = choices[0].get("message", {})
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return ""

    pieces = []
    for part in content:
        if not isinstance(part, dict):
            continue
        text = part.get("text", part.get("content"))
        if isinstance(text, str) and text:
            pieces.append(text)
    return "\n".join(pieces).strip()


def traced_openai_parameters(options: dict[str, Any], base_url: str | None) -> dict[str, Any]:
    """Request options for Phoenix, without the messages (already traced) or the schema body."""
    traced = {key: value for key, value in options.items() if key != "input"}
    if base_url is not None:
        traced["base_url"] = base_url
    text_options = traced.get("text")
    if isinstance(text_options, dict) and "format" in text_options:
        traced["text"] = {**text_options, "format": "json_schema"}
    return traced


def call_openai(
    model: str,
    messages: list[dict[str, str]],
    api_key: str,
    max_output_tokens: int | None,
    store: bool | None,
    response_schema: dict[str, Any] | None,
    reasoning_effort: str | None,
    verbosity: str | None,
    base_url: str | None,
    service_tier_override: str | None,
) -> LLMResponse:
    client_options: dict[str, Any] = add_runtime_limits(
        {"api_key": api_key, "timeout": configured_request_timeout_seconds()}
    )
    if base_url is not None:
        client_options["base_url"] = base_url
    # Responses API: system messages stay in `input`, structured output and
    # verbosity go under `text`, the reasoning effort under `reasoning`.
    options: dict[str, Any] = {"model": model, "input": messages}
    service_tier = service_tier_override or configured_openai_service_tier()
    if service_tier is not None:
        options["service_tier"] = service_tier
    if max_output_tokens is not None:
        options["max_output_tokens"] = max_output_tokens
    if store is not None:
        options["store"] = store
    if reasoning_effort is not None:
        options["reasoning"] = {"effort": reasoning_effort}
    text_options: dict[str, Any] = {}
    if verbosity is not None:
        text_options["verbosity"] = verbosity
    if response_schema is not None:
        text_options["format"] = {
            "type": "json_schema",
            "name": "rag_response",
            "schema": response_schema,
            "strict": True,
        }
    if text_options:
        options["text"] = text_options
    try:
        client = OpenAI(**client_options)
        response = invoke_traced_model(
            "openai",
            model,
            messages,
            lambda: client.responses.create(**options),
            invocation_parameters=traced_openai_parameters(options, base_url),
        )
        output_text = response_output_text("openai", response)
        if response_schema is not None:
            try:
                parsed = json.loads(output_text)
            except json.JSONDecodeError:
                validate_structured_response(
                    None, response_schema, "OpenAI", failure_reason="invalid_json"
                )
            validate_structured_response(parsed, response_schema, "OpenAI")
            output_text = json.dumps(parsed, ensure_ascii=False)
    except Exception as exc:
        raise LLMProviderError("openai", str(exc)) from exc
    return LLMResponse(
        provider="openai",
        model=model,
        output_text=output_text,
        raw_payload=response_payload(response),
    )


def call_mistral(
    model: str,
    messages: list[dict[str, str]],
    api_key: str,
    max_output_tokens: int | None,
    response_schema: dict[str, Any] | None,
    stream_callback: Callable[[str], None] | None = None,
) -> LLMResponse:
    request_messages = list(messages)
    options: dict[str, Any] = {"model": model, "messages": request_messages}
    if max_output_tokens is not None:
        options["max_tokens"] = max_output_tokens
    if response_schema is not None:
        options["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "rag_response",
                "schema": response_schema,
                "strict": True,
            },
        }
    try:
        client = Mistral(
            api_key=api_key,
            timeout_ms=int(configured_request_timeout_seconds() * 1000),
        )
        if stream_callback is not None:
            stream_options = dict(options)
            fragments: list[str] = []
            configured_retries = configured_max_retries()
            max_attempts = 1 + (configured_retries if configured_retries is not None else 2)
            transient_statuses = {408, 429, 500, 502, 503, 504}
            stream_started_at = time.perf_counter()
            ttft_recorded = False
            fallback_response: Any | None = None
            last_stream_event: Any | None = None
            # A stream has no single response, so instrument the whole iterator here.
            # Otherwise Phoenix sees only the parent "generation" operation.
            with trace_operation(
                model,
                kind="LLM",
                input_value=messages,
                attributes={
                    "llm.provider": "mistral",
                    "llm.system": "mistral",
                    "llm.model_name": model,
                    "llm.invocation_parameters": {
                        **options,
                        "response_format": "json_schema" if response_schema is not None else None,
                        "stream": True,
                    },
                },
            ) as operation:
                add_llm_message_attributes(operation, "llm.input_messages", messages)
                for attempt in range(max(1, min(max_attempts, 4))):
                    try:
                        for event in client.chat.stream(**stream_options):
                            # Usage, when provided, is carried by the final event,
                            # which typically has no text delta.
                            last_stream_event = event
                            event_payload = event.model_dump(mode="json") if hasattr(event, "model_dump") else event
                            if isinstance(event_payload, dict) and isinstance(event_payload.get("data"), dict):
                                event_payload = event_payload["data"]
                            if isinstance(event_payload, dict):
                                choices = event_payload.get("choices", [])
                                if not choices or not isinstance(choices[0], dict):
                                    continue
                                delta = choices[0].get("delta", {})
                                content = delta.get("content") if isinstance(delta, dict) else None
                            else:
                                data = getattr(event, "data", None)
                                choices = getattr(data, "choices", []) or []
                                if not choices:
                                    continue
                                content = getattr(getattr(choices[0], "delta", None), "content", None)
                            if isinstance(content, list):
                                content = "".join(
                                    str(part.get("text", "")) if isinstance(part, dict) else str(getattr(part, "text", ""))
                                    for part in content
                                    if isinstance(part, dict) or getattr(part, "text", None)
                                )
                            if isinstance(content, str) and content:
                                if not ttft_recorded:
                                    operation.set_attribute(
                                        "llm.ttft_ms",
                                        round((time.perf_counter() - stream_started_at) * 1_000),
                                    )
                                    ttft_recorded = True
                                fragments.append(content)
                                stream_callback(content)
                        break
                    except Exception as exc:
                        raw_response = getattr(exc, "raw_response", None)
                        status_code = getattr(raw_response, "status_code", None) or getattr(exc, "status_code", None)
                        is_last_attempt = attempt >= max(1, min(max_attempts, 4)) - 1
                        if fragments or status_code not in transient_statuses or is_last_attempt:
                            raise
                        time.sleep(2**attempt)
                output_text = "".join(fragments)
                if not output_text.strip():
                    # Some Mistral models can close a JSON-schema stream without text
                    # deltas. Preserve the contract with a regular completion fallback.
                    fallback_response = client.chat.complete(**options)
                    fallback_payload = (
                        fallback_response.model_dump(mode="json")
                        if hasattr(fallback_response, "model_dump")
                        else {}
                    )
                    output_text = extract_mistral_text(fallback_payload)
                    if not output_text.strip():
                        raise ValueError("Mistral n'a renvoyé aucun contenu exploitable.")
                    operation.set_attribute("llm.streaming.fallback", "non_streaming")
                    stream_callback(output_text)
                if response_schema is not None:
                    try:
                        parsed = json.loads(output_text)
                    except json.JSONDecodeError:
                        validate_structured_response(
                            None, response_schema, "Mistral", failure_reason="invalid_json"
                        )
                    validate_structured_response(parsed, response_schema, "Mistral")
                    output_text = json.dumps(parsed, ensure_ascii=False)
                raw_payload = (
                    fallback_response.model_dump(mode="json")
                    if fallback_response is not None and hasattr(fallback_response, "model_dump")
                    else {"model": model, "streamed": True, "content": output_text}
                )
                operation.set_output(raw_payload)
                add_llm_message_attributes(
                    operation,
                    "llm.output_messages",
                    [{"role": "assistant", "content": output_text}],
                )
                add_llm_usage_attributes(
                    operation,
                    fallback_response or last_stream_event,
                    model=model,
                )
                return LLMResponse(
                    provider="mistral",
                    model=model,
                    output_text=output_text,
                    raw_payload=raw_payload,
                )
        response = invoke_traced_model(
            "mistral",
            model,
            messages,
            lambda: client.chat.complete(**options),
            invocation_parameters={
                **options,
                "response_format": "json_schema" if response_schema is not None else None,
            },
        )
        raw_payload = response.model_dump(mode="json") if hasattr(response, "model_dump") else {}
        output_text = extract_mistral_text(raw_payload)
        if response_schema is not None:
            try:
                parsed = json.loads(output_text)
            except json.JSONDecodeError:
                validate_structured_response(
                    None, response_schema, "Mistral", failure_reason="invalid_json"
                )
            validate_structured_response(parsed, response_schema, "Mistral")
            output_text = json.dumps(parsed, ensure_ascii=False)
    except Exception as exc:
        raw_response = getattr(exc, "raw_response", None)
        status_code = getattr(raw_response, "status_code", None) or getattr(exc, "status_code", None)
        payload = getattr(exc, "body", None)
        raise LLMProviderError(
            "mistral",
            str(exc),
            status_code=status_code,
            payload=payload,
        ) from exc

    payload = response.model_dump(mode="json") if hasattr(response, "model_dump") else {"content": output_text}
    return LLMResponse(
        provider="mistral",
        model=model,
        output_text=output_text,
        raw_payload=payload,
    )


def call_google(
    model: str,
    messages: list[dict[str, str]],
    api_key: str,
    max_output_tokens: int | None,
    response_schema: dict[str, Any] | None,
    thinking_budget: int | None,
) -> LLMResponse:
    normalized_model = model.removeprefix("models/")
    system_instruction = "\n\n".join(
        message["content"] for message in messages if message["role"] == "system"
    )
    contents = [
        google_types.Content(
            role="model" if message["role"] == "assistant" else "user",
            parts=[google_types.Part.from_text(text=message["content"])],
        )
        for message in messages
        if message["role"] != "system"
    ] or [google_types.Content(role="user", parts=[google_types.Part.from_text(text="")])]
    config_options: dict[str, Any] = {}
    if system_instruction:
        config_options["system_instruction"] = system_instruction
    if max_output_tokens is not None:
        config_options["max_output_tokens"] = max_output_tokens
    if thinking_budget is not None:
        config_options["thinking_config"] = google_types.ThinkingConfig(
            thinking_budget=thinking_budget
        )
    if normalized_model in GEMINI_THINKING_LEVELS:
        config_options["thinking_config"] = google_types.ThinkingConfig(
            thinking_level=GEMINI_THINKING_LEVELS[normalized_model]
        )
    if normalized_model in GEMINI_PRIORITY_MODELS:
        config_options["service_tier"] = GEMINI_38_FLASH_SERVICE_TIER
    if response_schema is not None:
        config_options["response_mime_type"] = "application/json"
        config_options["response_json_schema"] = response_schema
    thinking_config = config_options.get("thinking_config")
    requested_thinking_level = getattr(thinking_config, "thinking_level", None)
    if requested_thinking_level is not None:
        requested_thinking_level = str(
            getattr(requested_thinking_level, "value", requested_thinking_level)
        ).lower()
    else:
        requested_thinking_level = "none"
    request_options = {
        "model": normalized_model,
        "contents": contents,
        "config": google_types.GenerateContentConfig(**config_options),
    }
    configured_retries = configured_max_retries()
    retry_attempts = (
        configured_retries + 1 if configured_retries is not None else 5
    )
    try:
        client = genai.Client(
            api_key=api_key,
            http_options=google_types.HttpOptions(
                timeout=round(configured_request_timeout_seconds() * 1_000),
                retry_options=google_types.HttpRetryOptions(
                    attempts=retry_attempts,
                    initial_delay=1,
                    max_delay=10,
                    http_status_codes=[408, 429, 500, 502, 503, 504],
                ),
            ),
        )
        with trace_operation(
            model,
            kind="LLM",
            input_value=messages,
            attributes={
                "llm.provider": "google",
                "llm.system": "google",
                "llm.model_name": model,
                "llm.invocation_parameters": {
                    "model": normalized_model,
                    "thinking_level": requested_thinking_level,
                    "service_tier": config_options.get("service_tier"),
                    "response_format": "json_schema" if response_schema is not None else None,
                },
            },
        ) as operation:
            add_llm_message_attributes(operation, "llm.input_messages", messages)
            response = client.models.generate_content(**request_options)
            response_headers = getattr(
                getattr(response, "sdk_http_response", None), "headers", {}
            ) or {}
            effective_service_tier = response_headers.get(
                "x-gemini-service-tier"
            )
            operation.set_attribute(
                "google.service_tier.requested",
                config_options.get("service_tier", "standard"),
            )
            operation.set_attribute(
                "google.thinking_level.requested",
                requested_thinking_level,
            )
            if effective_service_tier:
                operation.set_attribute(
                    "google.service_tier.effective",
                    effective_service_tier,
                )
            output_text = str(response.text or "").strip()
            if response_schema is not None:
                try:
                    parsed = json.loads(output_text)
                except json.JSONDecodeError:
                    validate_structured_response(
                        None, response_schema, "Gemini", failure_reason="invalid_json"
                    )
                validate_structured_response(parsed, response_schema, "Gemini")
                output_text = json.dumps(parsed, ensure_ascii=False)
            operation.set_output(response)
            add_llm_message_attributes(
                operation,
                "llm.output_messages",
                [{"role": "assistant", "content": output_text}],
            )
            usage = getattr(response, "usage_metadata", None)
            operation.set_attribute(
                "llm.token_count.prompt",
                getattr(usage, "prompt_token_count", None),
            )
            operation.set_attribute(
                "llm.token_count.completion",
                getattr(usage, "candidates_token_count", None),
            )
            operation.set_attribute(
                "llm.token_count.total",
                getattr(usage, "total_token_count", None),
            )
            thoughts = getattr(usage, "thoughts_token_count", None)
            if isinstance(thoughts, int) and thoughts:
                # Billed as output by Google, outside candidates_token_count.
                operation.set_attribute("llm.token_count.completion_details.reasoning", thoughts)
            # No Gemini tariff (nor its priority tier) in the table: counted, not priced at $0.
            operation.set_attribute("llm.cost.unpriced", True)
            totals = _ACTIVE_LLM_COST_TOTALS.get()
            if totals is not None:
                totals.unpriced_calls += 1
    except Exception as exc:
        raise LLMProviderError("google", str(exc)) from exc
    payload = response.model_dump(mode="json") if hasattr(response, "model_dump") else {"content": output_text}
    return LLMResponse(
        provider="google",
        model=model,
        output_text=output_text,
        raw_payload=payload,
    )


def create_llm_response(
    *,
    model: str,
    input: Any,
    provider: LLMProvider | None = None,
    max_output_tokens: int | None = None,
    store: bool | None = None,
    response_schema: dict[str, Any] | None = None,
    reasoning_effort: str | None = None,
    verbosity: str | None = None,
    thinking_budget: int | None = None,
    openai_base_url: str | None = None,
    openai_service_tier: str | None = None,
    stream_callback: Callable[[str], None] | None = None,
) -> LLMResponse:
    selected_provider = provider or provider_for_model(model)
    api_key = provider_api_key(selected_provider)
    if api_key is None:
        key_names = " ou ".join(
            LLM_MODEL_CATALOG[selected_provider]["key_names"]
        )
        raise LLMProviderError(
            selected_provider,
            f"Clé absente : renseigne {key_names} dans .env.",
        )
    messages = normalize_messages(input)
    if selected_provider == "openai":
        return call_openai(
            model,
            messages,
            api_key,
            max_output_tokens,
            store,
            response_schema,
            reasoning_effort,
            verbosity,
            openai_base_url,
            openai_service_tier,
        )
    if selected_provider == "mistral":
        return call_mistral(
            model,
            messages,
            api_key,
            max_output_tokens,
            response_schema,
            stream_callback,
        )
    return call_google(
        model,
        messages,
        api_key,
        max_output_tokens,
        response_schema,
        thinking_budget,
    )


class RoutedResponses:
    def create(self, **kwargs: Any) -> LLMResponse:
        return create_llm_response(**kwargs)


class RoutedLLMClient:
    def __init__(self) -> None:
        self.responses = RoutedResponses()


def get_llm_client() -> RoutedLLMClient | None:
    # Le client exposé au RAG ne doit être disponible qu'avec la clé du seul
    # fournisseur d'inférence autorisé.
    if not provider_api_key("google"):
        return None
    return RoutedLLMClient()
