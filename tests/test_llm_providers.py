from __future__ import annotations

import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

from interface.backend import llm_providers
from interface.backend.utilities import serialize_openai_response


class LlmProviderTests(unittest.TestCase):
    def http_response(self, payload, *, status_code=200):
        response = Mock()
        response.ok = 200 <= status_code < 300
        response.status_code = status_code
        response.json.return_value = payload
        response.text = json.dumps(payload)
        return response

    def test_provider_is_inferred_from_model_identifier(self) -> None:
        self.assertEqual(
            llm_providers.provider_for_model("gpt-5.6-terra"),
            "openai",
        )
        self.assertEqual(
            llm_providers.provider_for_model("mistral-medium-latest"),
            "mistral",
        )
        # DeepSeek is hosted and billed by Mistral.
        self.assertEqual(
            llm_providers.provider_for_model("deepseek-v4-1-flash-1017"),
            "mistral",
        )
        self.assertEqual(
            llm_providers.provider_for_model("gemini-3.6-flash"),
            "google",
        )

    def test_unknown_model_requires_an_explicit_supported_provider(self) -> None:
        with self.assertRaisesRegex(
            llm_providers.LLMProviderError,
            "Fournisseur impossible",
        ):
            llm_providers.provider_for_model("custom-model")

    def test_structured_response_rejects_missing_required_keys(self) -> None:
        with self.assertRaisesRegex(ValueError, "topic"):
            llm_providers.validate_structured_response(
                {"follow_up": True, "reformulated_question": "Question"},
                {
                    "type": "object",
                    "required": ["follow_up", "reformulated_question", "topic"],
                },
                "Mistral",
            )

    def test_structured_response_emits_a_validation_span(self) -> None:
        operation = MagicMock()
        context = MagicMock()
        context.__enter__.return_value = operation
        with patch.object(llm_providers, "trace_operation", return_value=context) as trace:
            result = llm_providers.validate_structured_response(
                {"follow_up": True, "topic": "Aymerich"},
                {"type": "object", "required": ["follow_up", "topic"]},
                "Mistral",
            )

        self.assertEqual(result["topic"], "Aymerich")
        trace.assert_called_once_with(
            "structured_output_validation",
            kind="CHAIN",
            input_value={
                "provider": "mistral",
                "required_keys": ["follow_up", "topic"],
                "returned_keys": ["follow_up", "topic"],
            },
        )
        operation.set_output.assert_called_once_with({"valid": True})

    def test_invalid_json_validation_emits_a_failed_span(self) -> None:
        operation = MagicMock()
        context = MagicMock()
        context.__enter__.return_value = operation
        with patch.object(llm_providers, "trace_operation", return_value=context):
            with self.assertRaisesRegex(ValueError, "objet JSON structuré attendu"):
                llm_providers.validate_structured_response(
                    None,
                    {"type": "object", "required": ["topic"]},
                    "Mistral",
                    failure_reason="invalid_json",
                )

        operation.set_output.assert_called_once_with(
            {"valid": False, "reason": "invalid_json"}
        )

    def test_manual_llm_span_exposes_phoenix_message_cards_and_token_usage(self) -> None:
        operation = MagicMock()
        trace_context = MagicMock()
        trace_context.__enter__.return_value = operation
        response = SimpleNamespace(
            output_text="Réponse claire",
            usage={
                "input_tokens": 12,
                "output_tokens": 4,
                "total_tokens": 16,
            },
        )
        messages = [
            {"role": "system", "content": "Sois bref."},
            {"role": "user", "content": "Bonjour"},
        ]

        with patch.object(
            llm_providers,
            "trace_operation",
            return_value=trace_context,
        ) as trace:
            result = llm_providers.invoke_traced_model(
                "openai",
                "gpt-5.6-terra",
                messages,
                lambda: response,
                invocation_parameters={"model": "gpt-5.6-terra"},
            )

        self.assertIs(result, response)
        trace.assert_called_once_with(
            "gpt-5.6-terra",
            kind="LLM",
            input_value=messages,
            attributes={
                "llm.provider": "openai",
                "llm.system": "openai",
                "llm.model_name": "gpt-5.6-terra",
                "llm.invocation_parameters": {"model": "gpt-5.6-terra"},
            },
        )
        attributes = {
            item.args[0]: item.args[1]
            for item in operation.set_attribute.call_args_list
        }
        self.assertEqual(
            attributes["llm.input_messages.0.message.content"],
            "Sois bref.",
        )
        self.assertEqual(
            attributes["llm.output_messages.0.message.content"],
            "Réponse claire",
        )
        self.assertEqual(attributes["llm.token_count.prompt"], 12)
        self.assertEqual(attributes["llm.token_count.completion"], 4)
        self.assertEqual(attributes["llm.token_count.total"], 16)

    def test_mistral_span_exposes_the_chat_completion_message(self) -> None:
        operation = MagicMock()
        trace_context = MagicMock()
        trace_context.__enter__.return_value = operation
        response = MagicMock()
        response.model_dump.return_value = {
            "choices": [{"message": {"content": "Réponse Mistral"}}]
        }

        with patch.object(
            llm_providers,
            "trace_operation",
            return_value=trace_context,
        ):
            llm_providers.invoke_traced_model(
                "mistral",
                "mistral-medium-latest",
                [{"role": "user", "content": "Bonjour"}],
                lambda: response,
            )

        attributes = {
            item.args[0]: item.args[1]
            for item in operation.set_attribute.call_args_list
        }
        self.assertEqual(
            attributes["llm.output_messages.0.message.content"],
            "Réponse Mistral",
        )

    def test_mistral_usage_info_object_is_exported_to_phoenix(self) -> None:
        operation = MagicMock()
        usage = SimpleNamespace(
            prompt_tokens=12,
            completion_tokens=4,
            total_tokens=16,
        )

        llm_providers.add_llm_usage_attributes(
            operation,
            SimpleNamespace(usage=usage),
            model="mistral-medium-latest",
        )

        attributes = {
            item.args[0]: item.args[1]
            for item in operation.set_attribute.call_args_list
        }
        self.assertEqual(attributes["llm.token_count.prompt"], 12)
        self.assertEqual(attributes["llm.token_count.completion"], 4)
        self.assertEqual(attributes["llm.token_count.total"], 16)
        self.assertEqual(attributes["llm.cost.prompt"], 0.000018)
        self.assertEqual(attributes["llm.cost.completion"], 0.00003)
        self.assertEqual(attributes["llm.cost.total"], 0.000048)

    def test_web_search_connector_tokens_and_calls_are_priced(self) -> None:
        operation = MagicMock()
        # Shape returned by the Conversations API after a web search.
        usage = SimpleNamespace(
            prompt_tokens=5644,
            completion_tokens=227,
            total_tokens=20857,
            connector_tokens=14986,
            connectors={"web_search": 3},
        )

        with (
            patch.dict(os.environ, {llm_providers.WEB_SEARCH_COST_ENV: "0.03"}),
            llm_providers.track_llm_costs() as totals,
        ):
            llm_providers.add_llm_usage_attributes(
                operation,
                SimpleNamespace(usage=usage),
                model="mistral-large-latest",
            )

        attributes = {
            item.args[0]: item.args[1]
            for item in operation.set_attribute.call_args_list
        }
        self.assertEqual(attributes["llm.token_count.connector"], 14986)
        self.assertEqual(attributes["llm.web_search.calls"], 3)
        self.assertAlmostEqual(attributes["llm.cost.connector"], 0.0104902)
        self.assertAlmostEqual(attributes["llm.cost.web_search"], 0.09)
        self.assertAlmostEqual(
            attributes["llm.cost.total"], 0.0039508 + 0.0004767 + 0.0104902 + 0.09
        )
        self.assertAlmostEqual(totals.tools_usd, 0.1004902)
        self.assertAlmostEqual(totals.total_usd, attributes["llm.cost.total"])

    def test_cached_input_is_priced_at_the_cached_rate(self) -> None:
        operation = MagicMock()
        usage = {
            "prompt_tokens": 1_000_000, "completion_tokens": 100_000,
            "prompt_tokens_details": {"cached_tokens": 400_000},
            "completion_tokens_details": {"reasoning_tokens": 90_000},
        }
        with patch.dict(os.environ, {llm_providers.LLM_COST_RATES_ENV: ""}), \
                llm_providers.track_llm_costs() as totals:
            llm_providers.add_llm_usage_attributes(operation, SimpleNamespace(usage=usage), model="mistral-large-4")

        attributes = self.span_attributes(operation)
        # 600k input × 0.70 + 400k cached × 0.07, per million.
        self.assertAlmostEqual(attributes["llm.cost.prompt"], 0.42 + 0.028)
        self.assertAlmostEqual(attributes["llm.cost.completion"], 0.21)
        self.assertEqual(attributes["llm.token_count.prompt_details.cache_read"], 400_000)
        self.assertEqual(attributes["llm.token_count.completion_details.reasoning"], 90_000)
        self.assertEqual((totals.priced_calls, totals.unpriced_calls), (1, 0))

    def test_a_model_without_a_cached_rate_prices_cached_tokens_as_input(self) -> None:
        with patch.dict(os.environ, {llm_providers.LLM_COST_RATES_ENV: ""}):
            cost = llm_providers.estimated_llm_cost_usd(
                "deepseek-v4-1-flash-1017", 1_000_000, 0, cached_tokens=400_000
            )
            overridden = None
        with patch.dict(os.environ, {llm_providers.LLM_COST_RATES_ENV: json.dumps(
            {"deepseek-v4-1-flash-1017": {"prompt": 0.30, "completion": 1.20, "cached": 0.03}}
        )}):
            overridden = llm_providers.estimated_llm_cost_usd(
                "deepseek-v4-1-flash-1017", 1_000_000, 0, cached_tokens=400_000
            )

        self.assertAlmostEqual(cost[0], 0.30)
        self.assertAlmostEqual(overridden[0], 0.6 * 0.30 + 0.4 * 0.03)

    def test_a_model_without_tariff_is_counted_as_unpriced(self) -> None:
        operation = MagicMock()
        usage = {"prompt_tokens": 1000, "completion_tokens": 100}
        with llm_providers.track_llm_costs() as totals:
            llm_providers.add_llm_usage_attributes(operation, SimpleNamespace(usage=usage), model="modele-inconnu")

        attributes = self.span_attributes(operation)
        self.assertTrue(attributes["llm.cost.unpriced"])
        self.assertNotIn("llm.cost.total", attributes)
        self.assertEqual((totals.priced_calls, totals.unpriced_calls, totals.total_usd), (0, 1, 0.0))

    def test_a_question_inside_a_canary_run_adds_its_cost_to_both(self) -> None:
        with llm_providers.track_llm_costs() as canary:
            with llm_providers.track_llm_costs() as question:
                llm_providers._ACTIVE_LLM_COST_TOTALS.get().prompt_usd += 0.01
                llm_providers._ACTIVE_LLM_COST_TOTALS.get().priced_calls += 1
            self.assertIs(llm_providers._ACTIVE_LLM_COST_TOTALS.get(), canary)

        self.assertAlmostEqual(question.total_usd, 0.01)
        self.assertAlmostEqual(canary.total_usd, 0.01)
        self.assertEqual(canary.priced_calls, 1)
        self.assertIsNone(llm_providers._ACTIVE_LLM_COST_TOTALS.get())

    def span_attributes(self, operation: MagicMock) -> dict:
        return {item.args[0]: item.args[1] for item in operation.set_attribute.call_args_list}

    def test_question_embedding_is_priced_from_reported_tokens(self) -> None:
        operation = MagicMock()
        response = SimpleNamespace(
            data=[SimpleNamespace(embedding=[0.1])],
            usage=SimpleNamespace(prompt_tokens=20_000, total_tokens=20_000),
        )

        with patch.dict(os.environ, {}, clear=False), llm_providers.track_llm_costs() as totals:
            os.environ.pop(llm_providers.EMBEDDING_COST_ENV, None)
            llm_providers.add_embedding_cost_attributes(
                operation, response, model="text-embedding-3-large"
            )

        attributes = self.span_attributes(operation)
        self.assertEqual(attributes["embedding.token_count"], 20_000)
        self.assertAlmostEqual(attributes["llm.cost.total"], 0.0026)
        self.assertAlmostEqual(totals.retrieval_usd, 0.0026)
        self.assertAlmostEqual(totals.total_usd, 0.0026)

    def test_unknown_embedding_model_is_left_unpriced(self) -> None:
        operation = MagicMock()
        response = SimpleNamespace(usage=SimpleNamespace(prompt_tokens=10))

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(llm_providers.EMBEDDING_COST_ENV, None)
            llm_providers.add_embedding_cost_attributes(operation, response, model="other-embedding")

        self.assertNotIn("llm.cost.total", self.span_attributes(operation))

    def test_rerank_is_priced_per_billed_search_unit(self) -> None:
        operation = MagicMock()
        response = SimpleNamespace(
            meta=SimpleNamespace(billed_units=SimpleNamespace(search_units=2.0))
        )

        with (
            patch.dict(os.environ, {llm_providers.RERANK_COST_ENV: "0.002"}),
            llm_providers.track_llm_costs() as totals,
        ):
            llm_providers.add_rerank_cost_attributes(
                operation, llm_providers.rerank_search_units(response)
            )

        attributes = self.span_attributes(operation)
        self.assertEqual(attributes["reranker.search_units"], 2.0)
        self.assertAlmostEqual(attributes["llm.cost.total"], 0.004)
        self.assertAlmostEqual(totals.retrieval_usd, 0.004)

    def test_rerank_without_billed_units_counts_one_search(self) -> None:
        self.assertEqual(llm_providers.rerank_search_units(SimpleNamespace()), 1)

    def test_usage_from_stream_event_reads_nested_mistral_data(self) -> None:
        usage = {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11}

        extracted = llm_providers.usage_from_response(
            SimpleNamespace(data=SimpleNamespace(usage=usage))
        )

        self.assertEqual(extracted, usage)

    def test_every_llm_invocation_gets_its_own_structured_phoenix_attributes(self) -> None:
        operations = [MagicMock(), MagicMock()]
        contexts = []
        for operation in operations:
            context = MagicMock()
            context.__enter__.return_value = operation
            contexts.append(context)
        responses = [
            SimpleNamespace(output_text="Première réponse", usage={}),
            SimpleNamespace(output_text="Deuxième réponse", usage={}),
        ]

        with patch.object(
            llm_providers,
            "trace_operation",
            side_effect=contexts,
        ) as trace:
            for response in responses:
                llm_providers.invoke_traced_model(
                    "openai",
                    "gpt-5.6-terra",
                    [{"role": "user", "content": "Question"}],
                    lambda response=response: response,
                )

        self.assertEqual(trace.call_count, 2)
        for operation, expected_output in zip(
            operations,
            ("Première réponse", "Deuxième réponse"),
        ):
            attributes = {
                item.args[0]: item.args[1]
                for item in operation.set_attribute.call_args_list
            }
            self.assertEqual(
                attributes["llm.input_messages.0.message.content"],
                "Question",
            )
            self.assertEqual(
                attributes["llm.output_messages.0.message.content"],
                expected_output,
            )

    def openai_call(self, sdk_response: object, environment: dict[str, str], **kwargs):
        client = Mock()
        client.responses.create.return_value = sdk_response
        with (
            patch.dict(os.environ, {"OPENAI_API_KEY": "secret", **environment}, clear=False),
            patch.object(llm_providers, "OpenAI", return_value=client) as openai_client,
        ):
            response = llm_providers.create_llm_response(**kwargs)
        return response, openai_client.call_args.kwargs, client.responses.create.call_args.kwargs

    def test_openai_uses_the_responses_api_and_normalizes_response(self) -> None:
        raw = {
            "id": "resp_123",
            "output": [
                {
                    "type": "message",
                    "content": [
                        {"type": "output_text", "text": "OpenAI"}
                    ],
                }
            ],
        }
        sdk_response = SimpleNamespace(output_text="OpenAI", model_dump=lambda mode: raw)

        response, client_options, request = self.openai_call(
            sdk_response,
            {"OPENAI_SERVICE_TIER": ""},
            model="gpt-5.6-sol",
            input="Bonjour",
            max_output_tokens=200,
            store=False,
        )

        self.assertEqual(response.output_text, "OpenAI")
        self.assertEqual(response.raw_payload, raw)
        self.assertEqual(client_options["api_key"], "secret")
        self.assertEqual(request["model"], "gpt-5.6-sol")
        self.assertEqual(request["input"], [{"role": "user", "content": "Bonjour"}])
        self.assertEqual(request["max_output_tokens"], 200)
        self.assertFalse(request["store"])
        self.assertEqual(request["service_tier"], "fast")

    def test_openai_forwards_reasoning_and_verbosity(self) -> None:
        sdk_response = SimpleNamespace(output_text="OpenAI", model_dump=lambda mode: {})

        _, _, request = self.openai_call(
            sdk_response,
            {},
            model="gpt-5.6-luna",
            input="Bonjour",
            reasoning_effort="none",
            verbosity="low",
        )

        self.assertEqual(request["reasoning"], {"effort": "none"})
        self.assertEqual(request["text"], {"verbosity": "low"})

    def test_openai_requests_and_validates_structured_output(self) -> None:
        schema = {
            "type": "object",
            "properties": {"topic": {"type": "string"}},
            "required": ["topic"],
        }
        sdk_response = SimpleNamespace(
            output_text='{"topic": "pâtisserie"}',
            model_dump=lambda mode: {},
        )

        response, _, request = self.openai_call(
            sdk_response,
            {},
            model="gpt-5.6-sol",
            input="Bonjour",
            response_schema=schema,
        )

        self.assertEqual(
            request["text"]["format"],
            {"type": "json_schema", "name": "rag_response", "schema": schema, "strict": True},
        )
        self.assertEqual(response.output_text, '{"topic": "pâtisserie"}')

    def test_openai_rejects_structured_output_missing_required_keys(self) -> None:
        sdk_response = SimpleNamespace(output_text="{}", model_dump=lambda mode: {})

        with self.assertRaisesRegex(llm_providers.LLMProviderError, "topic"):
            self.openai_call(
                sdk_response,
                {},
                model="gpt-5.6-sol",
                input="Bonjour",
                response_schema={"type": "object", "required": ["topic"]},
            )

    def test_openai_uses_configured_regional_base_url(self) -> None:
        sdk_response = SimpleNamespace(output_text="OpenAI", model_dump=lambda mode: {})

        _, client_options, _ = self.openai_call(
            sdk_response,
            {},
            model="gpt-5.6-sol",
            input="Bonjour",
            openai_base_url="https://eu.api.openai.com/v1",
        )

        self.assertEqual(client_options["base_url"], "https://eu.api.openai.com/v1")

    def test_openai_request_tier_overrides_environment_tier(self) -> None:
        sdk_response = SimpleNamespace(output_text="OpenAI", model_dump=lambda mode: {})

        _, _, request = self.openai_call(
            sdk_response,
            {"OPENAI_SERVICE_TIER": "default"},
            model="gpt-5.6-sol",
            input="Bonjour",
            openai_service_tier="fast",
        )

        self.assertEqual(request["service_tier"], "fast")

    def test_openai_uses_configured_fast_service_tier(self) -> None:
        sdk_response = SimpleNamespace(
            output_text="OpenAI",
            model_dump=lambda mode: {"service_tier": "priority"},
        )

        _, _, request = self.openai_call(
            sdk_response,
            {"OPENAI_SERVICE_TIER": "fast"},
            model="gpt-5.6-sol",
            input="Bonjour",
        )

        self.assertEqual(request["service_tier"], "fast")

    def test_mistral_uses_official_chat_sdk(self) -> None:
        raw = {
            "choices": [
                {"message": {"content": "Mistral"}}
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 3,
                "total_tokens": 13,
            },
        }
        sdk_response = SimpleNamespace(model_dump=lambda mode: raw)
        client = Mock()
        client.chat.complete.return_value = sdk_response
        with (
            patch.dict(os.environ, {"MISTRAL_API_KEY": "secret"}, clear=False),
            patch.object(
                llm_providers,
                "Mistral",
                return_value=client,
            ) as mistral,
        ):
            response = llm_providers.create_llm_response(
                model="mistral-medium-latest",
                input=[
                    {"role": "system", "content": "Réponds brièvement."},
                    {"role": "user", "content": "Bonjour"},
                ],
                max_output_tokens=300,
            )

        self.assertEqual(response.output_text, "Mistral")
        mistral.assert_called_once_with(
            api_key="secret",
            timeout_ms=llm_providers.REQUEST_TIMEOUT_SECONDS * 1000,
        )
        request = client.chat.complete.call_args.kwargs
        self.assertEqual(request["model"], "mistral-medium-latest")
        self.assertEqual(request["max_tokens"], 300)
        self.assertEqual(request["messages"][0]["role"], "system")
        self.assertEqual(response.raw_payload, raw)

    def test_mistral_runtime_limits_are_configurable(self) -> None:
        sdk_response = SimpleNamespace(model_dump=lambda mode: {})
        client = Mock()
        client.chat.complete.return_value = sdk_response
        with (
            patch.dict(
                os.environ,
                {
                    "MISTRAL_API_KEY": "secret",
                    llm_providers.LLM_REQUEST_TIMEOUT_ENV: "45",
                    llm_providers.LLM_MAX_RETRIES_ENV: "0",
                },
                clear=False,
            ),
            patch.object(
                llm_providers,
                "Mistral",
                return_value=client,
            ) as mistral,
        ):
            llm_providers.create_llm_response(
                model="mistral-medium-latest",
                input=[{"role": "user", "content": "Bonjour"}],
            )

        self.assertEqual(mistral.call_args.kwargs["timeout_ms"], 45000)

    def test_mistral_does_not_set_an_inference_region(self) -> None:
        sdk_response = SimpleNamespace(model_dump=lambda mode: {})
        client = Mock()
        client.chat.complete.return_value = sdk_response
        with (
            patch.dict(os.environ, {"MISTRAL_API_KEY": "secret"}, clear=False),
            patch.object(llm_providers, "Mistral", return_value=client) as mistral,
        ):
            llm_providers.create_llm_response(
                model="mistral-large-latest",
                input="Bonjour",
            )

        self.assertNotIn("base_url", mistral.call_args.kwargs)

    def test_streamed_mistral_answer_is_priced(self) -> None:
        def event(data: dict) -> SimpleNamespace:
            # Same shape as the SDK: payload under .data, usage on the last event.
            return SimpleNamespace(data=SimpleNamespace(**data), model_dump=lambda mode: {"data": data})

        events = [
            event({"choices": [{"delta": {"content": "Bonjour"}}]}),
            event(
                {
                    "choices": [{"delta": {}}],
                    "usage": {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100},
                }
            ),
        ]
        client = Mock()
        client.chat.stream.return_value = iter(events)
        with (
            patch.dict(os.environ, {"MISTRAL_API_KEY": "secret"}, clear=False),
            patch.object(llm_providers, "Mistral", return_value=client),
            llm_providers.track_llm_costs() as totals,
        ):
            response = llm_providers.create_llm_response(
                model="mistral-medium-latest",
                input="Bonjour",
                stream_callback=lambda _fragment: None,
            )

        self.assertEqual(response.output_text, "Bonjour")
        self.assertEqual(totals.priced_calls, 1)
        self.assertAlmostEqual(totals.total_usd, 1000 * 1.5 / 1e6 + 100 * 7.5 / 1e6)

    def test_mistral_rejects_missing_structured_result(self) -> None:
        raw = SimpleNamespace(model_dump=lambda mode: {"choices": [{"message": {"content": "texte non structure"}}]})
        client = Mock()
        client.chat.complete.return_value = raw
        with (
            patch.dict(os.environ, {"MISTRAL_API_KEY": "secret"}, clear=False),
            patch.object(llm_providers, "Mistral", return_value=client),
        ):
            with self.assertRaisesRegex(
                llm_providers.LLMProviderError,
                "objet JSON structuré attendu",
            ):
                llm_providers.create_llm_response(
                    model="mistral-medium-latest",
                    input="Bonjour",
                    response_schema={"type": "object"},
                )

    def test_google_uses_google_genai_sdk(self) -> None:
        raw = {"id": "google-response"}
        sdk_response = SimpleNamespace(text="Google", model_dump=lambda mode: raw)
        client = Mock()
        client.models.generate_content.return_value = sdk_response
        operation = MagicMock()
        trace_context = MagicMock()
        trace_context.__enter__.return_value = operation
        with (
            patch.dict(os.environ, {"GOOGLE_API_KEY": "secret", "GEMINI_API_KEY": ""}, clear=False),
            patch.object(llm_providers.genai, "Client", return_value=client) as google_client,
            patch.object(
                llm_providers,
                "trace_operation",
                return_value=trace_context,
            ),
        ):
            response = llm_providers.create_llm_response(
                model="gemini-3.5-flash-lite",
                input=[
                    {"role": "system", "content": "Réponds brièvement."},
                    {"role": "user", "content": "Bonjour"},
                ],
                max_output_tokens=400,
            )

        self.assertEqual(response.output_text, "Google")
        self.assertEqual(google_client.call_args.kwargs["api_key"], "secret")
        self.assertEqual(
            google_client.call_args.kwargs["http_options"].timeout,
            300_000,
        )
        self.assertEqual(
            google_client.call_args.kwargs["http_options"].retry_options.attempts,
            5,
        )
        request = client.models.generate_content.call_args.kwargs
        self.assertEqual(request["model"], "gemini-3.5-flash-lite")
        self.assertEqual(request["config"].max_output_tokens, 400)
        self.assertEqual(request["config"].system_instruction, "Réponds brièvement.")
        self.assertEqual(request["config"].service_tier, "priority")
        self.assertEqual(request["config"].thinking_config.thinking_level.value, "LOW")
        attributes = {
            item.args[0]: item.args[1]
            for item in operation.set_attribute.call_args_list
        }
        self.assertEqual(attributes["google.thinking_level.requested"], "low")

    def test_google_forwards_thinking_budget(self) -> None:
        sdk_response = SimpleNamespace(text="Google", model_dump=lambda mode: {})
        client = Mock()
        client.models.generate_content.return_value = sdk_response
        with (
            patch.dict(os.environ, {"GOOGLE_API_KEY": "secret"}, clear=False),
            patch.object(llm_providers.genai, "Client", return_value=client),
        ):
            llm_providers.create_llm_response(
                model="gemini-3.6-flash",
                input="Bonjour",
                thinking_budget=1024,
            )

        config = client.models.generate_content.call_args.kwargs["config"]
        self.assertEqual(config.thinking_config.thinking_budget, 1024)

    def test_gemini_38_flash_uses_server_default_thinking(self) -> None:
        sdk_response = SimpleNamespace(text="Google", model_dump=lambda mode: {})
        client = Mock()
        client.models.generate_content.return_value = sdk_response
        with (
            patch.dict(os.environ, {"GOOGLE_API_KEY": "secret"}, clear=False),
            patch.object(
                llm_providers.genai,
                "Client",
                return_value=client,
            ),
        ):
            llm_providers.create_llm_response(
                model="gemini-3.8-flash",
                input="Bonjour",
            )

        config = client.models.generate_content.call_args.kwargs["config"]
        self.assertEqual(config.thinking_config.thinking_level.value, "LOW")
        self.assertEqual(config.service_tier, "priority")

    def test_normalized_response_is_serializable_for_phoenix_traces(self) -> None:
        response = llm_providers.LLMResponse(
            provider="mistral",
            model="mistral-small-latest",
            output_text="Réponse",
            raw_payload={"id": "abc", "usage": {"total_tokens": 12}},
        )

        serialized = serialize_openai_response(response)

        self.assertEqual(
            json.loads(serialized),
            {"id": "abc", "usage": {"total_tokens": 12}},
        )


if __name__ == "__main__":
    unittest.main()
