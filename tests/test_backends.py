import io
import json
import urllib.error
import unittest
from unittest.mock import patch

import contextual2


class BackendTests(unittest.TestCase):
    @patch("contextual2.ensure_afm_server")
    @patch("contextual2.urllib.request.urlopen")
    def test_afm_requests_and_reads_final_stream_usage(self, urlopen, ensure_server):
        events = [
            {"choices": [{"delta": {"content": "OK"}}]},
            {"choices": [], "usage": {"prompt_tokens": 59, "completion_tokens": 3}},
        ]
        stream = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
        urlopen.return_value = io.BytesIO(stream.encode("utf-8"))
        chunks = list(contextual2.afm_chat_stream(
            contextual2.ChatModel("afm", "system"),
            [{"role": "user", "content": "Reply with OK."}], {},
        ))
        body = json.loads(urlopen.call_args.args[0].data)
        self.assertEqual(body["stream_options"], {"include_usage": True})
        self.assertEqual(chunks[-1]["prompt_eval_count"], 59)
        self.assertEqual(chunks[-1]["eval_count"], 3)
        self.assertTrue(chunks[-1]["done"])

    def test_litert_parameter_translation(self):
        model = contextual2.ChatModel("litert", "gemma4-26b")
        body = contextual2.litert_request_body(
            model,
            [{"role": "user", "content": "Hello"}],
            {
                "temperature": 0.2,
                "top_p": 0.9,
                "top_k": 40,
                "seed": 7,
                "num_predict": 128,
                "repeat_penalty": 1.1,
            },
            thinking_enabled=False,
            stream=True,
        )

        self.assertEqual(body["model"], "gemma4-26b")
        self.assertEqual(body["max_completion_tokens"], 128)
        self.assertEqual(body["reasoning_effort"], "none")
        self.assertEqual(body["stream_options"], {"include_usage": True})
        self.assertNotIn("repeat_penalty", body)

    def test_litert_request_has_bounded_default_output(self):
        model = contextual2.ChatModel("litert", "gemma4-26b")

        body = contextual2.litert_request_body(
            model,
            [{"role": "user", "content": "Hello"}],
            {},
            thinking_enabled=False,
            stream=True,
        )

        self.assertEqual(
            body["max_completion_tokens"],
            contextual2.LITERT_DEFAULT_MAX_COMPLETION_TOKENS,
        )

    @patch("contextual2.urllib.request.urlopen")
    def test_litert_model_discovery(self, urlopen):
        urlopen.return_value = io.BytesIO(json.dumps({
            "data": [{"id": "gemma4-26b"}, {"id": "gemma4-12b"}],
        }).encode("utf-8"))

        self.assertEqual(contextual2.list_litert_models(), ["gemma4-26b", "gemma4-12b"])

    @patch("contextual2.urllib.request.urlopen")
    def test_litert_stream_is_normalised_for_the_ui(self, urlopen):
        events = [
            {"choices": [{"delta": {"content": "Hello"}}]},
            {"choices": [{"delta": {"content": " world"}}]},
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 2,
                    "completion_tokens_details": {"reasoning_tokens": 0},
                },
            },
        ]
        stream = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
        stream += "data: [DONE]\n\n"
        urlopen.return_value = io.BytesIO(stream.encode("utf-8"))

        model = contextual2.ChatModel("litert", "gemma4-26b")
        chunks = list(contextual2.litert_chat_stream(
            model,
            [{"role": "user", "content": "Hello"}],
            {},
            thinking_enabled=False,
        ))

        self.assertEqual("".join(chunk["message"]["content"] for chunk in chunks), "Hello world")
        self.assertTrue(chunks[-1]["done"])
        self.assertEqual(chunks[-1]["prompt_eval_count"], 5)
        self.assertEqual(chunks[-1]["eval_count"], 2)

    @patch("contextual2.urllib.request.urlopen")
    def test_litert_rejects_reserved_gemma_tokens(self, urlopen):
        event = {"choices": [{"delta": {"content": "[multimodal]<unused30>"}}]}
        stream = f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n"
        urlopen.return_value = io.BytesIO(stream.encode("utf-8"))
        model = contextual2.ChatModel("litert", "gemma4-26b")

        with self.assertRaisesRegex(RuntimeError, "reserved Gemma control tokens"):
            list(contextual2.litert_chat_stream(
                model,
                [{"role": "user", "content": "Hello"}],
                {},
                thinking_enabled=False,
            ))

    @patch("contextual2.urllib.request.urlopen")
    def test_litert_reports_exhausted_thinking_budget(self, urlopen):
        urlopen.return_value = io.BytesIO(json.dumps({
            "choices": [{"message": {"role": "assistant", "content": None}}],
            "usage": {
                "completion_tokens": 64,
                "completion_tokens_details": {"reasoning_tokens": 61},
            },
        }).encode("utf-8"))
        model = contextual2.ChatModel("litert", "gemma4-26b")

        with self.assertRaisesRegex(RuntimeError, "Increase num_predict"):
            contextual2.chat_once(
                model,
                [{"role": "user", "content": "Think carefully"}],
                {"num_predict": 64},
                thinking_enabled=True,
            )

    def test_backend_parameter_support(self):
        litert = contextual2.ChatModel("litert", "gemma4-26b")
        mlx = contextual2.ChatModel("mlx", "gemma4-e4b-auslaw-v0.1")
        ollama = contextual2.ChatModel("ollama", "qwen3:8b")

        self.assertNotIn("repeat_penalty", contextual2.supported_parameters(litert))
        self.assertIn("repeat_penalty", contextual2.supported_parameters(mlx))
        self.assertIn("repeat_penalty", contextual2.supported_parameters(ollama))
        self.assertIn("temperature", contextual2.supported_parameters(litert))
        self.assertNotIn("num_ctx", contextual2.supported_parameters(mlx))

    @patch("contextual2.Prompt.ask", return_value="2")
    @patch("contextual2.list_mlx_models", return_value=[])
    @patch("contextual2.mlx_local_configuration_available", return_value=False)
    @patch("contextual2.list_litert_models", return_value=["gemma4-26b"])
    @patch("contextual2.ollama.list")
    def test_grouped_picker_selection_carries_backend(self, ollama_list, _litert_models, _mlx_local, _mlx_models, _prompt):
        ollama_list.return_value = {"models": [{"model": "qwen3:4b-instruct"}]}

        selected = contextual2.select_chat_model(is_interactive=True)

        self.assertEqual(selected, contextual2.ChatModel("litert", "gemma4-26b"))

    @patch.object(contextual2, "LITERT_CONTEXT_WINDOW_TOKENS", 1024)
    def test_litert_context_budget_preserves_system_and_latest_user_message(self):
        messages = [
            {"role": "system", "content": "Keep citations."},
            {"role": "user", "content": "A" * 1500},
            {"role": "assistant", "content": "B" * 1500},
            {"role": "user", "content": "Latest question"},
        ]

        prepared = contextual2.prepare_litert_messages(messages, {"num_predict": 512})

        self.assertEqual(prepared[0], messages[0])
        self.assertEqual(prepared[-1], messages[-1])
        self.assertNotEqual(prepared[1].get("content"), "B" * 1500)

    def test_mlx_parameter_translation(self):
        model = contextual2.ChatModel("mlx", "/Users/stlu5334/auslaw-gemma/models/gemma4-e4b-auslaw-v0.1")
        body = contextual2.mlx_request_body(
            model,
            [{"role": "user", "content": "Hello"}],
            {
                "temperature": 0.3,
                "top_p": 0.9,
                "top_k": 40,
                "min_p": 0.05,
                "seed": 7,
                "num_predict": 512,
                "repeat_penalty": 1.1,
                "stop": ["END"],
                "num_ctx": 8192,
            },
            thinking_enabled=True,
            stream=True,
        )

        self.assertEqual(body["model"], "/Users/stlu5334/auslaw-gemma/models/gemma4-e4b-auslaw-v0.1")
        self.assertEqual(model.display_name, "gemma4-e4b-auslaw-v0.1")
        self.assertEqual(body["max_tokens"], 512)
        self.assertEqual(body["repetition_penalty"], 1.1)
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": True})
        self.assertEqual(body["stream_options"], {"include_usage": True})
        self.assertNotIn("num_ctx", body)

    def test_mlx_request_has_default_max_tokens(self):
        model = contextual2.ChatModel("mlx", "gemma4-e4b-auslaw-v0.1")
        body = contextual2.mlx_request_body(
            model,
            [{"role": "user", "content": "Hello"}],
            {},
            thinking_enabled=False,
            stream=False,
        )

        self.assertEqual(body["max_tokens"], contextual2.MLX_DEFAULT_MAX_COMPLETION_TOKENS)
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})

    @patch("contextual2.urllib.request.urlopen")
    def test_mlx_model_discovery(self, urlopen):
        urlopen.return_value = io.BytesIO(json.dumps({
            "data": [
                {"id": "/Users/stlu5334/auslaw-gemma/models/gemma4-e4b-auslaw-v0.1"},
                {"id": "mlx-community/Qwen3-8B-4bit"},
            ],
        }).encode("utf-8"))

        self.assertEqual(
            contextual2.list_mlx_models(),
            [
                "/Users/stlu5334/auslaw-gemma/models/gemma4-e4b-auslaw-v0.1",
                "mlx-community/Qwen3-8B-4bit",
            ],
        )

    def test_mlx_server_launches_configured_model(self):
        expected_model = "/Users/stlu5334/auslaw-gemma/models/gemma4-e4b-auslaw-v0.1"
        with patch.object(contextual2, "_mlx_server_process", None), \
                patch.object(contextual2, "_mlx_server_models", side_effect=[
                    urllib.error.URLError("server is not running"),
                    [expected_model],
                ]), \
                patch.object(contextual2.subprocess, "Popen") as popen, \
                patch.object(contextual2.os.path, "isfile", return_value=True), \
                patch.object(contextual2.os, "access", return_value=True):
            process = popen.return_value
            process.poll.return_value = None

            contextual2.ensure_mlx_server()

        popen.assert_called_once_with(
            [
                "/Users/stlu5334/auslaw-gemma/.venv/bin/mlx_lm.server",
                "--host", "127.0.0.1",
                "--port", "8080",
                "--model", expected_model,
            ],
            stdin=contextual2.subprocess.DEVNULL,
            stdout=contextual2.subprocess.DEVNULL,
            stderr=contextual2.subprocess.DEVNULL,
        )

    def test_configured_mlx_model_is_selectable_without_running_server(self):
        expected_model = "/Users/stlu5334/auslaw-gemma/models/gemma4-e4b-auslaw-v0.1"
        with patch.object(contextual2.ollama, "list", return_value={"models": []}), \
                patch.object(contextual2, "list_litert_models", return_value=[]), \
                patch.object(contextual2, "list_mlx_models", side_effect=urllib.error.URLError("server is not running")), \
                patch.object(contextual2, "mlx_local_configuration_available", return_value=True), \
                patch.object(contextual2, "ensure_mlx_server") as ensure, \
                patch.object(contextual2.Prompt, "ask", return_value="1"):
            selected = contextual2.select_chat_model(is_interactive=True)

        self.assertEqual(selected, contextual2.ChatModel("mlx", expected_model))
        ensure.assert_called_once()

    @patch("contextual2.ensure_mlx_server", return_value=None)
    @patch("contextual2.urllib.request.urlopen")
    def test_mlx_stream_is_normalised_for_the_ui(self, urlopen, _ensure):
        events = [
            {"choices": [{"delta": {"reasoning": "Step 1."}}]},
            {"choices": [{"delta": {"content": "Answer"}}]},
            {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 6}},
        ]
        stream = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
        stream += "data: [DONE]\n\n"
        urlopen.return_value = io.BytesIO(stream.encode("utf-8"))

        model = contextual2.ChatModel("mlx", "gemma4-e4b-auslaw-v0.1")
        chunks = list(contextual2.mlx_chat_stream(
            model,
            [{"role": "user", "content": "Hello"}],
            {},
            thinking_enabled=True,
        ))

        self.assertEqual("".join(chunk["message"]["thinking"] for chunk in chunks), "Step 1.")
        self.assertEqual("".join(chunk["message"]["content"] for chunk in chunks), "Answer")
        self.assertTrue(chunks[-1]["done"])
        self.assertEqual(chunks[-1]["prompt_eval_count"], 10)
        self.assertEqual(chunks[-1]["eval_count"], 6)

    @patch("contextual2.ensure_mlx_server", return_value=None)
    @patch("contextual2.urllib.request.urlopen")
    def test_mlx_chat_once(self, urlopen, _ensure):
        urlopen.return_value = io.BytesIO(json.dumps({
            "choices": [{"message": {"role": "assistant", "content": "OK", "reasoning": "Brief"}}],
            "usage": {"prompt_tokens": 4, "completion_tokens": 2},
        }).encode("utf-8"))

        model = contextual2.ChatModel("mlx", "gemma4-e4b-auslaw-v0.1")
        result = contextual2.chat_once(model, [{"role": "user", "content": "Hi"}], {}, thinking_enabled=False)

        self.assertEqual(result["message"]["content"], "OK")
        self.assertEqual(result["message"]["thinking"], "Brief")
        self.assertEqual(result["prompt_eval_count"], 4)
        self.assertEqual(result["eval_count"], 2)

    @patch("contextual2.ensure_mlx_server", return_value=None)
    @patch("contextual2.Prompt.ask", return_value="3")
    @patch("contextual2.list_mlx_models", return_value=["/Users/stlu5334/auslaw-gemma/models/gemma4-e4b-auslaw-v0.1"])
    @patch("contextual2.list_litert_models", return_value=["gemma4-26b"])
    @patch("contextual2.ollama.list")
    def test_grouped_picker_selection_carries_mlx_backend(self, ollama_list, _litert_models, _mlx_models, _prompt, _ensure):
        ollama_list.return_value = {"models": [{"model": "qwen3:4b-instruct"}]}

        selected = contextual2.select_chat_model(is_interactive=True)

        self.assertEqual(
            selected,
            contextual2.ChatModel("mlx", "/Users/stlu5334/auslaw-gemma/models/gemma4-e4b-auslaw-v0.1"),
        )


if __name__ == "__main__":
    unittest.main()
