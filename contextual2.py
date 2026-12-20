#!/usr/bin/env python3  
import ollama  
import pandas as pd  
import os  
import docx  
from PyPDF2 import PdfReader  
from rich.console import Console  
from rich.theme import Theme
from rich.padding import Padding
from rich.segment import Segment
from rich.markdown import Markdown  
from rich.prompt import Prompt, IntPrompt  
from rich.align import Align  
from rich.columns import Columns  
from rich.table import Table  
from rich.text import Text  
from rich.spinner import Spinner  
import sys  
import argparse  
import pyfiglet  
import time  
from datetime import datetime  
import io  
from pick import pick  
import chromadb  
import re  
import json  
import urllib.request  
import urllib.error  
import subprocess  
import shutil  
import shlex  
from rich.progress import track, ProgressBar  
from rich.live import Live  
from rich.console import Group  
from prompt_toolkit import PromptSession  
from prompt_toolkit.key_binding import KeyBindings  
from prompt_toolkit.filters import Condition  
from prompt_toolkit.application import get_app  
from prompt_toolkit.styles import Style as PromptStyle
from prompt_toolkit.output import ColorDepth
from prompt_toolkit.utils import get_cwidth
import threading  
import queue
import atexit
from contextlib import contextmanager
from dataclasses import dataclass

try:
    from chonkie import RecursiveChunker
    from chonkie.refinery import OverlapRefinery
except ImportError:
    RecursiveChunker = None
    OverlapRefinery = None

CHUNK_SIZE = 4000
CHUNK_OVERLAP = 400

# --- Ollama embeddings compatibility helper ---
def embed_text(model: str, text: str):
    """
    Calls ollama.embeddings with the right argument name across client versions.
    Newer clients accept 'input=', older ones require 'prompt='.
    """
    try:
        # Newer clients
        return ollama.embeddings(model=model, input=text)
    except TypeError:
        # Older clients
        return ollama.embeddings(model=model, prompt=text)

def embedding_input(model: str, text: str, purpose: str) -> str:
    """Format text for embedding models that benefit from task-specific prompts."""
    if model and "embeddinggemma" in model.lower():
        if purpose == "document":
            return f"task: document embedding | text: {text}"
        if purpose == "query":
            return f"task: query embedding | query: {text}"
    return text
    
VALID_GENERATION_PARAMETERS = {
    "seed": int,  
    "num_predict": int,  
    "top_k": int,  
    "top_p": float,  
    "min_p": float,  
    "num_ctx": int,  
    "temperature": float,  
    "repeat_penalty": float,  
    "repeat_last_n": int,  
    "num_gpu": int,  
    "stop": list,  
}  
  
GENERATION_PARAMETER_PRESETS = {
    "cold": {  
        "temperature": 0.35,  
        "top_p": 0.85,  
        "num_predict": 1024,  
        "repeat_penalty": 1.10,  
    },  
    "balanced": {  
        "temperature": 0.70,  
        "top_p": 0.97,  
        "num_predict": 768,  
        "repeat_penalty": 1.15,  
    },  
    "warm": {  
        "temperature": 0.95,  
        "top_p": 0.95,  
        "num_predict": 768,  
        "repeat_penalty": 1.05,  
    },  
}  

PARAMETER_DESCRIPTIONS = {
    "seed": "Random number seed",
    "num_predict": "Maximum number of tokens to generate",
    "top_k": "Sample from the top k tokens",
    "top_p": "Cumulative probability sampling threshold",
    "min_p": "Minimum probability relative to the most likely token",
    "num_ctx": "Context-window size",
    "temperature": "Sampling temperature",
    "repeat_penalty": "Repetition penalty",
    "repeat_last_n": "Number of recent tokens considered for repetition penalties",
    "num_gpu": "Number of layers assigned to the GPU",
    "stop": "Stop sequence",
}

BACKEND_PARAMETER_SUPPORT = {
    "ollama": frozenset(VALID_GENERATION_PARAMETERS),
    "litert": frozenset({"seed", "num_predict", "top_k", "top_p", "temperature"}),
    "mlx": frozenset({"seed", "num_predict", "top_k", "top_p", "min_p", "temperature", "repeat_penalty", "stop"}),
    "afm": frozenset({"num_predict", "temperature"}),
}

MLX_BASE_URL_ENV = "CONTEXTUAL_MLX_BASE_URL"
DEFAULT_MLX_BASE_URL = "http://127.0.0.1:8080/v1"
MLX_DISCOVERY_TIMEOUT_SECONDS = 2
MLX_CONTEXT_WINDOW_ENV = "CONTEXTUAL_MLX_CONTEXT_TOKENS"
MLX_DEFAULT_MAX_COMPLETION_TOKENS = int(os.environ.get("CONTEXTUAL_MLX_MAX_COMPLETION_TOKENS", "1024"))
MLX_SERVER_START_TIMEOUT_SECONDS = 60
_mlx_server_process = None
_mlx_server_model = None

AFM_BASE_URL_ENV = "CONTEXTUAL_AFM_BASE_URL"
DEFAULT_AFM_BASE_URL = "http://127.0.0.1:1976/v1"
AFM_MODEL_ID = "system"
AFM_MODEL_DISPLAY_NAME = "AFM3 Core Advanced"
AFM_SERVER_START_TIMEOUT_SECONDS = 15
_afm_server_process = None


@dataclass(frozen=True)
class ChatModel:
    """A model together with the local service that generates its responses."""

    backend: str
    model: str

    @property
    def backend_label(self):
        return {"litert": "LiteRT-LM", "mlx": "MLX (mlx_lm)", "afm": "Apple Foundation Models"}.get(self.backend, "Ollama")

    @property
    def display_name(self):
        if self.backend == "afm" and self.model == AFM_MODEL_ID:
            return AFM_MODEL_DISPLAY_NAME
        return self.model

    def __str__(self):
        return self.display_name


def litert_base_url():
    """Return the configured LiteRT-LM OpenAI-compatible API base URL."""
    return os.environ.get(LITERT_BASE_URL_ENV, DEFAULT_LITERT_BASE_URL).rstrip("/")


def mlx_base_url():
    """Return the configured MLX (mlx_lm.server) OpenAI-compatible API base URL."""
    return os.environ.get(MLX_BASE_URL_ENV, DEFAULT_MLX_BASE_URL).rstrip("/")


def _mlx_server_models():
    request = urllib.request.Request(f"{mlx_base_url()}/models")
    with urllib.request.urlopen(request, timeout=MLX_DISCOVERY_TIMEOUT_SECONDS) as response:
        payload = json.load(response)
    return [item["id"] for item in payload.get("data", []) if item.get("id")]


def _hf_hub_cache_dir():
    explicit = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if explicit:
        return explicit
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return os.path.join(hf_home, "hub")
    return os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")


def list_local_mlx_models():
    """Discover cached Hugging Face repos containing config.json and safetensors weights."""
    cache_dir = _hf_hub_cache_dir()
    if not os.path.isdir(cache_dir):
        return []
    models = []
    try:
        entries = sorted(os.listdir(cache_dir))
    except OSError:
        return []
    for entry in entries:
        if not entry.startswith("models--"):
            continue
        snapshots_dir = os.path.join(cache_dir, entry, "snapshots")
        if not os.path.isdir(snapshots_dir):
            continue
        try:
            snapshots = os.listdir(snapshots_dir)
        except OSError:
            continue
        has_weights = False
        for snap in snapshots:
            snap_path = os.path.join(snapshots_dir, snap)
            if not os.path.isdir(snap_path):
                continue
            try:
                files = os.listdir(snap_path)
            except OSError:
                continue
            if "config.json" in files and any(name.endswith(".safetensors") for name in files):
                has_weights = True
                break
        if has_weights:
            models.append(entry[len("models--"):].replace("--", "/"))
    return models


def list_mlx_models():
    """List models served by mlx_lm.server plus locally cached MLX safetensors models."""
    models = []
    seen = set()
    try:
        for model_id in _mlx_server_models():
            if model_id not in seen:
                models.append(model_id)
                seen.add(model_id)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        pass
    for model_id in list_local_mlx_models():
        if model_id not in seen:
            models.append(model_id)
            seen.add(model_id)
    return models


def _find_mlx_server_executable():
    executable = shutil.which("mlx_lm.server")
    if executable:
        return executable
    fallback = os.path.join(os.path.expanduser("~"), ".local", "bin", "mlx_lm.server")
    if os.path.isfile(fallback) and os.access(fallback, os.X_OK):
        return fallback
    return None


def _stop_mlx_server():
    """Stop only an mlx_lm.server process started by this Contextual process."""
    global _mlx_server_process, _mlx_server_model
    if _mlx_server_process is not None and _mlx_server_process.poll() is None:
        _mlx_server_process.terminate()
    _mlx_server_process = None
    _mlx_server_model = None


atexit.register(_stop_mlx_server)


def ensure_mlx_server(model_id):
    """Reuse or start mlx_lm.server in the background for the selected MLX model."""
    global _mlx_server_process, _mlx_server_model
    try:
        serving = _mlx_server_models()
        if model_id in serving:
            return
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        serving = None

    if mlx_base_url() != DEFAULT_MLX_BASE_URL:
        raise RuntimeError(
            f"MLX model '{model_id}' is not available at {mlx_base_url()}. "
            "Contextual only starts mlx_lm.server for its default local endpoint."
        )

    if _mlx_server_process is not None and _mlx_server_process.poll() is None and _mlx_server_model != model_id:
        _stop_mlx_server()
    elif serving is not None and _mlx_server_process is None:
        raise RuntimeError(
            f"A server is already responding at {mlx_base_url()} serving {serving}, not '{model_id}'."
        )

    if _mlx_server_process is None or _mlx_server_process.poll() is not None:
        executable = _find_mlx_server_executable()
        if not executable:
            raise RuntimeError(
                "The MLX server CLI ('mlx_lm.server') is not installed or not on PATH. "
                "Install it with: uv tool install mlx-lm"
            )
        try:
            _mlx_server_process = subprocess.Popen(
                [executable, "--model", model_id, "--host", "127.0.0.1", "--port", "8080"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            _mlx_server_model = model_id
        except OSError as exc:
            raise RuntimeError(f"Could not start 'mlx_lm.server': {exc}") from exc

    deadline = time.monotonic() + MLX_SERVER_START_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if _mlx_server_process.poll() is not None:
            _mlx_server_process = None
            _mlx_server_model = None
            raise RuntimeError(
                f"'mlx_lm.server' exited before '{model_id}' became available. "
                "Check that mlx-lm can load this model and any external model volume is mounted."
            )
        try:
            if model_id in _mlx_server_models():
                return
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            time.sleep(0.3)
            continue
        time.sleep(0.3)
    raise RuntimeError(f"Timed out waiting for 'mlx_lm.server' to load '{model_id}' at {mlx_base_url()}/models.")


def afm_base_url():
    """Return the Apple Foundation Models Chat Completions base URL."""
    return os.environ.get(AFM_BASE_URL_ENV, DEFAULT_AFM_BASE_URL).rstrip("/")


def _afm_server_models():
    request = urllib.request.Request(f"{afm_base_url()}/models")
    with urllib.request.urlopen(request, timeout=1) as response:
        payload = json.load(response)
    return [item["id"] for item in payload.get("data", []) if item.get("id")]


def ensure_afm_server():
    """Reuse or start Apple's local Foundation Models server on first use."""
    global _afm_server_process
    try:
        if AFM_MODEL_ID in _afm_server_models():
            return
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        pass

    if afm_base_url() != DEFAULT_AFM_BASE_URL:
        raise RuntimeError(
            f"Apple Foundation Models is not available at {afm_base_url()}. "
            "Contextual only starts fm serve for its default local endpoint."
        )
    if _afm_server_process is None or _afm_server_process.poll() is not None:
        fm_executable = shutil.which("fm")
        if not fm_executable:
            raise RuntimeError("The Apple Foundation Models CLI ('fm') is not installed or not on PATH.")
        try:
            _afm_server_process = subprocess.Popen(
                [fm_executable, "serve", "--host", "127.0.0.1", "--port", "1976"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            raise RuntimeError(f"Could not start 'fm serve': {exc}") from exc

    deadline = time.monotonic() + AFM_SERVER_START_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if _afm_server_process.poll() is not None:
            raise RuntimeError(
                "'fm serve' exited before its API became available. Check the Foundation Models CLI "
                "and macOS model availability."
            )
        try:
            if AFM_MODEL_ID in _afm_server_models():
                return
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            time.sleep(0.2)
            continue
        raise RuntimeError(
            f"A server is responding at {afm_base_url()}, but it does not advertise the '{AFM_MODEL_ID}' model."
        )
    raise RuntimeError(f"Timed out waiting for 'fm serve' at {afm_base_url()}/models.")


def _stop_afm_server():
    """Stop only an AFM server process started by this Contextual process."""
    if _afm_server_process is not None and _afm_server_process.poll() is None:
        _afm_server_process.terminate()


atexit.register(_stop_afm_server)


def _http_error_message(exc):
    """Extract a useful message from a local model server HTTP error."""
    try:
        body = exc.read().decode("utf-8", errors="replace").strip()
    except Exception:
        body = ""
    if body:
        try:
            parsed = json.loads(body)
            return parsed.get("error") or parsed.get("message") or body
        except json.JSONDecodeError:
            return body
    return str(exc)


def list_litert_models():
    """List models currently advertised by the LiteRT-LM server."""
    request = urllib.request.Request(f"{litert_base_url()}/models")
    with urllib.request.urlopen(request, timeout=LITERT_DISCOVERY_TIMEOUT_SECONDS) as response:
        payload = json.load(response)
    return [item["id"] for item in payload.get("data", []) if item.get("id")]


def supported_parameters(chat_model):
    """Return Contextual parameter names supported by the selected backend."""
    return BACKEND_PARAMETER_SUPPORT.get(chat_model.backend, frozenset())


def effective_parameters(chat_model, generation_parameters):
    """Return only parameters supported by the selected backend."""
    supported = supported_parameters(chat_model)
    return {name: value for name, value in generation_parameters.items() if name in supported}


def inactive_parameter_names(chat_model, generation_parameters):
    """Return stored parameters that the selected backend will not receive."""
    supported = supported_parameters(chat_model)
    return sorted(name for name in generation_parameters if name not in supported)

def context_window_size(chat_model, generation_parameters):
    """Resolve the active context budget, rather than a model's theoretical maximum."""
    if chat_model.backend == "litert":
        return LITERT_CONTEXT_WINDOW_TOKENS
    if chat_model.backend == "mlx":
        override = os.environ.get(MLX_CONTEXT_WINDOW_ENV)
        if override:
            try:
                return max(1, int(override))
            except ValueError:
                return None
        return None
    if chat_model.backend == "afm":
        # Apple's on-device system model has a shared 4,096-token budget.
        # https://developer.apple.com/documentation/technotes/tn3193-managing-the-on-device-foundation-model-s-context-window
        override = os.environ.get("CONTEXTUAL_AFM_CONTEXT_TOKENS")
        if override:
            try:
                return max(1, int(override))
            except ValueError:
                return None
        return 4096 if chat_model.model == "system" and afm_base_url() == DEFAULT_AFM_BASE_URL else None
    if generation_parameters.get("num_ctx", 0) > 0:
        return generation_parameters["num_ctx"]
    try:
        client = ollama.Client(timeout=2)
        running = client.ps()
        for model in running.get("models", []):
            if model.get("model") in (chat_model.model, chat_model.model + ":latest"):
                size = model.get("context_length")
                if isinstance(size, int) and size > 0:
                    return size
    except Exception:
        pass
    return None

def chat_status(chat_model, mode, last_status, context_size, context_used, input_tokens, output_tokens):
    capacity = f"{context_size:,}" if context_size else "unknown"
    remaining = "n/a"
    if context_size and context_used is not None:
        percent = max(0, min(100, 100 * (1 - context_used / context_size)))
        remaining = f"~{percent:.1f}%"
    return (f"{chat_model} · {mode} · {last_status} · "
            f"Context {capacity} · {remaining} left · In {input_tokens:,} / Out {output_tokens:,}")

def status_toolbar(status, width):
    """Lay out coloured fields across the available terminal width."""
    fields = []
    for index, value in enumerate(re.split(r" · | / (?=Out )", str(status).replace("\n", " · "))):
        kind = "model" if index == 0 else "muted"
        if value.startswith("Context "):
            kind = "context"
        elif value.endswith(" left"):
            kind = "remaining"
        elif value.startswith("In "):
            kind = "in"
        elif value.startswith("Out "):
            kind = "out"
        elif value.startswith("Response ") or value == "Ready":
            kind = "timing"
        fields.append((f"class:status-{kind}", value))
    fields.append(("class:status-muted", f"{ui_theme} · Esc+Enter"))
    width = max(1, width)
    if (any(style == "class:status-in" for style, _ in fields)
            and sum(get_cwidth(text) for _, text in fields) + 3 * (len(fields) - 1) > width):
        # Prioritize model and usage so normal-width windows need just one row.
        fields = [(style, text) for style, text in fields
                  if style not in ("class:status-muted", "class:status-timing")]
    rows, row, used = [], [], 0
    for style, value in fields:
        # Split oversized fields by display cells, including wide Unicode.
        parts, part, cells = [], "", 0
        for char in value:
            size = get_cwidth(char)
            if cells + size > width and part:
                parts.append(part)
                part, cells = "", 0
            part += char
            cells += size
        parts.append(part)
        for part in parts:
            size = get_cwidth(part)
            if row and used + 3 + size > width:
                rows.append(row)
                row, used = [], 0
            used += size + (3 if row else 0)
            row.append((style, part))
    if row:
        rows.append(row)
    fragments = []
    for index, row in enumerate(rows):
        if index:
            fragments.append(("", "\n"))
        spare = max(0, width - sum(get_cwidth(text) for _, text in row) - 3 * (len(row) - 1))
        gaps = max(1, len(row) - 1)
        for column, field in enumerate(row):
            if column:
                padding = spare // gaps + (1 if column <= spare % gaps else 0)
                fragments.append(("class:status-muted", " · " + " " * padding))
            fragments.append(field)
        if len(row) == 1:
            fragments.append(("", " " * spare))
    return fragments


def _truncate_message_content(content, limit):
    """Keep the instruction-bearing start and the latest part of an oversized message."""
    if len(content) <= limit:
        return content
    marker = "\n\n[Earlier content omitted to fit the LiteRT-LM context window]\n\n"
    if limit <= len(marker) + 40:
        return content[-limit:]
    head_size = min(1200, max(200, limit // 4))
    tail_size = limit - head_size - len(marker)
    return content[:head_size] + marker + content[-tail_size:]


def prepare_litert_messages(messages, generation_parameters):
    """Bound history for LiteRT-LM while preserving system instructions and the latest turn."""
    output_tokens = generation_parameters.get("num_predict", LITERT_DEFAULT_MAX_COMPLETION_TOKENS)
    input_tokens = max(512, LITERT_CONTEXT_WINDOW_TOKENS - int(output_tokens) - 256)
    character_budget = input_tokens * 4

    system_messages = [dict(message) for message in messages if message.get("role") == "system"]
    conversation = [dict(message) for message in messages if message.get("role") != "system"]
    prepared_system = []
    remaining = character_budget

    for message in system_messages:
        if remaining <= 0:
            break
        content = str(message.get("content", ""))
        limit = min(len(content), max(512, character_budget // 4), remaining)
        message["content"] = _truncate_message_content(content, limit)
        prepared_system.append(message)
        remaining -= len(message["content"])

    selected = []
    for message in reversed(conversation):
        content = str(message.get("content", ""))
        if len(content) <= remaining:
            selected.append(message)
            remaining -= len(content)
            continue
        if not selected and remaining > 0:
            message["content"] = _truncate_message_content(content, remaining)
            selected.append(message)
        break

    selected.reverse()
    while selected and selected[0].get("role") == "assistant":
        selected.pop(0)

    prepared = prepared_system + selected
    if len(prepared) < len(messages) or any(
        prepared_message.get("content") != original.get("content")
        for prepared_message, original in zip(prepared, messages)
    ):
        console.print(interface_section(
            "Older conversation content was trimmed to fit LiteRT-LM's context window.",
            title="[yellow]Context Window[/yellow]",
            border_style="yellow",
            expand=False,
        ))
    return prepared


def litert_request_body(chat_model, messages, generation_parameters, thinking_enabled, stream):
    """Translate Contextual generation settings to LiteRT-LM's chat API."""
    settings = effective_parameters(chat_model, generation_parameters)
    body = {
        "model": chat_model.model,
        "messages": prepare_litert_messages(messages, settings),
        "stream": stream,
        "reasoning_effort": "high" if thinking_enabled else "none",
        "max_completion_tokens": settings.get("num_predict", LITERT_DEFAULT_MAX_COMPLETION_TOKENS),
    }
    for name in ("seed", "top_k", "top_p", "temperature"):
        if name in settings:
            body[name] = settings[name]
    if stream:
        body["stream_options"] = {"include_usage": True}
    return body


def litert_chat_stream(chat_model, messages, generation_parameters, thinking_enabled):
    """Yield LiteRT-LM chat events in the shape used by Contextual's UI."""
    body = litert_request_body(chat_model, messages, generation_parameters, thinking_enabled, stream=True)
    request = urllib.request.Request(
        f"{litert_base_url()}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    usage = {}
    content_emitted = False
    reserved_token_scan = ""
    try:
        with urllib.request.urlopen(request, timeout=LITERT_INFERENCE_TIMEOUT_SECONDS) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data or data == "[DONE]":
                    continue
                event = json.loads(data)
                if event.get("error"):
                    raise RuntimeError(str(event["error"]))
                if event.get("usage"):
                    usage = event["usage"]
                for choice in event.get("choices", []):
                    content = choice.get("delta", {}).get("content", "") or ""
                    if content:
                        reserved_token_scan = (reserved_token_scan + content)[-256:]
                        if LITERT_RESERVED_OUTPUT_PATTERN.search(reserved_token_scan):
                            raise RuntimeError(
                                "LiteRT-LM emitted reserved Gemma control tokens, which indicates "
                                "corrupted backend inference. Restart LiteRT-LM; on a Metal GPU, "
                                "configure activation_data_type as fp32 for this model."
                            )
                        content_emitted = True
                        yield {"message": {"content": content, "thinking": ""}, "done": False}
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"LiteRT-LM request failed: {_http_error_message(exc)}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Cannot reach LiteRT-LM at {litert_base_url()}: {exc.reason}") from exc

    reasoning_tokens = usage.get("completion_tokens_details", {}).get("reasoning_tokens", 0)
    if thinking_enabled and not content_emitted and reasoning_tokens:
        raise RuntimeError(
            "LiteRT-LM used the available output tokens for reasoning without producing a final answer. "
            "Increase num_predict or use /set nothink."
        )

    yield {
        "message": {"content": "", "thinking": ""},
        "done": True,
        "prompt_eval_count": usage.get("prompt_tokens", 0),
        "eval_count": usage.get("completion_tokens", 0),
        "usage_available": "prompt_tokens" in usage and "completion_tokens" in usage,
        "reasoning_tokens": reasoning_tokens,
    }


def afm_request_body(chat_model, messages, generation_parameters, stream):
    """Build a conservative OpenAI-compatible request for Apple's local endpoint."""
    settings = effective_parameters(chat_model, generation_parameters)
    body = {
        "model": chat_model.model,
        "messages": messages,
        "stream": stream,
    }
    if stream:
        body["stream_options"] = {"include_usage": True}
    if "num_predict" in settings:
        body["max_tokens"] = settings["num_predict"]
    if "temperature" in settings:
        body["temperature"] = settings["temperature"]
    return body


def afm_chat_stream(chat_model, messages, generation_parameters):
    """Yield Apple Foundation Models stream events in Contextual's UI format."""
    ensure_afm_server()
    body = afm_request_body(chat_model, messages, generation_parameters, stream=True)
    request = urllib.request.Request(
        f"{afm_base_url()}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    usage = {}
    try:
        with urllib.request.urlopen(request, timeout=LITERT_INFERENCE_TIMEOUT_SECONDS) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data or data == "[DONE]":
                    continue
                event = json.loads(data)
                if event.get("error"):
                    raise RuntimeError(str(event["error"]))
                if event.get("usage"):
                    usage = event["usage"]
                for choice in event.get("choices", []):
                    content = choice.get("delta", {}).get("content", "") or ""
                    if content:
                        yield {"message": {"content": content, "thinking": ""}, "done": False}
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Apple Foundation Models request failed: {_http_error_message(exc)}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Cannot reach Apple Foundation Models at {afm_base_url()}: {exc.reason}") from exc

    yield {
        "message": {"content": "", "thinking": ""},
        "done": True,
        "prompt_eval_count": usage.get("prompt_tokens", 0),
        "eval_count": usage.get("completion_tokens", 0),
        "usage_available": "prompt_tokens" in usage and "completion_tokens" in usage,
        "reasoning_tokens": 0,
    }


def mlx_request_body(chat_model, messages, generation_parameters, thinking_enabled, stream):
    """Translate Contextual generation settings to mlx_lm.server's chat API."""
    settings = effective_parameters(chat_model, generation_parameters)
    body = {
        "model": chat_model.model,
        "messages": messages,
        "stream": stream,
        "max_tokens": settings.get("num_predict", MLX_DEFAULT_MAX_COMPLETION_TOKENS),
        "chat_template_kwargs": {"enable_thinking": bool(thinking_enabled)},
    }
    for name in ("seed", "top_k", "top_p", "min_p", "temperature", "stop"):
        if name in settings:
            body[name] = settings[name]
    if "repeat_penalty" in settings:
        body["repetition_penalty"] = settings["repeat_penalty"]
    if stream:
        body["stream_options"] = {"include_usage": True}
    return body


def mlx_chat_stream(chat_model, messages, generation_parameters, thinking_enabled=False):
    """Yield MLX (mlx_lm.server) stream events in Contextual's UI format."""
    ensure_mlx_server(chat_model.model)
    body = mlx_request_body(chat_model, messages, generation_parameters, thinking_enabled, stream=True)
    request = urllib.request.Request(
        f"{mlx_base_url()}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    usage = {}
    try:
        with urllib.request.urlopen(request, timeout=LITERT_INFERENCE_TIMEOUT_SECONDS) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data or data == "[DONE]":
                    continue
                event = json.loads(data)
                if event.get("error"):
                    raise RuntimeError(str(event["error"]))
                if event.get("usage"):
                    usage = event["usage"]
                for choice in event.get("choices", []):
                    delta = choice.get("delta", {})
                    content = delta.get("content", "") or ""
                    reasoning = delta.get("reasoning", "") or ""
                    if content or reasoning:
                        yield {"message": {"content": content, "thinking": reasoning}, "done": False}
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"MLX (mlx_lm) request failed: {_http_error_message(exc)}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Cannot reach MLX (mlx_lm) at {mlx_base_url()}: {exc.reason}") from exc

    yield {
        "message": {"content": "", "thinking": ""},
        "done": True,
        "prompt_eval_count": usage.get("prompt_tokens", 0),
        "eval_count": usage.get("completion_tokens", 0),
        "usage_available": "prompt_tokens" in usage and "completion_tokens" in usage,
        "reasoning_tokens": 0,
    }


def stream_chat(chat_model, messages, generation_parameters, thinking_enabled=False):
    """Stream chat through the backend selected with the model."""
    if chat_model.backend == "litert":
        return litert_chat_stream(chat_model, messages, generation_parameters, thinking_enabled)
    if chat_model.backend == "mlx":
        return mlx_chat_stream(chat_model, messages, generation_parameters, thinking_enabled)
    if chat_model.backend == "afm":
        return afm_chat_stream(chat_model, messages, generation_parameters)
    return ollama.chat(
        model=chat_model.model,
        messages=messages,
        options=effective_parameters(chat_model, generation_parameters),
        stream=True,
        think=thinking_enabled,
        keep_alive=MODEL_KEEP_ALIVE,
    )


def chat_once(chat_model, messages, generation_parameters, thinking_enabled=False):
    """Generate one non-streaming response through the selected backend."""
    if chat_model.backend == "ollama":
        return ollama.chat(
            model=chat_model.model,
            messages=messages,
            options=effective_parameters(chat_model, generation_parameters),
            think=thinking_enabled,
            keep_alive=MODEL_KEEP_ALIVE,
        )

    if chat_model.backend == "mlx":
        ensure_mlx_server(chat_model.model)
        body = mlx_request_body(chat_model, messages, generation_parameters, thinking_enabled, stream=False)
        request = urllib.request.Request(
            f"{mlx_base_url()}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=LITERT_INFERENCE_TIMEOUT_SECONDS) as response:
                payload = json.load(response)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"MLX (mlx_lm) request failed: {_http_error_message(exc)}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Cannot reach MLX (mlx_lm) at {mlx_base_url()}: {exc.reason}") from exc
        message = payload.get("choices", [{}])[0].get("message", {})
        content = message.get("content") or ""
        reasoning = message.get("reasoning") or ""
        usage = payload.get("usage", {})
        return {
            "message": {"role": "assistant", "content": content, "thinking": reasoning},
            "prompt_eval_count": usage.get("prompt_tokens", 0),
            "eval_count": usage.get("completion_tokens", 0),
        }

    if chat_model.backend == "afm":
        ensure_afm_server()
        body = afm_request_body(chat_model, messages, generation_parameters, stream=False)
        request = urllib.request.Request(
            f"{afm_base_url()}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=LITERT_INFERENCE_TIMEOUT_SECONDS) as response:
                payload = json.load(response)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Apple Foundation Models request failed: {_http_error_message(exc)}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Cannot reach Apple Foundation Models at {afm_base_url()}: {exc.reason}") from exc
        content = payload.get("choices", [{}])[0].get("message", {}).get("content") or ""
        usage = payload.get("usage", {})
        return {
            "message": {"role": "assistant", "content": content},
            "prompt_eval_count": usage.get("prompt_tokens", 0),
            "eval_count": usage.get("completion_tokens", 0),
        }

    body = litert_request_body(chat_model, messages, generation_parameters, thinking_enabled, stream=False)
    request = urllib.request.Request(
        f"{litert_base_url()}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=LITERT_INFERENCE_TIMEOUT_SECONDS) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"LiteRT-LM request failed: {_http_error_message(exc)}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Cannot reach LiteRT-LM at {litert_base_url()}: {exc.reason}") from exc

    content = payload.get("choices", [{}])[0].get("message", {}).get("content") or ""
    usage = payload.get("usage", {})
    reasoning_tokens = usage.get("completion_tokens_details", {}).get("reasoning_tokens", 0)
    if thinking_enabled and not content and reasoning_tokens:
        raise RuntimeError(
            "LiteRT-LM used the available output tokens for reasoning without producing a final answer. "
            "Increase num_predict or use /set nothink."
        )
    return {
        "message": {"role": "assistant", "content": content},
        "prompt_eval_count": usage.get("prompt_tokens", 0),
        "eval_count": usage.get("completion_tokens", 0),
    }
  
# Create the prompt session lazily so non-interactive commands stay quiet.
session = None
UI_THEMES = {
    "dark": {"input_bg": "#4e4e4e", "input_fg": "#d0d0d0", "accent": "#85add4", "status": "#d7af5f", "status_bg": "#3a3a3a", "muted": "#b2b2b2", "error": "#d68787", "secondary": "#87afaf", "background": "#000000", "section_bg": "#262626", "selector_bg": "#303030"},
    "light": {"input_bg": "#e4e4dc", "input_fg": "#303030", "accent": "#365f87", "status": "#805f00", "status_bg": "#f4f4ed", "muted": "#66665e", "error": "#a34242", "secondary": "#3e6868", "background": "#f4f4ed", "section_bg": "#e4e4dc", "selector_bg": "#d6d6ce"},
}
ui_theme = "dark"
rich_theme_applied = False

def set_ui_theme(command):
    """Handle appearance commands without changing the host terminal profile."""
    global ui_theme
    name = command.strip().lower().removeprefix("/")
    if name not in UI_THEMES or command.strip().lower() not in ("/dark", "/light"):
        return False
    ui_theme = name
    apply_rich_theme()
    if terminal_background_active:
        set_terminal_background()
    return True

def apply_rich_theme():
    """Use the selected palette for Rich panels, prompts, and messages."""
    global rich_theme_applied
    colors = UI_THEMES[ui_theme]
    palette = {
        "white": colors["input_fg"], "grey50": colors["muted"],
        "grey70": colors["muted"], "green": colors["accent"],
        "bright_green": colors["accent"], "blue": colors["accent"],
        "bright_blue": colors["accent"], "cyan": colors["secondary"],
        "bright_cyan": colors["secondary"], "yellow": colors["status"],
        "bright_yellow": colors["status"], "magenta": colors["secondary"],
        "light_purple": colors["secondary"], "purple": colors["secondary"],
        "bright_magenta": colors["secondary"], "red": colors["error"],
        "bright_red": colors["error"],
    }
    styles = dict(palette)
    for name, color in palette.items():
        styles[f"bold {name}"] = f"bold {color}"
        styles[f"italic {name}"] = f"italic {color}"
    styles.update({"prompt": colors["accent"], "prompt.choices": colors["muted"],
                   "prompt.default": colors["status"],
                   "markdown.text": colors["input_fg"],
                   "markdown.paragraph": colors["input_fg"],
                   "markdown.h1": f"bold underline {colors['accent']}",
                   "markdown.h2": f"bold {colors['accent']}",
                   "markdown.h3": f"bold {colors['secondary']}",
                   "markdown.h4": f"italic {colors['secondary']}",
                   "markdown.block_quote": colors["secondary"],
                   "markdown.link": colors["accent"],
                   "markdown.link_url": f"underline {colors['accent']}",
                   "markdown.table.border": colors["secondary"],
                   "markdown.table.header": f"bold {colors['accent']}",
                   "markdown.list": colors["secondary"],
                   "markdown.item.number": colors["secondary"],
                   "markdown.kbd": f"bold {colors['status']}",
                   "markdown.code": f"{colors['secondary']} on {colors['section_bg']}",
                   "markdown.code_block": f"{colors['input_fg']} on {colors['section_bg']}"})
    if rich_theme_applied:
        console.pop_theme()
    console.push_theme(Theme(styles))
    rich_theme_applied = True
    # Let the terminal background show through instead of stamping coloured
    # rectangles into scrollback for every response line.
    console.style = colors["input_fg"]

def themed_markdown(content):
    return Markdown(content, style=UI_THEMES[ui_theme]["input_fg"],
                    code_theme="friendly" if ui_theme == "light" else "monokai")

def response_view(model, answer, thinking=""):
    colors = UI_THEMES[ui_theme]
    items = [Text(str(model), style=f"bold {colors['accent']}")]
    if thinking:
        items.extend([Text("Thinking...", style=f"italic {colors['secondary']}"),
                      Text(thinking, style=colors["secondary"]), Text("")])
    items.append(themed_markdown(answer))
    return Group(*items)

def redraw_conversation(transcript):
    """Re-render the active conversation from content using the new palette."""
    console.clear()
    for turn in transcript:
        console.print(interface_section(Text(turn["prompt"]), shade="input_bg"))
        if "answer" in turn:
            console.print(response_view(turn["model"], turn["answer"], turn.get("thinking", "")))

def interface_section(content, title=None, style=None, border_style=None,
                      expand=True, shade="section_bg", **kwargs):
    """Separate interface sections with full-width colour rather than borders."""
    colors = UI_THEMES[ui_theme]
    items = []
    if title:
        heading = Text.from_markup(title, style=f"bold {colors['accent']}") if isinstance(title, str) else title
        items.extend([heading, Text("")])
    items.append(Text.from_markup(content) if isinstance(content, str) else content)
    return Padding(Group(*items), (1, 2),
                   style=console.get_style(f"{colors['input_fg']} on {colors[shade]}") + console.get_style(style or "none"), expand=True)

terminal_background_active = False

def set_terminal_background():
    """Set the running terminal background; restore its profile colour on exit."""
    global terminal_background_active
    if sys.stdout.isatty():
        colors = UI_THEMES[ui_theme]
        sys.stdout.write(f"\033]10;{colors['input_fg']}\007\033]11;{colors['background']}\007")
        sys.stdout.flush()
        terminal_background_active = True

def restore_terminal_background():
    if terminal_background_active:
        sys.stdout.write("\033]110\007\033]111\007")
        sys.stdout.flush()

atexit.register(restore_terminal_background)

def prompt_theme_style():
    colors = UI_THEMES[ui_theme]
    return PromptStyle.from_dict({
        "input-area": f"{colors['input_fg']} bg:{colors['input_bg']}",
        "prompt": f"bold {colors['accent']} bg:{colors['input_bg']}",
        "placeholder": f"{colors['input_fg']} bg:{colors['input_bg']}",
        "bottom-toolbar": f"noreverse {colors['status']} bg:{colors['status_bg']}",
        "bottom-toolbar.text": f"noreverse {colors['status']} bg:{colors['status_bg']}",
        "status-model": f"bold {colors['accent']}",
        "status-context": colors["secondary"],
        "status-remaining": colors["status"],
        "status-timing": colors["input_fg"],
        "status-muted": colors["muted"],
        "status-in": "bold #87af87" if ui_theme == "dark" else "bold #426642",
        "status-out": f"bold {colors['error']}",
    })
  
# Setup key bindings for multiline input  
bindings = KeyBindings()  
  
@bindings.add('c-d')  
def _(event):  
    " Exit when `c-d` is pressed. "  
    event.app.exit()  
  
# Custom condition to check if the current line is empty.  
submit_on_empty_line = Condition(lambda: get_app().current_buffer.document.current_line == '')  
  
@bindings.add('enter', filter=submit_on_empty_line)  
def _(event):  
    """  
    Submit input when Enter is pressed on an empty line.  
    """  
    event.current_buffer.validate_and_handle()  
  
@bindings.add('escape', 'enter')  
def _(event):  
    """  
    Submit input on Option+Enter.  
    """  
    event.current_buffer.validate_and_handle()  
  
# Ensure stdout and stderr are configured for UTF-8  
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')  
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')  
  
console = Console()  
apply_rich_theme()
DEFAULT_FIGLET_FONT = "4max"
FIGLET_FONT_ENV = "CONTEXTUAL_FIGLET_FONT"
# Keep live streaming smooth without redrawing the terminal on every model chunk.
STREAM_RENDER_INTERVAL_SECONDS = 0.25

class StreamingPreview:
    """Keep redraws inside the viewport so they cannot enter scrollback."""
    def __init__(self, renderable):
        self.renderable = renderable

    def __rich_console__(self, console, options):
        # Leave room for cursor movement and the final Live cleanup.
        height = max(1, options.size.height - 2)
        lines = console.render_lines(self.renderable, options.update(height=None), pad=False)
        if len(lines) > height:
            notice = Text("… streaming preview; full response appears when complete", style="grey70")
            if height > 1:
                lines = console.render_lines(notice, options.update(height=1), pad=False)[:1] + lines[-(height - 1):]
            else:
                lines = lines[-1:]
        for index, line in enumerate(lines):
            if index:
                yield Segment.line()
            yield from line

@contextmanager
def streaming_display():
    """Erase the temporary preview, including on interruption or backend errors."""
    with Live(console=console, auto_refresh=False, vertical_overflow="crop", transient=True) as live:
        try:
            yield live
        finally:
            # Rich switches to visible overflow in stop(); clear before that.
            live.update(Text(""), refresh=True)

MODEL_KEEP_ALIVE = "30m"
PRELOAD_CHAT_MODEL_ENV = "CONTEXTUAL_PRELOAD_CHAT_MODEL"
HF_MODEL_PREFIX = "hf.co/"
LITERT_BASE_URL_ENV = "CONTEXTUAL_LITERT_BASE_URL"
DEFAULT_LITERT_BASE_URL = "http://127.0.0.1:9379/v1"
LITERT_DISCOVERY_TIMEOUT_SECONDS = 2
LITERT_INFERENCE_TIMEOUT_SECONDS = 600
LITERT_CONTEXT_WINDOW_TOKENS = int(os.environ.get("CONTEXTUAL_LITERT_CONTEXT_TOKENS", "8192"))
LITERT_DEFAULT_MAX_COMPLETION_TOKENS = int(os.environ.get("CONTEXTUAL_LITERT_MAX_COMPLETION_TOKENS", "1024"))
LITERT_RESERVED_OUTPUT_PATTERN = re.compile(r"(?:\[multimodal\]|<unused\d+>|<mask>)", re.IGNORECASE)
  
  
def resolve_figlet_font(font_name):
    """Return a pyfiglet font name, matching case-insensitively when needed."""
    fallback_font = DEFAULT_FIGLET_FONT
    try:
        fonts = pyfiglet.FigletFont.getFonts()
    except Exception:
        return fallback_font

    requested_font = (font_name or fallback_font).strip()
    if requested_font in fonts:
        return requested_font

    font_lookup = {font.lower(): font for font in fonts}
    return font_lookup.get(requested_font.lower(), fallback_font if fallback_font in fonts else "standard")


def print_banner(figlet_font=DEFAULT_FIGLET_FONT):
    """Print a responsive banner in the selected interface palette."""
    console.print("\n\n")  
    width = console.width  
    if width < 80:  # Threshold for when to switch to a simpler banner  
        console.print(interface_section(Align.center("Contextual"), style="bold green"))
    else:  
        resolved_font = resolve_figlet_font(figlet_font)
        try:
            banner_text = pyfiglet.figlet_format("Contextual", font=resolved_font, width=int(width * 0.9))
        except pyfiglet.FontNotFound:
            banner_text = pyfiglet.figlet_format("Contextual", font="standard", width=int(width * 0.9))
        lines = banner_text.split('\n')  
        for line in lines:
            console.print(Align.center(Text(line, style=f"bold {UI_THEMES[ui_theme]['accent']}")))
      
    console.print()  
    console.print(Align.center(Text("©2026 Stafford Lumsden v. 8.0.1 [MLX] (20 December 2026)", style="white")), highlight=False)
    console.print("\n\n")  
    console.print(interface_section(Align.center("Contextual: a feature rich CLI for local chat, RAG, and data prep using local LLMs (.GGUF) served by Ollama, LiteRT-LM, Apple Foundation Models, as well as MLX Safetensors."), style="bold white", border_style="white"))
  
def print_help(chat_model=None):
    """Prints a responsive, color-coded help message with available commands."""  
    table = Table.grid(expand=True, padding=(0, 2))  
    table.add_column(width=min(34, max(12, (console.width - 8) // 2)))  # Command column
    table.add_column()          # Description column  
  
    # Helper to add a section  
    def add_section(title, color, commands):  
        table.add_row(Text(title, style=f"bold {color}"), "")  
        for command, description in commands:  
            table.add_row(Text(command, style="white"), Text(description, style="white"))  
        table.add_row() # Spacer  
  
    # General Section  
    add_section("General", "green", [  
        ("/help", "Display this help message"),  
        ("/stats", "Display session statistics"),  
        ("/save", "Save the current conversation to a file"),  
        ("/new", "Start a new chat session"),  
        ("/light or /dark", "Change Contextual's input and label colours"),
    ])  
  
    # Model Section  
    add_section("Model", "grey50", [  
        ("/switch", "Switch to a different chat model"),  
        ("/prompt", "Set a custom system prompt for the session"),  
        ("/set think", "Enable thinking mode for supported models"),  
        ("/set nothink", "Disable thinking mode"),  
        ("/set verbose", "Toggle response analytics"),
    ])  
  
    # File Section  
    add_section("File", "cyan", [  
        ("/file", "Switch to a different document for chat"),  
        ("/csv", "Clean and load a CSV file for chat"),  
        ("/chunks N", "Set the number of document chunks to retrieve"),  
    ])  
  
    # Decoding & Runtime Section  
    table.add_row(Text("Decoding & Runtime", style="bold yellow"), "")  
    backend_name = chat_model.backend_label if chat_model else "selected backend"
    table.add_row(Text("/set parameter <name> <value>", style="white"), Text(f"Set a parameter supported by {backend_name}", style="white"))
    parameter_names = supported_parameters(chat_model) if chat_model else VALID_GENERATION_PARAMETERS
    for name in VALID_GENERATION_PARAMETERS:
        if name in parameter_names:
            type_name = "string" if VALID_GENERATION_PARAMETERS[name] == list else VALID_GENERATION_PARAMETERS[name].__name__
            table.add_row(Text(f"  {name} <{type_name}>", style="white"), Text(PARAMETER_DESCRIPTIONS[name], style="white"))
    table.add_row() # Spacer  
  
    # Presets Section  
    add_section("Presets", "light_purple", [  
        ("/set cold", "Apply the 'accuracy-cold' parameter preset"),  
        ("/set balanced", "Apply the 'balanced' parameter preset"),  
        ("/set warm", "Apply the 'creative-warm' parameter preset"),  
    ])  
  
    # Input Section  
    add_section("Input", "magenta", [  
        ("Use [Esc] + [Enter]", "Submit a multi-line prompt or a slash command"),  
        ("Use [Ctrl] + [C]", "Interrupt the bot while it is thinking"),  
    ])  
  
    # Exit Section  
    add_section("Exit", "red", [  
        ("/exit or /quit", "Exit the application"),  
    ])  
  
    console.print(interface_section(table, title="[bold]Help Menu[/bold]", border_style="white", expand=True))
  
def print_stats(start_time, model, file_name, turns, input_tokens, output_tokens, generation_parameters, is_document_chat):
    """Prints the session statistics and model parameters side-by-side."""  
    session_time = time.time() - start_time  
    mode = "Document Chat" if is_document_chat else "General Chat"  
    stats_text = f"""  
    Date: {datetime.now().strftime('%Y-%m-%d')}  
    Time: {datetime.now().strftime('%H:%M:%S')}  
    Session Time: {session_time:.2f} seconds  
    Mode: {mode}  
    Model: {model}  
    Backend: {model.backend_label}
    File: {file_name if file_name else 'N/A'}  
    Turns: {turns}  
    Input Tokens: {input_tokens}  
    Output Tokens: {output_tokens}  
    """  
      
    active_parameters = effective_parameters(model, generation_parameters)
    params_text = "\n".join([f"{key}: {value}" for key, value in active_parameters.items()])
    if not params_text:  
        params_text = "No parameters set."  
    inactive = inactive_parameter_names(model, generation_parameters)
    if inactive:
        params_text += f"\n\nInactive for {model.backend_label}: {', '.join(inactive)}"
  
    stats_panel = interface_section(stats_text, title="[bold green]Session Statistics[/bold green]", border_style="white", style="white")
    params_panel = interface_section(params_text, title="[bold yellow]Model Parameters[/bold yellow]", border_style="yellow", style="yellow")
  
    console.print(Columns([stats_panel, params_panel]))  
  

def read_file_content(file_path):  
    """Reads content from various file types."""  
    file_path = file_path.strip().strip('"\''"")  
    if not os.path.exists(file_path):  
        raise FileNotFoundError(f"No such file or directory: '{file_path}'")  
  
    ext = os.path.splitext(file_path)[1].lower()  
    if ext == '.csv':  
        return pd.read_csv(file_path).to_string()  
    elif ext == '.xlsx':  
        return pd.read_excel(file_path).to_string()  
    elif ext in ['.txt', '.md']:  
        with open(file_path, 'r', encoding='utf-8') as f:  
            return f.read()  
    elif ext == '.docx':  
        doc = docx.Document(file_path)  
        return "\n".join([para.text for para in doc.paragraphs])  
    elif ext == '.pdf':  
        # EDIT: make PDF extraction robust to None returns
        reader = PdfReader(file_path)  
        texts = []  
        for page in reader.pages:  
            t = page.extract_text() or ""  
            texts.append(t)  
        return "\n".join(texts)  
    else:  
        raise ValueError("Unsupported file type. Please use .csv, .xlsx, .txt, .md, .docx, or .pdf.")  

# EDIT: use Chonkie's recursive chunker with overlap for better RAG boundaries.
def chunk_text(txt, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    if RecursiveChunker and OverlapRefinery:
        chunker = RecursiveChunker(tokenizer="character", chunk_size=size)
        chunks = chunker(txt)
        if chunks and len(chunks) > 1 and overlap > 0:
            refinery = OverlapRefinery(
                tokenizer="character",
                context_size=overlap,
                mode="recursive",
                method="prefix",
                merge=True,
                inplace=False,
            )
            chunks = refinery.refine(chunks)
        return [chunk.text for chunk in chunks if chunk.text.strip()]

    out, i = [], 0
    n = len(txt)
    while i < n:
        out.append(txt[i:i+size])
        i += max(1, size - overlap)
    return [c for c in out if c.strip()]

def select_embedding_model(is_interactive):  
    """Lists available embedding models and prompts the user to select one."""  
    try:  
        models_info = ollama.list()  
        # EDIT: detect both "embed" and "embedding" substrings
        available_models = [model['model'] for model in models_info['models'] 
                            if any(s in model['model'].lower() for s in ('embed', 'embedding'))]  
        if not available_models:  
            console.print(interface_section("[bold red]No embedding models found. Please install one (e.g., 'ollama pull nomic-embed-text').[/bold red]"))
            return None  
  
        if is_interactive:  
            default_model = "nomic-embed-text"  
            if default_model in available_models:  
                available_models.insert(0, available_models.pop(available_models.index(default_model)))  
              
            model_list = "\n".join(f"[yellow]{i + 1}[/yellow]: {model_name}" for i, model_name in enumerate(available_models))  
            console.print(interface_section(model_list, title="[bold green]Select an Embedding Model[/bold green]", shade="input_bg"))
            choice = IntPrompt.ask("Select a model", choices=[str(i+1) for i in range(len(available_models))], default=1)  
            return available_models[choice - 1]  
        else:  
            return "nomic-embed-text"  
  
    except Exception as e:  
        console.print(interface_section(f"[bold red]Error fetching embedding models: {e}[/bold red]"))
        return None  
  
def is_huggingface_model_ref(model_name):
    return bool(model_name and model_name.startswith(HF_MODEL_PREFIX))


def normalize_huggingface_model_entry(raw_value):
    """Return a bare hf.co model reference from a pasted Ollama command or model ref."""
    value = (raw_value or "").strip().strip("`")
    if not value:
        return None, "No model reference entered."

    value = re.sub(r"\s*/\s*", "/", value)
    value = re.sub(r"\s*:\s*", ":", value)
    value = re.sub(r"\s+", " ", value).strip()

    try:
        tokens = shlex.split(value)
    except ValueError as exc:
        return None, f"Could not parse that command: {exc}"

    candidates = []
    for token in tokens:
        candidate = token.strip().strip("`'\",")
        if candidate.startswith("https://huggingface.co/"):
            candidate = HF_MODEL_PREFIX + candidate[len("https://huggingface.co/"):]
        elif candidate.startswith("http://huggingface.co/"):
            candidate = HF_MODEL_PREFIX + candidate[len("http://huggingface.co/"):]
        elif candidate.startswith("huggingface.co/"):
            candidate = HF_MODEL_PREFIX + candidate[len("huggingface.co/"):]

        candidate = re.split(r"/(?:tree|blob|resolve)/", candidate, maxsplit=1)[0]
        if candidate.startswith(HF_MODEL_PREFIX):
            candidates.append(candidate)
        elif "/" in candidate and not candidate.startswith("-") and candidate not in {"ollama", "run"}:
            candidates.append(f"{HF_MODEL_PREFIX}{candidate}")

    model_ref = candidates[0] if candidates else value
    model_ref = model_ref.strip().strip("`")

    if not model_ref.startswith(HF_MODEL_PREFIX):
        return None, f"Model must start with {HF_MODEL_PREFIX}, or use owner/repository:quantization."
    if any(char.isspace() for char in model_ref):
        return None, "Model reference cannot contain spaces."

    model_path = model_ref[len(HF_MODEL_PREFIX):]
    if "/" not in model_path:
        return None, "Use hf.co/{username}/{repository}:{quantization}."
    if ":" not in model_path.rsplit("/", 1)[-1]:
        return None, "Include the quantization tag after the repository, for example :Q4_K_M. Copy the Ollama command from Hugging Face if unsure."

    prefix, quantization = model_ref.rsplit(":", 1)
    model_ref = f"{prefix}:{quantization.upper()}"

    return model_ref, None


def clean_ollama_progress_text(value):
    """Strip terminal control codes from streamed Ollama CLI progress."""
    value = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", value or "")
    return value.replace("\r", "").strip()


def extract_progress_percent(value):
    matches = re.findall(r"(\d{1,3})\s*%", value or "")
    for match in reversed(matches):
        percent = int(match)
        if 0 <= percent <= 100:
            return percent
    return None


def render_pull_progress(model_ref, status, percent, recent_lines):
    progress_text = "Progress: waiting for Ollama..."
    if percent is not None:
        progress_text = f"Progress: {percent}%"

    lines = [
        Text(model_ref, style="bold green"),
        Align.center(Spinner("dots", text=Text("Pulling Hugging Face model with Ollama...", style="yellow"))),
        Text(progress_text, style="bold cyan"),
    ]
    if status:
        lines.append(Text(status, style="white"))
    if recent_lines:
        lines.append(Text("\n".join(recent_lines[-5:]), style="grey70"))
    lines.append(Text("This can take a while on first use", style="yellow"))
    return interface_section(Group(*lines))


def ensure_huggingface_model_available(model_ref):
    """Pull a Hugging Face model through Ollama before using it via the API."""
    output_lines = []
    status = "Starting ollama pull..."
    percent = None
    try:
        with Live(console=console, auto_refresh=False, vertical_overflow="visible") as live:
            live.update(render_pull_progress(model_ref, status, percent, output_lines), refresh=True)
            process = subprocess.Popen(
                ["ollama", "pull", model_ref],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=0,
            )
            current_line = []
            while True:
                char = process.stdout.read(1) if process.stdout else ""
                if char == "" and process.poll() is not None:
                    if current_line:
                        line = clean_ollama_progress_text("".join(current_line))
                        if line:
                            status = line
                            output_lines.append(line)
                            percent = extract_progress_percent(line) if extract_progress_percent(line) is not None else percent
                    break

                if char in {"\n", "\r"}:
                    line = clean_ollama_progress_text("".join(current_line))
                    current_line = []
                    if line:
                        status = line
                        output_lines.append(line)
                        line_percent = extract_progress_percent(line)
                        if line_percent is not None:
                            percent = line_percent
                        live.update(render_pull_progress(model_ref, status, percent, output_lines), refresh=True)
                    continue

                if char:
                    current_line.append(char)

            returncode = process.wait()
            live.update(render_pull_progress(model_ref, status, percent, output_lines), refresh=True)
    except FileNotFoundError:
        console.print(interface_section("[bold red]Ollama CLI not found. Install Ollama or add it to PATH.[/bold red]"))
        return False
    except Exception as exc:
        console.print(interface_section(f"[bold red]Could not prepare Hugging Face model: {exc}[/bold red]"))
        return False

    if returncode == 0:
        console.print(interface_section(f"Hugging Face model ready: [bold]{model_ref}[/bold]", title="[green]Model Ready[/green]", expand=False))
        return True

    output = "\n".join(output_lines).strip()
    if len(output) > 1200:
        output = output[-1200:]
    console.print(interface_section(
        f"[bold red]Ollama could not pull this Hugging Face model.[/bold red]\n\n{output}\n\n"
        f"Try the exact command from Hugging Face, for example:\n"
        f"ollama run {model_ref}",
        title="[bold red]Hugging Face Model Error[/bold red]",
        border_style="red",
    ))
    return False


def select_huggingface_chat_model():
    """Prompt for an Ollama Hugging Face model reference."""
    instructions = (
        "Use this for an Ollama-compatible Hugging Face model that is not already listed locally.\n\n"
        "1. Open the model page on Hugging Face.\n"
        "2. Copy the Ollama command, for example:\n"
        "   ollama run hf.co/{username}/{repository}:{quantization}\n"
        "3. Paste the full command here. Press Enter on a blank line to submit.\n"
        "   You may also paste only:\n"
        "   hf.co/{username}/{repository}:{quantization}\n\n"
        "Contextual also accepts owner/repository:quantization and normalizes quantization tags to uppercase."
    )
    console.print(interface_section(instructions, title="[bold green]Hugging Face Model[/bold green]", border_style="green", expand=True))

    while True:
        raw_value = get_multiline_input(
            prompt_text="hf> ",
            placeholder="Paste ollama run hf.co/... here. Press Enter on a blank line to submit.",
        )
        if not raw_value.strip():
            console.print(interface_section("[bold yellow]Hugging Face model entry cancelled.[/bold yellow]"))
            return None

        model_ref, error = normalize_huggingface_model_entry(raw_value)
        if model_ref:
            if ensure_huggingface_model_available(model_ref):
                console.print(interface_section(f"Using Hugging Face model: [bold]{model_ref}[/bold]", title="[green]Model Selected[/green]", expand=False))
                return ChatModel("ollama", model_ref)
            continue

        console.print(interface_section(f"[bold red]{error}[/bold red]"))


def select_chat_model(is_interactive):  
    """List chat models by serving backend and return the selected model."""
    ollama_models = []
    litert_models = []
    mlx_models = []
    ollama_error = None
    litert_error = None
    mlx_error = None

    try:
        models_info = ollama.list()  
        ollama_models = [model['model'] for model in models_info['models'] if 'embed' not in model['model']]
    except Exception as exc:
        ollama_error = str(exc)

    try:
        litert_models = list_litert_models()
    except Exception as exc:
        litert_error = str(exc)

    try:
        mlx_models = list_mlx_models()
    except Exception as exc:
        mlx_error = str(exc)

    choices = [ChatModel("ollama", name) for name in ollama_models]
    choices.extend(ChatModel("litert", name) for name in litert_models)
    choices.extend(ChatModel("mlx", name) for name in mlx_models)
    choices.append(ChatModel("afm", AFM_MODEL_ID))

    if not is_interactive:
        if choices:
            return choices[0]
        console.print(interface_section("[bold red]No chat models are available from Ollama, LiteRT-LM, MLX or Apple Foundation Models.[/bold red]"))
        return None

    model_lines = ["[bold cyan]Ollama served models[/bold cyan]"]
    if ollama_models:
        model_lines.extend(
            f"[yellow]{index + 1}[/yellow]: {model.display_name}"
            for index, model in enumerate(choices[:len(ollama_models)])
        )
    else:
        status = f"Unavailable: {ollama_error}" if ollama_error else "No chat models found"
        model_lines.append(f"[dim]{status}[/dim]")

    model_lines.extend(["", "[bold magenta]LiteRT-LM served models[/bold magenta]"])
    if litert_models:
        start_index = len(ollama_models)
        model_lines.extend(
            f"[yellow]{index + 1}[/yellow]: {model.display_name}"
            for index, model in enumerate(choices[start_index:start_index + len(litert_models)], start=start_index)
        )
    else:
        status = f"Unavailable at {litert_base_url()}: {litert_error}" if litert_error else "No chat models found"
        model_lines.append(f"[dim]{status}[/dim]")

    model_lines.extend(["", "[bold blue]MLX (mlx_lm) served models[/bold blue]"])
    if mlx_models:
        start_index = len(ollama_models) + len(litert_models)
        model_lines.extend(
            f"[yellow]{index + 1}[/yellow]: {model.display_name} [dim](starts mlx_lm.server when selected)[/dim]"
            for index, model in enumerate(choices[start_index:start_index + len(mlx_models)], start=start_index)
        )
    else:
        status = f"Unavailable: {mlx_error}" if mlx_error else f"No cached MLX models or server at {mlx_base_url()}"
        model_lines.append(f"[dim]{status}[/dim]")

    afm_index = len(ollama_models) + len(litert_models) + len(mlx_models) + 1
    model_lines.extend([
        "",
        "[bold green]Apple Foundation Models[/bold green]",
        f"[yellow]{afm_index}[/yellow]: {AFM_MODEL_DISPLAY_NAME} [dim](on-device; starts fm serve when selected)[/dim]",
        "",
        "[bold green]Additional model[/bold green]",
        "[yellow]h[/yellow]: Pull a Hugging Face model into Ollama",
    ])
    console.print(interface_section("\n".join(model_lines), title="[bold green]Select a Chat Model[/bold green]", shade="input_bg"))

    default_choice = "1" if choices else "h"
    while True:
        choice = Prompt.ask("Select a model number or h", default=default_choice).strip().lower()
        if choice == "h":
            return select_huggingface_chat_model()
        if choice.isdigit():
            index = int(choice)
            if 1 <= index <= len(choices):
                selected_model = choices[index - 1]
                if selected_model.backend == "mlx":
                    try:
                        ensure_mlx_server(selected_model.model)
                    except RuntimeError as exc:
                        console.print(interface_section(f"[bold red]{exc}[/bold red]", title="[red]MLX (mlx_lm) unavailable[/red]"))
                        return None
                elif selected_model.backend == "afm":
                    try:
                        ensure_afm_server()
                    except RuntimeError as exc:
                        console.print(interface_section(f"[bold red]{exc}[/bold red]", title="[red]Apple Foundation Models unavailable[/red]"))
                        return None
                return selected_model
        console.print(interface_section("[bold red]Invalid selection. Enter a listed number or h.[/bold red]"))

def should_preload_chat_model():
    """Return whether interactive chat should warm the model before the first prompt."""
    value = os.environ.get(PRELOAD_CHAT_MODEL_ENV, "1").strip().lower()
    return value not in {"0", "false", "no", "off"}

def warm_chat_model(chat_model):
    """Load the selected chat model before the first real prompt."""
    if not should_preload_chat_model():
        return

    start = time.time()
    try:
        with Live(console=console, auto_refresh=False, vertical_overflow="visible") as live:
            live.update(
                interface_section(
                    Spinner("dots", text=Text("Warming model… Preparing first response", style="yellow")),
                    title=Text(str(chat_model), style="bold green"),
                ),
                refresh=True,
            )
            if chat_model.backend == "ollama":
                ollama.generate(
                    model=chat_model.model,
                    prompt="",
                    options={"num_predict": 0},
                    stream=False,
                    keep_alive=MODEL_KEEP_ALIVE,
                )
            else:
                chat_once(
                    chat_model,
                    [{"role": "user", "content": "Reply with OK."}],
                    {"num_predict": 2, "temperature": 0.0},
                    thinking_enabled=False,
                )
        console.print(interface_section(f"Model warmed in {time.time() - start:.2f}s.", title="[bold green]Ready[/bold green]", border_style="green", expand=False))
    except Exception as e:
        console.print(interface_section(f"[bold yellow]Model warm-up skipped: {e}[/bold yellow]", title="[yellow]Warm-up Warning[/yellow]", expand=False))
  
def sanitize_collection_name(name):  
    """Sanitizes a string to be a valid ChromaDB collection name."""  
    name = re.sub(r'[^a-zA-Z0-9._-]', '_', name)  
    if len(name) < 3:  
        name = name + '___'  
    if len(name) > 63:  
        name = name[:63]  
    if not re.match(r'^[a-zA-Z0-9]', name):  
        name = 'a' + name[1:]  
    if not re.match(r'.*[a-zA-Z0-9]$', name):  
        name = name[:-1] + 'a'  
    return name  
  
def create_chroma_collection(file_path, file_content, embedding_model):  
    """Creates a ChromaDB collection and stores the document embeddings."""  
    # EDIT: make persistent so we don't re-embed every run
    client = chromadb.PersistentClient(path=".chroma")  
    base_name = os.path.splitext(os.path.basename(file_path))[0]  
    collection_name = sanitize_collection_name(base_name)  
      
    try:  
        client.delete_collection(name=collection_name)  
    except Exception:  
        pass  
    collection = client.get_or_create_collection(collection_name)  
  
    # EDIT: use Chonkie-backed semantic-ish recursive chunking with overlap.
    chunks = chunk_text(file_content)  
      
    # Batch processing for embeddings  
    embeddings = []  
    for chunk in track(chunks, description="[bold green]Generating embeddings...[/bold green]"):  
        # EDIT: embeddings API uses input= not prompt=
        response = embed_text(
            model=embedding_model,
            text=embedding_input(embedding_model, chunk, "document"),
        )
        embeddings.append(response["embedding"])  
  
    # Batch add to ChromaDB  
    if embeddings:  
        # EDIT: add metadatas so we can cite source/chunk
        collection.add(  
            ids=[str(i) for i in range(len(chunks))],  
            embeddings=embeddings,  
            documents=chunks,  
            metadatas=[{"source": os.path.basename(file_path), "chunk": i} for i in range(len(chunks))]  
        )  
    return collection, len(chunks)  
  
def select_and_load_file(file_path=None, embedding_model=None):  
    """Handles file selection, loading, and embedding."""  
    if file_path is None and not sys.stdout.isatty():  
        console.print(interface_section("[bold red]Error: No file path provided in non-interactive mode.[/bold red]"))
        return None, None, None  
  
    while True:  
        if file_path is None:  
            if sys.stdout.isatty():  
                file_path = open_file_picker()  
                if not file_path:  
                    console.print(interface_section("[bold yellow]No file selected. Returning to main menu.[/bold yellow]"))
                    return None, None, None  
            else:  
                console.print(interface_section("[bold red]Error: No file path provided in non-interactive mode.[/bold red]"))
                return None, None, None  
          
        try:  
            content = read_file_content(file_path)  
            collection, num_chunks = create_chroma_collection(file_path, content, embedding_model)  
              
            file_basename = os.path.basename(file_path)  
            console.print(interface_section(f"[bold green]Successfully loaded:[/] [white]{file_basename}[/white] and divided into [bold red]{num_chunks}[/bold red] chunks.", expand=False))
            return content, file_path, collection  
        except (FileNotFoundError, ValueError, chromadb.errors.InvalidArgumentError) as e:  
            console.print(interface_section(f"[bold red]Error: {e}[/bold red]"))
            if not sys.stdout.isatty() or file_path:  
                return None, None, None  
            file_path = None  
  
def open_file_picker():  
    """Displays an interactive file picker to browse and select a document."""  
    supported_extensions = ['.csv', '.xlsx', '.txt', '.md', '.docx', '.pdf']  
    current_path = os.path.abspath('.')  
  
    while True:  
        title = f"Select a file from: {current_path} (or cancel)"  
          
        try:  
            items = os.listdir(current_path)  
        except PermissionError:  
            console.print(interface_section(f"[bold red]Permission denied: {current_path}[/bold red]"))
            current_path = os.path.abspath(os.path.join(current_path, '..'))  
            continue  
          
        options = []  
        # Parent directory option  
        parent_path = os.path.abspath(os.path.join(current_path, '..'))  
        if parent_path != current_path:  
            options.append("../ (Parent Directory)")  
  
        # Directories  
        dirs = sorted([d for d in items if os.path.isdir(os.path.join(current_path, d))])  
        for d in dirs:  
            options.append(f"[DIR] {d}")  
  
        # Files  
        files = sorted([f for f in items if os.path.isfile(os.path.join(current_path, f))])  
        for f in files:  
            if os.path.splitext(f)[1].lower() in supported_extensions:  
                options.append(f)  
  
        options.append("[Cancel]")  
  
        selected, index = pick(options, title, indicator='=>')  
  
        if selected == "[Cancel]" or index is None:  
            return None  
  
        if selected == "../ (Parent Directory)":  
            current_path = parent_path  
            continue  
          
        if selected.startswith("[DIR] "):  
            dir_name = selected[6:]  
            current_path = os.path.join(current_path, dir_name)  
            continue  
  
        # It's a file  
        return os.path.join(current_path, selected)  
  
def get_multiline_input(
    prompt_text="> ",
    placeholder="Enter your prompt…",
    status="Contextual",
):
    """Gets multi-line input from the user using prompt_toolkit."""  
    global session
    if session is None:
        session = PromptSession()
    session.app.layout.current_window.style = "class:input-area"
    session.app.layout.current_window.dont_extend_height = Condition(lambda: True)
    def toolbar():
        return status_toolbar(status, session.app.output.get_size().columns)
    return session.prompt(  
        [("class:prompt", prompt_text)],
        placeholder=[("class:placeholder", placeholder)],
        multiline=True,  
        key_bindings=bindings,  
        prompt_continuation=[("class:prompt", "... ")],
        bottom_toolbar=toolbar,
        style=prompt_theme_style(),
        color_depth=ColorDepth.TRUE_COLOR,
    )  
  
from rich.progress_bar import ProgressBar  
  
def save_conversation(messages, model, file_name, is_document_chat):  
    """Saves the conversation to a file."""  
    if not messages:  
        console.print(interface_section("[bold yellow]Conversation is empty. Nothing to save.[/bold yellow]"))
        return  
  
    console.print(interface_section("Select format: [1] Markdown (.md) [2] Plain Text (.txt)", title="[bold green]Save Conversation[/bold green]"))
    format_choice = Prompt.ask("Choose format", choices=["1", "2"], default="1")  
    file_extension = ".md" if format_choice == "1" else ".txt"  
      
    default_filename = f"conversation_{datetime.now().strftime('%Y%m%d_%H%M%S')}{file_extension}"  
    filename = Prompt.ask("Enter filename", default=default_filename)  
  
    content = f"# Chat Conversation\n\n"  
    content += f"**Model:** {model}\n"  
    content += f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"  
    if is_document_chat and file_name:  
        content += f"**Document:** {os.path.basename(file_name)}\n"  
    content += "\n---\n\n"  
  
    for msg in messages:  
        role = msg['role'].capitalize()  
        # Sanitize content by removing special characters that might interfere with markdown  
        msg_content = re.sub(r'([<>])', r'\\\1', msg['content'])  
  
        if format_choice == "1": # Markdown  
            if role.lower() == 'user':  
                content += f"### 👤 {role}\n\n{msg_content}\n\n"  
            else:  
                # For assistant, ensure code blocks are correctly formatted  
                # This is a simple heuristic, might need more robust parsing for complex cases  
                if "```" in msg_content:  
                    content += f"### 🤖 {role}\n\n{msg_content}\n\n"  
                else:  
                    content += f"### 🤖 {role}\n\n```\n{msg_content}\n```\n\n"  
        else: # Plain Text  
            content += f"--- {role} ---\n{msg_content}\n\n"  
  
    try:  
        with open(filename, 'w', encoding='utf-8') as f:  
            f.write(content)  
        console.print(interface_section(f"Conversation saved to [bold green]{filename}[/bold green]"))
    except Exception as e:  
        console.print(interface_section(f"[bold red]Error saving file: {e}[/bold red]"))
  
def handle_chat_interaction(chat_model, is_document_chat, generation_parameters, **kwargs):
    """Handles the main chat loop for both document and general chat modes."""  
    messages = []  
    turns = 0  
    input_tokens = 0  
    output_tokens = 0  
    start_time = time.time()  
    user_system_prompt = None  
    thinking_enabled = False  
    verbose_enabled = False  
  
    # Internal state for the chat session  
    current_mode_is_doc_chat = is_document_chat  
    collection = kwargs.get("collection")  
    embedding_model = kwargs.get("embedding_model")  
    file_path = kwargs.get("file_path")  
    n_results = 5  
    last_status = "Ready"
    context_used = 0
    context_limit = None
    context_key = None
    transcript = []
  
    if current_mode_is_doc_chat:  
        console.print(interface_section(f"Retrieving the top [bold]{n_results}[/bold] relevant chunks for each query. Use [bold]/chunks N[/bold] to change.", style="dim", expand=False))
  
    while True:  
        mode_label = "Document chat" if current_mode_is_doc_chat else "Chat"
        key = (chat_model, generation_parameters.get("num_ctx"))
        if key != context_key:
            context_limit = context_window_size(chat_model, generation_parameters)
            context_key = key
        user_message = get_multiline_input(status=chat_status(
            chat_model, mode_label, last_status, context_limit, context_used, input_tokens, output_tokens,
        ))
  
        if not user_message.strip():  
            continue  
        if set_ui_theme(user_message):
            redraw_conversation(transcript)
            continue
  
        if user_message.lower().strip() in ['/exit', '/quit']:  
            return True  
        if user_message.lower().strip() == '/new':  
            return False  
  
        if user_message.lower().strip() == '/prompt':  
            console.print(interface_section("Enter your custom system prompt. Press [Meta+Enter] or [Esc] followed by [Enter] to submit.", title="[bold green]Set System Prompt[/bold green]"))
            user_system_prompt = get_multiline_input()  
            context_used = None
            console.print(interface_section(f"System prompt set to: \n\n[italic]{user_system_prompt}[/italic]", style="bold yellow"))
            continue  
  
  
        if user_message.lower().strip() == '/file':  
            console.print(interface_section("Please select an embedding model.", title="[bold green]Switching to Document Chat[/bold green]"))
            embedding_model = select_embedding_model(True)  
            if not embedding_model:  
                console.print(interface_section("[bold yellow]Embedding model selection cancelled. Returning to chat.[/bold yellow]"))
                continue  
  
            console.print(interface_section("Please select a new file.", title="[bold green]Switching File[/bold green]"))
            new_content, new_path, new_collection = select_and_load_file(embedding_model=embedding_model)  
            if new_content:  
                collection, file_path = new_collection, new_path  
                current_mode_is_doc_chat = True  
                messages, turns = [], 0  
                console.print(interface_section(f"Switched to document chat with file: [bold]{os.path.basename(file_path)}[/bold]", title="[green]Mode Switched[/green]", expand=False))
            else:  
                console.print(interface_section("[bold yellow]File switch cancelled. Returning to chat.[/bold yellow]"))
            continue  
  
        if user_message.lower().strip() == '/csv':  
            console.print(interface_section("Select a CSV file to clean and load.", title="[bold green]CSV Mode[/bold green]"))
            csv_path = open_file_picker()  
            if csv_path:  
                try:  
                    cleaned_path = clean_csv(csv_path)  
                      
                    # Define and apply parameters for cleaned CSV  
                    csv_cleaning_params = {  
                        "num_ctx": 8192,  
                        "num_predict": 2048,  
                        "temperature": 0.2,  
                        "top_p": 0.9,  
                        "top_k": 50,  
                        "repeat_penalty": 1.1,  
                        "seed": 42,  
                        "stop": ["<<END>>"],  
                    }  
                    applied_params = {
                        name: value for name, value in csv_cleaning_params.items()
                        if name in supported_parameters(chat_model)
                    }
                    generation_parameters.update(applied_params)
  
                    # Display confirmation panel  
                    params_text = "\n".join([f"{key}: {value}" for key, value in applied_params.items()])
                    skipped_params = sorted(set(csv_cleaning_params) - set(applied_params))
                    if skipped_params:
                        params_text += f"\n\nNot supported by {chat_model.backend_label}: {', '.join(skipped_params)}"
                    console.print(interface_section(params_text, title="[bold yellow]Default Parameters for Cleaned CSV Applied[/bold yellow]", border_style="yellow", style="yellow"))
                      
                    console.print(interface_section("Now, please select an embedding model.", title="[bold green]Switching to Document Chat[/bold green]"))
                    embedding_model = select_embedding_model(True)  
                    if not embedding_model:  
                        console.print(interface_section("[bold yellow]Embedding model selection cancelled. Returning to chat.[/bold yellow]"))
                        continue  
  
                    new_content, new_path, new_collection = select_and_load_file(file_path=cleaned_path, embedding_model=embedding_model)  
                    if new_content:  
                        collection, file_path = new_collection, new_path  
                        current_mode_is_doc_chat = True  
                        messages, turns = [], 0  
                        console.print(interface_section(f"Switched to document chat with file: [bold]{os.path.basename(file_path)}[/bold]", title="[green]Mode Switched[/green]", expand=False))
                    else:  
                        console.print(interface_section("[bold yellow]File switch cancelled. Returning to chat.[/bold yellow]"))
  
                except Exception as e:  
                    console.print(interface_section(f"[bold red]Error processing CSV: {e}[/bold red]"))
            else:  
                console.print(interface_section("[bold yellow]No file selected. Returning to chat.[/bold yellow]"))
            continue  
  
        if user_message.lower().strip().startswith('/chunks') and current_mode_is_doc_chat:  
            try:  
                parts = user_message.strip().split()  
                if len(parts) > 1 and parts[1].isdigit():  
                    n_results = int(parts[1])  
                    console.print(interface_section(f"Number of chunks to retrieve set to [bold]{n_results}[/bold].", style="bold yellow"))
                else:  
                    console.print(interface_section("[bold red]Invalid command. Use /chunks N, where N is a number.[/bold red]"))
            except Exception as e:  
                console.print(interface_section(f"[bold red]Error setting chunks: {e}[/bold red]"))
            continue  
          
        if user_message.lower().strip().startswith('/set '):  
            parts = user_message.strip().split()  
            if len(parts) == 2:  
                command = parts[1].lower()  
                if command == 'think':  
                    thinking_enabled = True  
                    console.print(interface_section(f"Thinking mode [bold green]enabled[/bold green] for {chat_model.backend_label}.", title="[yellow]Mode Changed[/yellow]"))
                    continue  
                elif command == 'nothink':  
                    thinking_enabled = False  
                    console.print(interface_section(f"Thinking mode [bold red]disabled[/bold red] for {chat_model.backend_label}.", title="[yellow]Mode Changed[/yellow]"))
                    continue  
                elif command == 'verbose':  
                    verbose_enabled = not verbose_enabled  
                    state = "[bold green]enabled[/bold green]" if verbose_enabled else "[bold red]disabled[/bold red]"  
                    console.print(interface_section(f"Response analytics {state}.", title="[yellow]Mode Changed[/yellow]"))
                    continue  
  
                preset_name = parts[1]  
                if preset_name in GENERATION_PARAMETER_PRESETS:
                    preset = GENERATION_PARAMETER_PRESETS[preset_name]
                    applied = {name: value for name, value in preset.items() if name in supported_parameters(chat_model)}
                    generation_parameters.update(applied)
                    params_text = "\n".join([f"{key}: {value}" for key, value in applied.items()])
                    skipped = sorted(set(preset) - set(applied))
                    if skipped:
                        params_text += f"\n\nNot supported by {chat_model.backend_label}: {', '.join(skipped)}"
                    console.print(interface_section(params_text, title=f"[bold yellow]'{preset_name.capitalize()}' Preset Applied[/bold yellow]", border_style="yellow", style="yellow"))
                else:  
                    console.print(interface_section(f"[bold red]Invalid preset or command: {preset_name}[/bold red]"))
            elif len(parts) == 3 and parts[1].lower() == "verbose":
                value = parts[2].lower()
                if value in {"on", "true", "yes", "1"}:
                    verbose_enabled = True
                elif value in {"off", "false", "no", "0"}:
                    verbose_enabled = False
                else:
                    console.print(interface_section("[bold red]Invalid verbose value. Use /set verbose, /set verbose on, or /set verbose off.[/bold red]"))
                    continue
                state = "[bold green]enabled[/bold green]" if verbose_enabled else "[bold red]disabled[/bold red]"
                console.print(interface_section(f"Response analytics {state}.", title="[yellow]Mode Changed[/yellow]"))
            elif len(parts) >= 4 and parts[1] == "parameter":  
                param_name = parts[2]
                param_value = " ".join(parts[3:])
                if param_name in VALID_GENERATION_PARAMETERS:
                    if param_name not in supported_parameters(chat_model):
                        console.print(interface_section(
                            f"[bold red]Parameter {param_name} is not supported by {chat_model.backend_label}.[/bold red]\n"
                            f"Use /help to see parameters available for the selected backend."
                        ))
                        continue
                    try:  
                        param_type = VALID_GENERATION_PARAMETERS[param_name]
                        if chat_model.backend == "litert" and param_name == "num_predict":
                            requested_tokens = int(param_value)
                            if requested_tokens > LITERT_CONTEXT_WINDOW_TOKENS - 512:
                                console.print(interface_section(
                                    f"[bold red]num_predict must be at most {LITERT_CONTEXT_WINDOW_TOKENS - 512} "
                                    f"for the configured LiteRT-LM context window.[/bold red]"
                                ))
                                continue
                        if param_type == list:  
                            generation_parameters[param_name] = [param_value]
                        else:  
                            generation_parameters[param_name] = param_type(param_value)
                        console.print(interface_section(f"Parameter [bold]{param_name}[/bold] set to [bold]{generation_parameters[param_name]}[/bold] for {chat_model.backend_label}.", style="bold yellow"))
                    except ValueError:  
                        console.print(interface_section(f"[bold red]Invalid value type for {param_name}. Expected {VALID_GENERATION_PARAMETERS[param_name].__name__}.[/bold red]"))
                else:  
                    console.print(interface_section(f"[bold red]Invalid parameter: {param_name}[/bold red]"))
            else:  
                console.print(interface_section("[bold red]Invalid command. Use /set <preset>, /set think, /set nothink, /set verbose, or /set parameter <name> <value>.[/bold red]"))
            continue  
  
        if user_message.lower().strip() == '/save':  
            file_name_for_save = os.path.basename(file_path) if current_mode_is_doc_chat and file_path else None  
            save_conversation(messages, chat_model, file_name_for_save, current_mode_is_doc_chat)  
            continue  
  
        if user_message.lower().strip() == '/switch':  
            new_model = select_chat_model(True)  
            if new_model:  
                chat_model = new_model  
                context_used = None
                warm_chat_model(chat_model)
                message = f"Switched to [bold]{chat_model}[/bold] via {chat_model.backend_label}."
                inactive = inactive_parameter_names(chat_model, generation_parameters)
                if inactive:
                    message += f"\n\nStored settings inactive for this backend: {', '.join(inactive)}"
                console.print(interface_section(message, title="[green]Model Switched[/green]", expand=False))
            continue  
        if user_message.lower().strip() == '/help':  
            print_help(chat_model)
            continue  
        if user_message.lower().strip() == '/stats':  
            file_name = os.path.basename(file_path) if current_mode_is_doc_chat and file_path else 'N/A'  
            print_stats(start_time, chat_model, file_name, turns, input_tokens, output_tokens, generation_parameters, current_mode_is_doc_chat)
            continue  
  
        turns += 1  
        transcript.append({"prompt": user_message, "model": chat_model})
          
        try:  
            prompt = user_message  
            metrics_panel = None  
              
            with streaming_display() as live:
                response_start_time = time.time()  
                spinner = Spinner("dots", text=Text("Working...", style="yellow"))  
                live.update(  
                    Group(  
                        Text(str(chat_model), style=f"bold {UI_THEMES[ui_theme]['accent']}"),
                        Align.center(spinner),  
                    ),  
                    refresh=True,  
                )  
                if current_mode_is_doc_chat:  
                    live.update(Text("Generating embeddings...", justify="center"), refresh=True)  
                    # EDIT: embeddings API uses input= not prompt=
                    response = embed_text(
                        model=embedding_model,
                        text=embedding_input(embedding_model, user_message, "query"),
                    )
                      
                    live.update(Text("Querying documents...", justify="center"), refresh=True)  
                    # EDIT: include metadatas for citation
                    results = collection.query(query_embeddings=[response["embedding"]], n_results=n_results, include=["documents","metadatas"])  
                    docs = results['documents'][0]  
                    metas = results['metadatas'][0]  
                    labeled = []  
                    for d, m in zip(docs, metas):  
                        label = f"[{m.get('source','?')} chunk {m.get('chunk','?')}]"
                        labeled.append(f"{label}\n{d}")  
                    context = "\n\n".join(labeled)  
                    # EDIT: Gemma-friendly guardrails inline
                    guard = ("You are a RAG assistant. Use ONLY the context below. "
                             "Cite the bracketed labels. If the answer is not in the context, say 'Not found in the provided context.'")  
                    prompt = f"{guard}\n\nContext:\n{context}\n\nQuestion: {user_message}\n"  
                  
                messages.append({'role': 'user', 'content': prompt})  
                  
                system_prompt_parts = []  
                if thinking_enabled and chat_model.backend == "ollama":
                    system_prompt_parts.append("Think step-by-step...")  
                if user_system_prompt:  
                    system_prompt_parts.append(user_system_prompt)  
                final_system_prompt = "\n\n".join(system_prompt_parts)  
                  
                final_messages = messages  
                if final_system_prompt:  
                    final_messages = [{'role': 'system', 'content': final_system_prompt}] + messages  
  
                spinner = Spinner("dots", text=Text("Waiting for model response...", style="yellow"))  
                live.update(  
                    Group(  
                        Text(str(chat_model), style=f"bold {UI_THEMES[ui_theme]['accent']}"),
                        Align.center(spinner),  
                    ),  
                    refresh=True,  
                )  
  
                response_stream = stream_chat(
                    chat_model,
                    final_messages,
                    generation_parameters,
                    thinking_enabled=thinking_enabled,
                )
                  
                full_response_content = ""  
                api_thinking_text = ""
                legacy_thinking_text = ""
                final_answer = ""  
                full_response_data = {}  
                first_chunk_time = None
                first_content_time = None
                last_render_time = 0.0
                timing_text = ""
  
                for chunk in response_stream:  
                    now = time.time()
                    if first_chunk_time is None:
                        first_chunk_time = now

                    message_chunk = chunk.get('message', {})
                    chunk_content = message_chunk.get('content', "") or ""
                    chunk_thinking = message_chunk.get('thinking', "") or ""
                    if chunk_content and first_content_time is None:
                        first_content_time = now

                    full_response_content += chunk_content  
                    api_thinking_text += chunk_thinking  
                      
                    thinking_match = re.search(r"<thinking>(.*?)</thinking>", full_response_content, re.DOTALL)  
                    if thinking_match:  
                        legacy_thinking_text = thinking_match.group(1)  
                        final_answer = full_response_content.replace(thinking_match.group(0), "")  
                    else:  
                        final_answer = full_response_content  

                    should_render = (
                        chunk.get('done')
                        or first_content_time == now
                        or now - last_render_time >= STREAM_RENDER_INTERVAL_SECONDS
                    )
                    if not should_render:
                        if chunk.get('done'):
                            full_response_data = chunk
                        continue
  
                    render_items = []  
                    thinking_text = "\n".join(
                        part for part in (api_thinking_text, legacy_thinking_text) if part
                    )
                    if thinking_text:  
                        render_items.append(Text("Thinking...", style="italic cyan"))  
                        render_items.append(Text(thinking_text, style="cyan"))  
                        render_items.append(Text(""))
                      
                    if chunk.get('done'):
                        render_items.append(themed_markdown(final_answer))
                    else:
                        render_items.append(Text(final_answer, style=UI_THEMES[ui_theme]["input_fg"]))
                      
                    elapsed_time = time.time() - response_start_time  
                    timing_text = ""
                    if verbose_enabled:
                        timing_parts = []
                        if first_chunk_time is not None:
                            timing_parts.append(f"First chunk: {first_chunk_time - response_start_time:.2f}s")
                        if first_content_time is not None:
                            timing_parts.append(f"TTFT: {first_content_time - response_start_time:.2f}s")
                        timing_text = f" | {' | '.join(timing_parts)}" if timing_parts else ""
                    bot_response_group = Group(  
                        Text(str(chat_model), style=f"bold {UI_THEMES[ui_theme]['accent']}"),
                        *render_items,  
                    )  
                    live.update(StreamingPreview(bot_response_group), refresh=True)
                    last_render_time = now
                      
                    if chunk.get('done'):  
                        full_response_data = chunk  
  
                last_status = f"Response {time.time() - response_start_time:.2f}s{timing_text}"
                messages.append({'role': 'assistant', 'content': final_answer})  
                if 'prompt_eval_count' in full_response_data:  
                    input_tokens += full_response_data.get('prompt_eval_count', 0)  
                if 'eval_count' in full_response_data:  
                    output_tokens += full_response_data.get('eval_count', 0)  
                prompt_count = full_response_data.get('prompt_eval_count')
                completion_count = full_response_data.get('eval_count')
                context_used = (prompt_count + completion_count
                                if prompt_count is not None and completion_count is not None
                                and full_response_data.get("usage_available", True) else None)
                if context_limit is None:
                    context_key = None  # A just-loaded Ollama model may now report its active budget.
                if verbose_enabled and full_response_data:
                    prompt_eval_count = full_response_data.get('prompt_eval_count')
                    eval_count = full_response_data.get('eval_count')
                    reasoning_tokens = full_response_data.get('reasoning_tokens')
                    prompt_eval_duration = full_response_data.get('prompt_eval_duration')
                    eval_duration = full_response_data.get('eval_duration')
                    total_duration = full_response_data.get('total_duration')
                    metrics = []
                    if first_chunk_time is not None:
                        metrics.append(f"First chunk: {first_chunk_time - response_start_time:.2f}s")
                    if first_content_time is not None:
                        metrics.append(f"TTFT: {first_content_time - response_start_time:.2f}s")
                    if prompt_eval_count is not None:
                        metrics.append(f"Input tokens evaluated: {prompt_eval_count}")
                    if eval_count is not None:
                        metrics.append(f"Output tokens: {eval_count}")
                    if reasoning_tokens:
                        metrics.append(f"Reasoning tokens: {reasoning_tokens}")
                    if prompt_eval_duration:
                        prompt_eval_seconds = prompt_eval_duration / 1_000_000_000
                        metrics.append(f"Prompt eval: {prompt_eval_seconds:.2f}s")
                        if prompt_eval_count is not None and prompt_eval_seconds > 0:
                            metrics.append(f"Prompt eval rate: {prompt_eval_count / prompt_eval_seconds:.2f} tokens/s")
                    if eval_duration:
                        eval_seconds = eval_duration / 1_000_000_000
                        metrics.append(f"Generation: {eval_seconds:.2f}s")
                        if eval_count is not None and eval_seconds > 0:
                            metrics.append(f"Output rate: {eval_count / eval_seconds:.2f} tokens/s")
                    if total_duration:
                        metrics.append(f"Backend total: {total_duration / 1_000_000_000:.2f}s")
                    if metrics:
                        metrics_panel = interface_section("\n".join(metrics), title=f"[bold yellow]{chat_model.backend_label} Metrics[/bold yellow]", border_style="yellow", expand=False)
            thinking_text = "\n".join(part for part in (api_thinking_text, legacy_thinking_text) if part)
            transcript[-1].update(answer=final_answer, thinking=thinking_text)
            console.print(response_view(chat_model, final_answer, thinking_text))
            if metrics_panel:
                console.print(metrics_panel)
  
        except KeyboardInterrupt:  
            console.print("\n[bold yellow]Interrupted by user. Returning to prompt.[/bold yellow]")  
            if messages and messages[-1]['role'] == 'user':  
                messages.pop()  
        except Exception as e:  
            console.print(interface_section(f"[bold red]An error occurred with {chat_model.backend_label}: {e}[/bold red]"))
  
  
def clean_csv(input_file):  
    """  
    Cleans a CSV file according to the specified steps.  
    """  
    import pathlib  
    fname = pathlib.Path(input_file)  
  
    # Step 1: Encoding  
    try:  
        df = pd.read_csv(fname, encoding='utf-8', on_bad_lines='warn')  
    except UnicodeDecodeError:  
        df = pd.read_csv(fname, encoding='utf-8', errors='replace')  
  
    # Step 2: Single line per turn  
    if 'text' in df.columns:  
        df['text'] = df['text'].str.replace(r'\r?\n+', ' ', regex=True)  
  
    # Step 3: Strip leading/trailing whitespace  
    if 'text' in df.columns:  
        df['text'] = df['text'].str.strip()  
  
    # Step 4: Drop empty or system rows  
    if 'text' in df.columns:  
        df = df[~df['text'].str.match(r'^\s*$|^System:.*', case=False)]  
  
    # Step 5: Unify speaker labels  
    if 'speaker' in df.columns:  
        df['speaker'] = df['speaker'].str.lower().map({  
            'human': 'user',  
            'assistant': 'ai'  
        }).fillna(df['speaker'])  
  
    # Step 6: Handle conversation_id  
    if 'conversation_id' not in df.columns:  
        if 'turn_id' in df.columns:  
            # A new conversation starts when turn_id is less than the previous one (e.g., resets to 0)  
            # This assumes the CSV is chronologically ordered.  
            new_convo_starts = df['turn_id'].diff() < 0  
            convo_group = new_convo_starts.cumsum()  
            df['conversation_id'] = f'conv_{fname.stem}_' + convo_group.astype(str)  
        else:  
            # Fallback if no turn_id, assign one ID for the whole file.  
            df['conversation_id'] = 'conv_' + fname.stem  
  
    # Step 7: Ensure strict integer order within each conversation  
    if 'turn_id' in df.columns and 'conversation_id' in df.columns:  
        df = df.sort_values(['conversation_id', 'turn_id']).reset_index(drop=True)  
  
    # Step 8: Re-export to clean CSV  
    output_path = 'clean_' + fname.name  
    df.to_csv(output_path, index=False, encoding='utf-8')  
    return output_path  
  
  
def main():  
    """Main function to run the RAG chatbot."""  
    parser = argparse.ArgumentParser(description="A RAG chatbot that answers questions based on a provided document.")  
    parser.add_argument("file_path", nargs='?', default=None, help="The absolute path to the document file.")  
    parser.add_argument("-q", "--question", help="A question to ask the chatbot non-interactively.")  
    parser.add_argument(
        "--figlet-font",
        default=os.environ.get(FIGLET_FONT_ENV, DEFAULT_FIGLET_FONT),
        help=f"Pyfiglet font to use for the banner. Defaults to {FIGLET_FONT_ENV} or '{DEFAULT_FIGLET_FONT}'.",
    )
    parser.add_argument("--list-figlet-fonts", action="store_true", help="List available pyfiglet fonts and exit.")
    args = parser.parse_args()

    if args.list_figlet_fonts:
        console.print("\n".join(pyfiglet.FigletFont.getFonts()))
        return

    is_interactive = sys.stdout.isatty() and not args.question
    if is_interactive:
        set_terminal_background()
    generation_parameters = {}
  
    while True:  
        print_banner(args.figlet_font)
        start_time = time.time()  
          
        # Mode selection  
        mode = "Chat with a document" if args.file_path or args.question else "General chat"  
        if is_interactive and not args.file_path and not args.question:  
            mode_list = """[yellow]1[/yellow]: General chat
[yellow]2[/yellow]: Chat with a document
[yellow]3[/yellow]: Clean CSV
[yellow]4[/yellow]: Read the README"""
            console.print(interface_section(mode_list, title="[bold green]Choose a Mode[/bold green]", shade="selector_bg"))
            mode_choice = IntPrompt.ask("Select a mode", choices=["1", "2", "3", "4"], default=1)
            if mode_choice == 1:
                mode = "General chat"
            elif mode_choice == 2:
                mode = "Chat with a document"
            elif mode_choice == 3:
                mode = "Clean CSV"
            else:
                mode = "Read README"

        if mode == "Read README":  
            try:  
                script_dir = os.path.dirname(os.path.abspath(__file__))  
                readme_path = os.path.join(script_dir, "README.md")  
                with open(readme_path, "r", encoding="utf-8") as f:  
                    readme_content = f.read()  
                console.print(interface_section(themed_markdown(readme_content), title="[bold green]README.md[/bold green]", border_style="white", expand=True))
                console.print(interface_section("Press Enter to return to the main menu.", style="bold yellow"))
                Prompt.ask()  
                continue  
            except FileNotFoundError:  
                console.print(interface_section("[bold red]README.md not found.[/bold red]"))
                continue  
  
        if mode == "Clean CSV":  
            console.print(interface_section("Select a CSV file to clean.", title="[bold green]Clean CSV Mode[/bold green]"))
            csv_path = open_file_picker()  
            if csv_path:  
                try:  
                    with Live(console=console, auto_refresh=False, vertical_overflow="visible") as live:  
                        start_clean = time.time()  
                        spinner = Spinner("dots", text=Text("Cleaning CSV...", style="yellow"))  
                        live.update(  
                            Group(  
                                Text("Clean CSV", style="bold green"),
                                Align.center(spinner),  
                                Text("Preparing CSV", style="yellow"),
                            ),  
                            refresh=True,  
                        )  
                        cleaned_path = clean_csv(csv_path)  
                      
                    # Define and apply parameters for cleaned CSV  
                    csv_cleaning_params = {  
                        "num_ctx": 8192,  
                        "num_predict": 2048,  
                        "temperature": 0.2,  
                        "top_p": 0.9,  
                        "top_k": 50,  
                        "repeat_penalty": 1.1,  
                        "seed": 42,  
                        "stop": ["<<END>>"],  
                    }  
                    generation_parameters.update(csv_cleaning_params)
  
                    # Display confirmation panel  
                    params_text = "\n".join([f"{key}: {value}" for key, value in csv_cleaning_params.items()])  
                    console.print(interface_section(params_text, title="[bold yellow]Default Parameters for Cleaned CSV Applied[/bold yellow]", border_style="yellow", style="yellow"))
  
                    console.print(interface_section(f"Successfully cleaned CSV and saved to [bold green]{cleaned_path}[/bold green].\nNow, select a file to chat with.", title="[green]Cleaning Complete[/green]"))
                    mode = "Chat with a document" # Transition to chat with doc mode  
                except Exception as e:  
                    console.print(interface_section(f"[bold red]Error cleaning CSV: {e}[/bold red]"))
                    continue  
            else:  
                console.print(interface_section("[bold yellow]No file selected. Returning to main menu.[/bold yellow]"))
                continue  
  
        if mode == "Chat with a document":  
            embedding_model = select_embedding_model(is_interactive)  
            if not embedding_model:  
                break  
              
            chat_model = select_chat_model(is_interactive)  
            if not chat_model:  
                break  
            if is_interactive:
                warm_chat_model(chat_model)

            inactive = inactive_parameter_names(chat_model, generation_parameters)
            if inactive:
                console.print(interface_section(
                    f"Settings not supported by {chat_model.backend_label} will be inactive: {', '.join(inactive)}",
                    title="[yellow]Backend Parameters[/yellow]",
                    border_style="yellow",
                    expand=False,
                ))
  
            file_content, file_path, collection = select_and_load_file(args.file_path, embedding_model)  
            if not file_content:  
                if not is_interactive:  
                    break  
                else:  
                    continue  
  
            console.print(interface_section(f"Using embedding model: [bold]{embedding_model}[/bold] and chat model: [bold]{chat_model}[/bold] via {chat_model.backend_label}", title="[green]Ready[/green]", expand=False))
  
            if args.question:  
                # Non-interactive document question  
                # EDIT: embeddings API uses input= not prompt=
                response = embed_text(
                    model=embedding_model,
                    text=embedding_input(embedding_model, args.question, "query"),
                )
                # EDIT: include metadatas for citation
                results = collection.query(query_embeddings=[response["embedding"]], n_results=5, include=["documents","metadatas"])  
                docs = results['documents'][0]  
                metas = results['metadatas'][0]  
                labeled = []  
                for d, m in zip(docs, metas):  
                    label = f"[{m.get('source','?')} chunk {m.get('chunk','?')}]"
                    labeled.append(f"{label}\n{d}")  
                context = "\n\n".join(labeled)  
                # EDIT: Gemma-friendly guardrails inline
                guard = ("You are a RAG assistant. Use ONLY the context below. "
                         "Cite the bracketed labels. If the answer is not in the context, say 'Not found in the provided context.'")  
                prompt = f"{guard}\n\nContext:\n{context}\n\nQuestion: {args.question}\n"  
                  
                response = chat_once(chat_model, [{'role': 'user', 'content': prompt}], generation_parameters)
                console.print(interface_section(themed_markdown(response['message']['content']), title=f"[bold green]{chat_model}[/bold green]"))
                break  
            else:  
                should_exit = handle_chat_interaction(  
                    chat_model=chat_model,  
                    is_document_chat=True,  
                    generation_parameters=generation_parameters,
                    collection=collection,  
                    embedding_model=embedding_model,  
                    file_path=file_path  
                )  
                if should_exit:  
                    break  
  
        elif mode == "General chat":  
            chat_model = select_chat_model(is_interactive)  
            if not chat_model:  
                break  
            if is_interactive:
                warm_chat_model(chat_model)
              
            console.print(interface_section(f"Using model: [bold]{chat_model}[/bold] via {chat_model.backend_label}", title="[green]Ready for General Chat[/green]", expand=False))
            should_exit = handle_chat_interaction(chat_model=chat_model, is_document_chat=False, generation_parameters=generation_parameters)
            if should_exit:  
                break  
          
        end_time = time.time()  
        console.print(interface_section(f"Session lasted: {end_time - start_time:.2f} seconds", style="bold yellow"))
          
        if not is_interactive:  
            break  
  
  
  
if __name__ == "__main__":  
    main()
