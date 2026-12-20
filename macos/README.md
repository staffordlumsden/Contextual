# Contextual for macOS — v. 8.0.1 [MLX] (20 December 2026)

Native Apple Silicon SwiftUI/AppKit rebuild of `Contextual.app` with feature parity against the Contextual CLI (`v. 8.0.1 [MLX]`).

> Contextual: a native macOS app (based on the original CLI) for local chat, RAG, and data prep using local LLMs (.GGUF) served by Ollama, LiteRT-LM, Apple Foundation Models, as well as MLX Safetensors.

## New in v. 8.0.1

- **Live Server Status Cards:** Sidebar status boxes for **Ollama**, **LiteRT-LM**, **MLX Server**, and **Apple FM** showing running/stopped/error state and managed vs external subprocess ownership (with **Stop** buttons for managed MLX and `fm serve` processes).
- **Apple Foundation Models Auto-Start:** Discovers **AFM3 Core Advanced** (`system`) whenever `/usr/bin/fm` is installed and automatically starts `fm serve --host 127.0.0.1 --port 1976` on selection or first prompt.
- **Appearance Toggle:** Switch between **System**, **Light**, and **Dark** mode from the sidebar or Settings sheet (persisted in `~/.config/contextual/settings.json`).
- **Updated App Banner:** Preface now describes the app as a native macOS app *(based on the original CLI)*.

## Features

- **Ollama** (`127.0.0.1:11434`): GGUF chat streaming, embedding model discovery, and model pulling (`ollama pull`).
- **LiteRT-LM** (`127.0.0.1:9379/v1`): OpenAI-compatible SSE streaming, reasoning extraction, and Gemma reserved-token guards.
- **MLX (`mlx_lm.server`)** (`127.0.0.1:8080/v1`): Discovers both live server models and locally cached Hugging Face Safetensors weights (`~/.cache/huggingface/hub/models--*`). Automatically launches `mlx_lm.server` in the background when a cached MLX model is selected (switching cleanly between models and stopping the managed subprocess on quit). Uses `mlx_lm.server` rather than `mlx_lm.chat` because `mlx_lm.chat` is an interactive stdin/stdout REPL without an HTTP API.
- **Apple Foundation Models** (`127.0.0.1:1976/v1`): Connects to `AFM3 Core Advanced` (`system`), auto-starting `fm serve` when `/usr/bin/fm` is present.
- **RAG Document Chat**: `.txt`, `.md`, `.csv`, `.docx`, and `.pdf` extraction, overlapping chunking (`4,000` / `400` chars), Ollama embeddings (`/api/embed` with `/api/embeddings` fallback), and cosine similarity retrieval.
- **CSV Prep & Cleaning**: UTF-8 normalisation, single-line turns, speaker unification (`human` → `user`, `assistant` → `ai`), `conversation_id` / `turn_id` ordering, and CLI default CSV sampling parameters.
- **Sampling Presets & Slash Commands**: `Cold`, `Balanced`, `Warm` presets, per-backend parameter compatibility indicators, Thinking toggle, `/help`, `/stats`, `/new`, `/save`, `/switch`, `/prompt`, `/chunks N`, `/set think|nothink|cold|balanced|warm|parameter <k> <v>`.
- **Local Config**: Persisted to `~/.config/contextual/settings.json` (`0600` permissions inside `0700` directory).

## Build

Requires macOS 14.0+ and Command Line Tools (`swiftc`). No Xcode project required.

```bash
chmod +x build.sh
./build.sh
```

## Install to `/Applications`

```bash
pkill -x Contextual 2>/dev/null || true
rm -rf /Applications/Contextual.app
cp -R Contextual.app /Applications/Contextual.app
open /Applications/Contextual.app
```
