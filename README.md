# Benchmate

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Leaderboard](https://img.shields.io/badge/leaderboard-live-violet.svg)](http://100.108.219.128:3000)

**Benchmark your local LLMs — one command, real numbers.**

Benchmate measures what actually matters when running LLMs locally: generation speed, time to first token, RAM/VRAM usage and answer accuracy. Results are published to a [public leaderboard](http://100.108.219.128:3000) so you can compare your hardware against others.

> 📖 Also available in [Українська](README_UA.md) | [Русский](README_RU.md)

---

## Screenshots

![Benchmate running](docs/screenshot-1.jpeg)
![Benchmark results](docs/screenshot-2.jpeg)

---

## Features

- **Tokens / second** — measured via Ollama's native `eval_count` / `eval_duration` (no wall-clock hacks)
- **Time to First Token (TTFT)** — warm measurements, cold-start tracked separately
- **RAM / VRAM usage** — delta from baseline so you see only the model's footprint
- **Answer accuracy** — 10 built-in prompts (logic + code), code answers are actually executed and tested with assertions
- **Quantization detection** — reads the model's quant level from Ollama automatically
- **Offline queue** — if the server is unreachable, results are saved locally and retried on the next run
- **Beautiful terminal output** — rich progress bars, ASCII logo, colour-coded summary table

---

## Requirements

- Python 3.9+
- [Ollama](https://ollama.com) running on `localhost:11434`
- A model pulled via `ollama pull <model>`

---

## Installation

```bash
git clone https://github.com/benchmate-dev/benchmate.git
cd benchmate
python -m venv venv && source venv/bin/activate
pip install -e .
```

---

## Usage

### Benchmark a single model

```bash
benchmate run --model llama3.2:1b
```

### Benchmark every model installed in Ollama

```bash
benchmate run --all
```

### View a saved report

```bash
benchmate report results/20260619_120000_llama3.2_1b.json
```

### Submit to the public leaderboard

```bash
# One-shot via flag:
benchmate submit --server http://100.108.219.128:3000/api/submit results/<file>.json

# Or set once and forget:
export BENCHMATE_API_URL=http://100.108.219.128:3000/api/submit
benchmate submit results/<file>.json
```

Submission asks for consent before publishing. You can stay anonymous.  
If the server is unreachable, results are saved to `results/pending/` and retried automatically.

### Verified submissions (optional)

Anonymous submissions are always accepted. To link a result to your account and get a **verified** badge on the leaderboard, set your API key (generated in your dashboard):

```bash
export BENCHMATE_API_KEY=bm_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
benchmate submit results/<file>.json
```

---

## Result format

```json
{
  "model": "llama3.2:1b",
  "quantization": "Q4_K_M",
  "timestamp": "2026-06-19T12:00:00+00:00",
  "hardware": {
    "os": "Ubuntu 22.04",
    "cpu": "Intel Core i7",
    "cpu_cores": 8,
    "ram_total_gb": 32.0,
    "gpu": { "name": "NVIDIA GeForce RTX 3080", "memory_total_mb": 10240.0 }
  },
  "summary": {
    "avg_tokens_per_sec": 175.4,
    "avg_ttft_sec": 0.163,
    "cold_start_ttft_sec": 1.45,
    "accuracy_percent": 80.0,
    "quality_passed": 8,
    "quality_total": 10
  },
  "resource_usage": {
    "ram_used_mb": 2102.7,
    "ram_peak_mb": 5102.7,
    "vram_peak_mb": 7012.5
  }
}
```

---

## Project structure

```
benchmate/
├── benchmate/
│   ├── cli.py          # CLI entry point (argparse + rich)
│   ├── runner.py       # Benchmark logic, Ollama API, quality evaluation
│   ├── metrics.py      # RAM/VRAM monitoring (psutil + pynvml)
│   ├── hardware.py     # OS / CPU / GPU detection
│   └── submitter.py    # Result submission, consent, pending queue
├── results/            # Local benchmark results (git-ignored)
├── requirements.txt
└── pyproject.toml
```

---

## Running tests

```bash
pip install pytest
pytest benchmate/tests -q
```

---

## License

MIT — see [LICENSE](LICENSE) for details.
