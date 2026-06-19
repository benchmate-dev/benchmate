# Benchmate

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Ліцензія: MIT](https://img.shields.io/badge/ліцензія-MIT-green.svg)](LICENSE)
[![Лідерборд](https://img.shields.io/badge/лідерборд-live-violet.svg)](http://100.108.219.128:3000)

**Бенчмарк ваших локальних LLM — одна команда, реальні цифри.**

Benchmate вимірює те, що справді важливо при локальному запуску моделей: швидкість генерації, час до першого токена, використання RAM/VRAM та точність відповідей. Результати публікуються на [публічному лідерборді](http://100.108.219.128:3000), де можна порівняти своє залізо з іншими.

> 📖 Also available in [English](README.md) | [Русский](README_RU.md)

---

## Можливості

- **Токени / секунду** — через нативні дані Ollama (`eval_count` / `eval_duration`)
- **Time to First Token (TTFT)** — теплі вимірювання, cold-start відслідковується окремо
- **Використання RAM / VRAM** — дельта від baseline, показує лише слід моделі
- **Точність відповідей** — 10 вбудованих запитань (логіка + код), код реально виконується та тестується
- **Визначення квантизації** — читається автоматично з Ollama
- **Офлайн-черга** — якщо сервер недоступний, результати зберігаються локально і відправляються при наступному запуску
- **Гарний вивід у терміналі** — progress bar, ASCII-логотип, кольорова таблиця результатів

---

## Вимоги

- Python 3.9+
- [Ollama](https://ollama.com) запущений на `localhost:11434`
- Завантажена модель через `ollama pull <модель>`

---

## Встановлення

```bash
git clone https://github.com/benchmate-dev/benchmate.git
cd benchmate
python -m venv venv && source venv/bin/activate
pip install -e .
```

---

## Використання

### Бенчмарк однієї моделі

```bash
benchmate run --model llama3.2:1b
```

### Бенчмарк всіх моделей в Ollama

```bash
benchmate run --all
```

### Перегляд збереженого звіту

```bash
benchmate report results/20260619_120000_llama3.2_1b.json
```

### Відправка на публічний лідерборд

```bash
# Одноразово через флаг:
benchmate submit --server http://100.108.219.128:3000/api/submit results/<файл>.json

# Або задати один раз:
export BENCHMATE_API_URL=http://100.108.219.128:3000/api/submit
benchmate submit results/<файл>.json
```

Перед публікацією запитується згода. Можна залишатись анонімним.  
Якщо сервер недоступний — результат зберігається в `results/pending/` і відправляється автоматично.

### Верифіковані відправки (опційно)

Анонімні відправки завжди приймаються. Щоб прив'язати результат до акаунту і отримати значок **verified** на лідерборді, задайте API-ключ (генерується в кабінеті):

```bash
export BENCHMATE_API_KEY=bm_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
benchmate submit results/<файл>.json
```

---

## Формат результату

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

## Запуск тестів

```bash
pip install pytest
pytest benchmate/tests -q
```

---

## Ліцензія

MIT — деталі у файлі [LICENSE](LICENSE).
