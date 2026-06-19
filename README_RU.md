# Benchmate

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Лицензия: MIT](https://img.shields.io/badge/лицензия-MIT-green.svg)](LICENSE)
[![Лидерборд](https://img.shields.io/badge/лидерборд-live-violet.svg)](http://100.108.219.128:3000)

**Бенчмарк локальных LLM — одна команда, реальные цифры.**

Benchmate измеряет то, что действительно важно при локальном запуске моделей: скорость генерации, время до первого токена, использование RAM/VRAM и точность ответов. Результаты публикуются на [публичном лидерборде](http://100.108.219.128:3000), где можно сравнить своё железо с другими.

> 📖 Also available in [English](README.md) | [Українська](README_UA.md)

---

## Возможности

- **Токены / секунду** — через нативные данные Ollama (`eval_count` / `eval_duration`)
- **Time to First Token (TTFT)** — тёплые измерения, cold-start отслеживается отдельно
- **Использование RAM / VRAM** — дельта от baseline, показывает только след модели
- **Точность ответов** — 10 встроенных вопросов (логика + код), код реально выполняется и тестируется
- **Определение квантизации** — читается автоматически из Ollama
- **Офлайн-очередь** — если сервер недоступен, результаты сохраняются локально и отправляются при следующем запуске
- **Красивый вывод в терминале** — progress bar, ASCII-логотип, цветная таблица результатов

---

## Требования

- Python 3.9+
- [Ollama](https://ollama.com) запущенный на `localhost:11434`
- Модель, скачанная через `ollama pull <модель>`

---

## Установка

```bash
git clone https://github.com/benchmate-dev/benchmate.git
cd benchmate
python -m venv venv && source venv/bin/activate
pip install -e .
```

---

## Использование

### Бенчмарк одной модели

```bash
benchmate run --model llama3.2:1b
```

### Бенчмарк всех моделей в Ollama

```bash
benchmate run --all
```

### Просмотр сохранённого отчёта

```bash
benchmate report results/20260619_120000_llama3.2_1b.json
```

### Отправка на публичный лидерборд

```bash
# Разово через флаг:
benchmate submit --server http://100.108.219.128:3000/api/submit results/<файл>.json

# Или задать один раз через переменную окружения:
export BENCHMATE_API_URL=http://100.108.219.128:3000/api/submit
benchmate submit results/<файл>.json
```

Перед публикацией запрашивается согласие. Можно оставаться анонимным.  
Если сервер недоступен — результат сохраняется в `results/pending/` и отправляется автоматически при следующем запуске.

### Верифицированные отправки (опционально)

Анонимные отправки всегда принимаются. Чтобы привязать результат к аккаунту и получить значок **verified** на лидерборде, задайте API-ключ (генерируется в личном кабинете):

```bash
export BENCHMATE_API_KEY=bm_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
benchmate submit results/<файл>.json
```

---

## Формат результата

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

## Структура проекта

```
benchmate/
├── benchmate/
│   ├── cli.py          # CLI точка входа (argparse + rich)
│   ├── runner.py       # Логика бенчмарков, Ollama API, оценка качества
│   ├── metrics.py      # Мониторинг RAM/VRAM (psutil + pynvml)
│   ├── hardware.py     # Определение ОС / CPU / GPU
│   └── submitter.py    # Отправка результатов, согласие, офлайн-очередь
├── results/            # Локальные результаты бенчмарков (в .gitignore)
├── requirements.txt
└── pyproject.toml
```

---

## Запуск тестов

```bash
pip install pytest
pytest benchmate/tests -q
```

---

## Лицензия

MIT — подробности в файле [LICENSE](LICENSE).
