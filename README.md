# Sentiment Analysis API (MLOps — Лабораторная работа №4)

REST API микросервис для бинарного анализа тональности англоязычных текстов на базе дообученной модели **DistilBERT**, упакованный в Docker-контейнер.

## Описание модели

- **Архитектура:** `DistilBertForSequenceClassification` (`distilbert-base-uncased`)
- **Задача:** бинарная классификация тональности киноотзывов (`Positive` / `Negative`), дообучение на датасете `rotten_tomatoes`
- **Формат артефактов:** Hugging Face (`save_pretrained`), директория `model_dir/` (`model.safetensors`, `config.json`, `tokenizer.json`, `tokenizer_config.json`, `vocab.txt`)
- **Режим инференса:** CPU (`torch.device("cpu")`), `model.eval()`, `torch.no_grad()`
- **Размер Docker-образа:** `1.34 GB` (с использованием CPU-сборки PyTorch и базового образа `python:3.10-slim`)

## Структура проекта

```text
.
├── app/
│   ├── __init__.py
│   └── main.py           # FastAPI-приложение, Pydantic-схемы и инференс
├── model_dir/            # Сохранённые веса DistilBERT и токенизатор
├── client.py             # Клиентский скрипт для тестирования и замера Latency
├── requirements.txt      # Зависимости (CPU-версия PyTorch)
├── Dockerfile            # Инструкция сборки Docker-образа
├── .dockerignore         # Исключения из контекста сборки
└── README.md             # Документация проекта
```

> **Примечание:** папка `model_dir/` с весами модели (`model.safetensors`, ~255 МБ) должна находиться в корне проекта перед сборкой Docker-образа.

## Сборка и запуск в Docker

### 1. Сборка образа

```bash
docker build -t sentiment-api:v1 .
```

Проверка размера собранного образа:

```bash
docker images sentiment-api:v1
```

### 2. Запуск контейнера

```bash
docker run -d -p 8000:8000 --name sentiment-container sentiment-api:v1
```

Проверка статуса и логов Uvicorn:

```bash
docker ps
docker logs sentiment-container
```

После запуска интерактивная документация **Swagger UI** доступна по адресу:  
`http://localhost:8000/docs`

### 3. Остановка и удаление контейнера

```bash
docker rm -f sentiment-container
```

## Эндпоинты API

### `GET /health`

Проверка состояния сервиса и статуса загрузки модели в память.

```bash
curl http://localhost:8000/health
```

**Ответ (`200 OK`):**

```json
{
  "status": "ok",
  "model_loaded": true
}
```

### `POST /predict`

Определение тональности переданного текста. Валидация выполняется через Pydantic (`text`: непустая строка длиной от 1 до 2000 символов).

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "An unforgettable masterpiece with stunning visuals and deep emotions."}'
```

**Ответ (`200 OK`):**

```json
{
  "label": "Positive",
  "confidence": 0.9925,
  "inference_time_ms": 22.93
}
```

При отправке некорректных данных (например, `{"text": ""}`) сервис возвращает `422 Unprocessable Entity`:

```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": ["body", "text"],
      "msg": "String should have at least 1 character",
      "input": "",
      "ctx": {"min_length": 1}
    }
  ]
}
```

## Тестирование и замер Latency (`client.py`)

Для запуска клиентского скрипта требуется библиотека `requests`:

```bash
pip install requests
# или в Debian/Ubuntu:
# sudo apt install -y python3-requests

python3 client.py
```

### Результаты тестирования (CPU, 5 тестовых запросов)

| Запрос | Предсказанный класс | Уверенность | Inference (мс) | E2E Latency (мс) |
| :--- | :--- | :---: | :---: | :---: |
| Позитивный отзыв №1 | `Positive` | `0.9925` | `22.93` | `26.13` |
| Негативный отзыв №1 | `Negative` | `0.9783` | `22.89` | `26.24` |
| Позитивный отзыв с отрицанием | `Positive` | `0.9721` | `20.51` | `23.87` |
| Негативный отзыв №2 | `Negative` | `0.9831` | `22.43` | `25.95` |
| Позитивный отзыв №2 | `Positive` | `0.9921` | `22.10` | `25.53` |
| **Среднее значение** | — | — | **22.17** | **25.54** |
