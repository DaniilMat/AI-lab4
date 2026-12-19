import time
import requests

BASE_URL = "http://localhost:8000"

print("1. Проверка /health:")
print(requests.get(f"{BASE_URL}/health").json())

texts = [
    "An unforgettable masterpiece with stunning visuals and deep emotions.",
    "Completely dull and predictable, I struggled to stay awake.",
    "The film was not bad at all, actually quite entertaining!",
    "Great actors wasted on a terribly written script.",
    "Wonderful acting and an inspiring story from start to finish."
]

latencies = []
infer_times = []

print("\n2. Серия запросов к /predict:")
for text in texts:
    t0 = time.perf_counter()
    resp = requests.post(f"{BASE_URL}/predict", json={"text": text})
    e2e_ms = (time.perf_counter() - t0) * 1000.0
    data = resp.json()
    latencies.append(e2e_ms)
    infer_times.append(data["inference_time_ms"])
    print(f"[{resp.status_code}] {data['label']} ({data['confidence']}) | "
          f"Inference: {data['inference_time_ms']} ms | E2E: {e2e_ms:.2f} ms")

print(f"\nСреднее время инференса: {sum(infer_times)/len(infer_times):.2f} ms")
print(f"Среднее E2E Latency:     {sum(latencies)/len(latencies):.2f} ms")
