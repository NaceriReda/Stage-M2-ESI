"""
LeNet-5 CPU Inference Benchmark
Uses ONNX Runtime on CPU
"""

import onnxruntime as ort
import numpy as np
import time
import json
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# =========================
# Configuration
# =========================
ONNX_MODEL_PATH = "lenet5.onnx"
N_WARMUP        = 10
N_RUNS          = 100
BATCH_SIZE      = 32
N_SAMPLES       = 1000

# =========================
# Load Test Data
# =========================
def get_test_loader():
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
    ])
    dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

# =========================
# Load ONNX Model (CPU)
# =========================
def load_model():
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 1   # single thread for fair latency measurement
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED

    session = ort.InferenceSession(
        ONNX_MODEL_PATH,
        sess_options=session_options,
        providers=['CPUExecutionProvider']
    )

    print(f"  Model loaded: {ONNX_MODEL_PATH}")
    print(f"  Provider    : {session.get_providers()}")
    return session

# =========================
# Collect Test Samples
# =========================
def collect_samples(loader):
    images_list, labels_list = [], []
    for imgs, lbls in loader:
        images_list.append(imgs.numpy())
        labels_list.append(lbls.numpy())
        if len(images_list) * BATCH_SIZE >= N_SAMPLES:
            break
    images = np.concatenate(images_list)[:N_SAMPLES]
    labels = np.concatenate(labels_list)[:N_SAMPLES]
    return images, labels

# =========================
# Benchmark
# =========================
def benchmark(session, images, labels):
    input_name  = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    # ---- Warm-up ----
    single = images[:1]
    for _ in range(N_WARMUP):
        session.run([output_name], {input_name: single})

    # ---- Single-image latency ----
    latencies = []
    for _ in range(N_RUNS):
        t0 = time.perf_counter()
        session.run([output_name], {input_name: single})
        latencies.append((time.perf_counter() - t0) * 1000)

    # ---- Accuracy ----
    correct, total = 0, 0
    for i in range(0, N_SAMPLES, BATCH_SIZE):
        batch_imgs = images[i:i+BATCH_SIZE]
        batch_lbls = labels[i:i+BATCH_SIZE]
        logits     = session.run([output_name], {input_name: batch_imgs})[0]
        preds      = np.argmax(logits, axis=1)
        correct   += (preds == batch_lbls).sum()
        total     += len(batch_lbls)

    # ---- Throughput ----
    t_start = time.perf_counter()
    for i in range(0, N_SAMPLES, BATCH_SIZE):
        session.run([output_name], {input_name: images[i:i+BATCH_SIZE]})
    throughput = N_SAMPLES / (time.perf_counter() - t_start)

    return {
        "backend":                  "CPU (FP32)",
        "accuracy":                 correct / total,
        "latency_mean_ms":          np.mean(latencies),
        "latency_p50_ms":           np.percentile(latencies, 50),
        "latency_p95_ms":           np.percentile(latencies, 95),
        "latency_p99_ms":           np.percentile(latencies, 99),
        "latency_min_ms":           np.min(latencies),
        "latency_max_ms":           np.max(latencies),
        "throughput_img_per_sec":   throughput,
    }

# =========================
# Main
# =========================
def main():
    print("=" * 55)
    print("  LeNet-5 CPU Inference Benchmark")
    print("=" * 55)

    loader         = get_test_loader()
    images, labels = collect_samples(loader)
    session        = load_model()
    results        = benchmark(session, images, labels)

    print(f"\n  Accuracy        : {results['accuracy']*100:.2f}%")
    print(f"  Latency (mean)  : {results['latency_mean_ms']:.3f} ms")
    print(f"  Latency (p50)   : {results['latency_p50_ms']:.3f} ms")
    print(f"  Latency (p95)   : {results['latency_p95_ms']:.3f} ms")
    print(f"  Latency (p99)   : {results['latency_p99_ms']:.3f} ms")
    print(f"  Latency (min)   : {results['latency_min_ms']:.3f} ms")
    print(f"  Latency (max)   : {results['latency_max_ms']:.3f} ms")
    print(f"  Throughput      : {results['throughput_img_per_sec']:.1f} img/s")

    with open("results_cpu.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved to: results_cpu.json")

if __name__ == "__main__":
    main()
