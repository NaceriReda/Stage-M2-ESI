"""
LeNet-5 GPU Inference Benchmark
Uses ONNX Runtime with CUDA Execution Provider
"""

import onnxruntime as ort
import numpy as np
import time
import json
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch

# =========================
# Configuration
# =========================
ONNX_MODEL_PATH = "lenet5.onnx"
N_WARMUP        = 20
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
# Load ONNX Model (GPU)
# =========================
def load_model():
    if 'CUDAExecutionProvider' not in ort.get_available_providers():
        raise RuntimeError(
            "CUDAExecutionProvider not available.\n"
            "Make sure onnxruntime-gpu is installed: pip install onnxruntime-gpu"
        )

    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED

    cuda_provider_options = {
        "device_id": 0,
        "arena_extend_strategy": "kNextPowerOfTwo",
        "cudnn_conv_algo_search": "EXHAUSTIVE",
        "do_copy_in_default_stream": True,
    }

    session = ort.InferenceSession(
        ONNX_MODEL_PATH,
        sess_options=session_options,
        providers=[('CUDAExecutionProvider', cuda_provider_options), 'CPUExecutionProvider']
    )

    print(f"  Model loaded: {ONNX_MODEL_PATH}")
    print(f"  Provider    : {session.get_providers()}")
    print(f"  GPU         : {torch.cuda.get_device_name(0)}")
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
# GPU Sync Helper
# =========================
def cuda_sync():
    torch.cuda.synchronize()

# =========================
# Benchmark
# =========================
def benchmark(session, images, labels):
    input_name  = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    single      = images[:1]

    # ---- Warm-up (important for GPU — first runs include kernel compilation) ----
    for _ in range(N_WARMUP):
        session.run([output_name], {input_name: single})
    cuda_sync()

    # ---- Single-image latency ----
    latencies = []
    for _ in range(N_RUNS):
        cuda_sync()
        t0 = time.perf_counter()
        session.run([output_name], {input_name: single})
        cuda_sync()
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
    cuda_sync()
    t_start = time.perf_counter()
    for i in range(0, N_SAMPLES, BATCH_SIZE):
        session.run([output_name], {input_name: images[i:i+BATCH_SIZE]})
    cuda_sync()
    throughput = N_SAMPLES / (time.perf_counter() - t_start)

    return {
        "backend":                  "GPU CUDA (FP32)",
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
    print("  LeNet-5 GPU Inference Benchmark")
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

    with open("results_gpu.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved to: results_gpu.json")

if __name__ == "__main__":
    main()
