"""
LeNet-5 TensorRT Inference Benchmark
Uses ONNX Runtime with TensorrtExecutionProvider (FP32 and FP16)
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
# Load ONNX Model (TensorRT)
# =========================
def load_model(fp16=False):
    cache_dir = "./trt_cache"
    import os
    os.makedirs(cache_dir, exist_ok=True)

    trt_provider_options = {
        'device_id':                0,
        'trt_engine_cache_enable':  True,
        'trt_engine_cache_path':    cache_dir,
        'trt_fp16_enable':          fp16,
    }

    providers = [
        ('TensorrtExecutionProvider', trt_provider_options),
        ('CUDAExecutionProvider',     {'device_id': 0}),
        'CPUExecutionProvider',
    ]

    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED

    session = ort.InferenceSession(
        ONNX_MODEL_PATH,
        sess_options=session_options,
        providers=providers
    )

    precision = "FP16" if fp16 else "FP32"
    print(f"  Model loaded  : {ONNX_MODEL_PATH}")
    print(f"  Precision     : {precision}")
    print(f"  Active providers: {session.get_providers()}")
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
def benchmark(session, images, labels, label):
    input_name  = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    single      = images[:1]

    # ---- Warm-up ----
    # First runs trigger TensorRT engine build — can take 30-60s on first ever run
    print(f"  Warming up (first run builds TensorRT engine, may take ~60s)...")
    for _ in range(N_WARMUP):
        session.run([output_name], {input_name: single})
    print(f"  Warm-up done ✓")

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
        "backend":                  label,
        "accuracy":                 correct / total,
        "latency_mean_ms":          float(np.mean(latencies)),
        "latency_p50_ms":           float(np.percentile(latencies, 50)),
        "latency_p95_ms":           float(np.percentile(latencies, 95)),
        "latency_p99_ms":           float(np.percentile(latencies, 99)),
        "latency_min_ms":           float(np.min(latencies)),
        "latency_max_ms":           float(np.max(latencies)),
        "throughput_img_per_sec":   throughput,
    }

# =========================
# Print Results
# =========================
def print_results(results):
    print(f"\n  Backend         : {results['backend']}")
    print(f"  Accuracy        : {results['accuracy']*100:.2f}%")
    print(f"  Latency (mean)  : {results['latency_mean_ms']:.3f} ms")
    print(f"  Latency (p50)   : {results['latency_p50_ms']:.3f} ms")
    print(f"  Latency (p95)   : {results['latency_p95_ms']:.3f} ms")
    print(f"  Latency (p99)   : {results['latency_p99_ms']:.3f} ms")
    print(f"  Latency (min)   : {results['latency_min_ms']:.3f} ms")
    print(f"  Latency (max)   : {results['latency_max_ms']:.3f} ms")
    print(f"  Throughput      : {results['throughput_img_per_sec']:.1f} img/s")

# =========================
# Main
# =========================
def main():
    print("=" * 55)
    print("  LeNet-5 TensorRT Inference Benchmark")
    print("=" * 55)

    loader         = get_test_loader()
    images, labels = collect_samples(loader)
    all_results    = []

    # ---- TensorRT FP32 ----
    print("\n--- TensorRT FP32 ---")
    session_fp32 = load_model(fp16=False)
    r_fp32       = benchmark(session_fp32, images, labels, label="TensorRT (FP32)")
    print_results(r_fp32)
    all_results.append(r_fp32)

    # ---- TensorRT FP16 ----
    print("\n--- TensorRT FP16 ---")
    session_fp16 = load_model(fp16=True)
    r_fp16       = benchmark(session_fp16, images, labels, label="TensorRT (FP16)")
    print_results(r_fp16)
    all_results.append(r_fp16)

    # ---- Save results ----
    with open("results_tensorrt.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  Results saved to: results_tensorrt.json")

if __name__ == "__main__":
    main()
