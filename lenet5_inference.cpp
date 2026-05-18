#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#include <onnxruntime_cxx_api.h>
#include <iostream>
#include <vector>
#include <algorithm>
#include <string>
#include <chrono>

// Load PNG, convert to float32, resize to 32x32, normalize like MNIST
std::vector<float> load_png(const std::string& path) {
    int width, height, channels;
    unsigned char* data = stbi_load(path.c_str(), &width, &height, &channels, 1); // force grayscale
    if (!data)
        throw std::runtime_error("Failed to load image: " + path);

    std::cout << "Image size: " << width << "x" << height << " channels: " << channels << "\n";

    // Resize to 32x32 using nearest neighbour
    const int TARGET = 32;
    std::vector<float> resized(TARGET * TARGET);
    for (int y = 0; y < TARGET; ++y) {
        for (int x = 0; x < TARGET; ++x) {
            int src_x = x * width  / TARGET;
            int src_y = y * height / TARGET;
            unsigned char pixel = data[src_y * width + src_x];

            // Normalize same as training: (pixel/255 - 0.1307) / 0.3081
            resized[y * TARGET + x] = (pixel / 255.0f - 0.1307f) / 0.3081f;
        }
    }

    stbi_image_free(data);
    return resized;
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: ./lenet5_inference <image.png>\n";
        return 1;
    }

    std::string image_path = argv[1];

    // 1. Environment
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "lenet5");
    Ort::SessionOptions session_options;
    session_options.SetIntraOpNumThreads(1);
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);

    // 2. CUDA provider
    OrtCUDAProviderOptionsV2* cuda_opts;
    Ort::GetApi().CreateCUDAProviderOptions(&cuda_opts);
    session_options.AppendExecutionProvider_CUDA_V2(*cuda_opts);
    Ort::GetApi().ReleaseCUDAProviderOptions(cuda_opts);

    // 3. TensorRT provider
	OrtTensorRTProviderOptionsV2* trt_opts;
	Ort::GetApi().CreateTensorRTProviderOptions(&trt_opts);

// Add these options
	std::vector<const char*> keys = {
	    "trt_engine_cache_enable",
	    "trt_engine_cache_path",
	    "trt_fp16_enable"
	};
	std::vector<const char*> values = {
	    "1",
	    "./trt_cache",   // make sure this folder exists
	    "0"
	};

	Ort::GetApi().UpdateTensorRTProviderOptions(
	    trt_opts,
	    keys.data(),
	    values.data(),
	    keys.size()
	);

	session_options.AppendExecutionProvider_TensorRT_V2(*trt_opts);
	Ort::GetApi().ReleaseTensorRTProviderOptions(trt_opts);
    // 4. Load model
    const char* model_path = "lenet5.onnx";
    Ort::Session session(env, model_path, session_options);

    // 5. Get input/output names
    Ort::AllocatorWithDefaultOptions allocator;
    auto input_name_ptr  = session.GetInputNameAllocated(0, allocator);
    auto output_name_ptr = session.GetOutputNameAllocated(0, allocator);
    const char* input_name  = input_name_ptr.get();
    const char* output_name = output_name_ptr.get();

    // 6. Load and preprocess image
    std::vector<float> input_data = load_png(image_path);

    // 7. Create input tensor
    std::vector<int64_t> input_shape = {1, 1, 32, 32};
    auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info,
        input_data.data(), input_data.size(),
        input_shape.data(), input_shape.size()
    );

    // 8. Run inference
    auto start = std::chrono::high_resolution_clock::now();
    auto output_tensors = session.Run(
        Ort::RunOptions{nullptr},
        &input_name, &input_tensor, 1,
        &output_name, 1
    );
    auto end = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(end - start).count();

    //9. Results
    float* logits = output_tensors[0].GetTensorMutableData<float>();
    int64_t num_classes = output_tensors[0]
        .GetTensorTypeAndShapeInfo().GetShape()[1];

    int predicted = std::distance(
        logits,
        std::max_element(logits, logits + num_classes)
    );

    std::cout << "\nLogits: ";
    for (int i = 0; i < num_classes; ++i)
        std::cout << "[" << i << "]=" << logits[i] << " ";
    std::cout << "\n\nPredicted digit: " << predicted << "\n";
    std::cout << "Inference time : " << ms << " ms\n";

    return 0;
}
