#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <filesystem>
#include <cstdlib>

#include <openvino/genai/visual_language/pipeline.hpp>

namespace fs = std::filesystem;

std::vector<uint8_t> read_raw_bytes(const std::string& path, size_t expected_size) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "[ERROR] Cannot open raw file: " << path << std::endl;
        std::exit(2);
    }
    std::vector<uint8_t> buffer(expected_size);
    file.read(reinterpret_cast<char*>(buffer.data()), expected_size);
    if (file.gcount() != static_cast<std::streamsize>(expected_size)) {
        std::cerr << "[ERROR] Unexpected file size for " << path
                  << ": expected " << expected_size
                  << ", read " << file.gcount() << std::endl;
        std::exit(2);
    }
    return buffer;
}

std::string escape_json(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out += c;
    }
    return out;
}

int main(int argc, char* argv[]) {
    if (argc < 7) {
        std::cerr << "Usage: " << argv[0]
                  << " <model_dir> <raw_image_path> <height> <width> <image_id> <prompt>\n";
        return 1;
    }

    std::string model_dir = argv[1];
    std::string raw_path = argv[2];
    size_t height = std::stoul(argv[3]);
    size_t width = std::stoul(argv[4]);
    std::string image_id = argv[5];
    std::string prompt = argv[6];

    if (!fs::exists(model_dir) || !fs::is_directory(model_dir)) {
        std::cerr << "[DIAGNOSTIC ERROR] Target model directory does not exist or is not a directory: "
                  << model_dir << std::endl;
        return 1;
    }

    size_t byte_length = height * width * 3;
    std::vector<uint8_t> raw_pixels = read_raw_bytes(raw_path, byte_length);

    ov::Shape shape = {1, height, width, 3};
    ov::Tensor image_tensor(ov::element::u8, shape, raw_pixels.data());

    try {
        std::cerr << "[STAGE 1] Configuring properties..." << std::endl;
        ov::AnyMap properties = {
                ov::enable_mmap(true),
                ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY)
        };

        std::cerr << "[STAGE 2] Initializing VLMPipeline (loading model to RAM)..." << std::endl;
        ov::genai::VLMPipeline pipeline(model_dir, "CPU", properties);

        std::cerr << "[STAGE 3] Pipeline loaded. Preparing generation..." << std::endl;
        ov::genai::GenerationConfig config;
        config.max_new_tokens = 32;
        config.do_sample = false;

        std::cerr << "[STAGE 4] Running generate()..." << std::endl;
        auto result = pipeline.generate(prompt, std::vector<ov::Tensor>{image_tensor}, config, std::monostate{});

        std::cerr << "[STAGE 5] Generation complete. Encoding tokens..." << std::endl;
        std::string response_text = result.texts.empty() ? "" : result.texts[0];

        auto tokenizer = pipeline.get_tokenizer();
        ov::Tensor token_tensor = tokenizer.encode(response_text).input_ids;
        const int64_t* tokens_ptr = token_tensor.data<int64_t>();
        size_t token_count = token_tensor.get_size();

        std::cout << "{\n";
        std::cout << "  \"model\": \"" << escape_json(model_dir) << "\",\n";
        std::cout << "  \"image_id\": \"" << escape_json(image_id) << "\",\n";
        std::cout << "  \"prompt\": \"" << escape_json(prompt) << "\",\n";
        std::cout << "  \"effective_parameters\": {\n";
        std::cout << "    \"max_new_tokens\": 32,\n";
        std::cout << "    \"do_sample\": false,\n";
        std::cout << "    \"strategy\": \"greedy\"\n";
        std::cout << "  },\n";
        std::cout << "  \"response\": \"" << escape_json(response_text) << "\",\n";
        
        std::cout << "  \"token_ids\": [";

        for (size_t i = 0; i < token_count; ++i) {
            std::cout << tokens_ptr[i];
            if (i + 1 < token_count) {
                std::cout << ", ";
            }
        }
        std::cout << "]\n";
        std::cout << "}\n";

    } catch (const std::bad_alloc& e) {
        std::cerr << "[OOM ERROR] Out of memory (std::bad_alloc) during execution: " << e.what() << std::endl;
        return 3;
    } catch (const std::exception& e) {
        std::cerr << "[RUNTIME ERROR] OpenVINO GenAI execution failed (" << typeid(e).name() << "): " << e.what() << std::endl;
        return 2;
    }
    return 0;
}