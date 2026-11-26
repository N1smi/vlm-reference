# OpenVINO GenAI VLM reference

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)
[![Fixture License: Unsplash](https://img.shields.io/badge/Fixture-Unsplash_License-111111.svg?logo=unsplash)](https://unsplash.com/license)

C++ VLM reference runner built with OpenVINO GenAI on Android ARM64 for evaluating VLM models.

## Repository Structure

| Path | Description |
| :--- | :--- |
| `src/vlm-reference.cpp` | Native C++ runner invoking `ov::genai::VLMPipeline`. |
| `CMakeLists.txt` | Cross-compilation build configuration targeting Android `arm64-v8a`. |
| `run_all.py` | Single-command test orchestrator running the negative model-path check and executing all model × image pairs on the target device. |
| `environment_manifest.json` | Recorded model revisions, INT4 export parameters, OpenVINO / GenAI / Tokenizers versions, and target OS/ABI. |
| `fixtures/fixture_objects.png`<br>`fixtures/fixture_objects.raw` | Multi-object test image. |
| `fixtures/fixture_text.png`<br>`fixtures/fixture_text.raw` | Text recognition test image displaying `"Kotlin JNI"`. |
| `fixtures/fixtures_manifest.json` | Fixed prompts, image resolutions, and source attribution. |
| `fixtures/input_manifest.json` | Exact raw tensor metadata (`image_id`, SHA-256 checksums, `dtype`, `shape`, `channel_order`, `strides`, and `byte_length`). |
| `reference_outputs.json` | Exact native responses and generated `token_ids` captured on the target device. |

## Supported Models
- `Qwen/Qwen3-VL-2B-Instruct`
- `OpenGVLab/InternVL3-1B`

## Prerequisites

* **CMake** (`>= 3.16`) and **Android NDK** (`r28c+`).
* **OpenVINO Runtime, OpenVINO GenAI, and OpenVINO Tokenizers** cross-compiled for Android `arm64-v8a`.
* **Python 3** (`>= 3.10`).
* **Android device** `arm64-v8a`.
* **12 GB RAM minimum** to run `Qwen/Qwen3-VL-2B-Instruct` without out-of-memory termination.

## Build & Run

### 1. Cross-Compile for Android

```bash
mkdir -p build && cd build
cmake .. \
  -DCMAKE_TOOLCHAIN_FILE=/path/to/android-ndk/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-28 \
  -DOpenVINO_DIR=/path/to/openvino-android/runtime/cmake \
  -DOpenVINOGenAI_DIR=/path/to/openvino-android/runtime/cmake
cmake --build . -j$(nproc)
cd ..
```

### 2. Deploy to Target Device

Create the working directories on the Android device and push the compiled runner and test fixtures from this repository:

```bash
adb shell mkdir -p /data/local/tmp/vlm_test/lib /data/local/tmp/vlm_test/models /data/local/tmp/vlm_test/fixtures
adb push build/vlm_runner /data/local/tmp/vlm_test/
adb push fixtures/. /data/local/tmp/vlm_test/fixtures/
adb shell chmod +x /data/local/tmp/vlm_test/vlm_runner
```

Since OpenVINO libs and exported models are not tracked in Git, copy your own builds into the target directories (via adb push) before running the tests:
- `/data/local/tmp/vlm_test/lib/` - your cross-compiled arm64-v8a shared libraries
- `/data/local/tmp/vlm_test/models/` - your exported INT4 models

### 3. Single-Command Execution

Run the negative model-path diagnostic check and all four model × image inference runs to generate reference_outputs.json:

```bash
python3 run_all.py
```

## Image Ownership Contract

This contract defines the pixel buffer layout, ownership lifetime, and copy boundaries between the caller and `ov::genai::VLMPipeline`:

1. **Image Decoding & Layout**
   - Decoding is performed on the caller side prior to native inference (generating `.raw` fixtures).
   - The input buffer must be a contiguous, tightly packed `uint8` array in **RGB** channel order
     and **HWC** layout (`[height, width, 3]`) with zero row padding (`stride_H = width * 3`, `stride_W = 3`, `stride_C = 1`), this buffer is described in `fixtures/input_manifest.json`.
2. **Passing Pixels to `VLMPipeline`**
   - Native code loads the raw bytes into a caller-managed contiguous buffer (`std::vector<uint8_t>`) and wraps the pointer in a non-owning `ov::Tensor`:
     ```cpp
     ov::Tensor image_tensor(ov::element::u8, {1, height, width, 3}, raw_pixels.data());
     auto result = pipeline.generate(prompt, std::vector<ov::Tensor>{image_tensor}, config, std::monostate{});
     ```
   - The tensor is passed to `ov::genai::VLMPipeline::generate()`.
3. **Ownership & End of Native Access**
   - **Caller ownership:** Constructing `ov::Tensor` over an external pointer does not transfer memory ownership; OpenVINO never frees or reallocates the caller's buffer.
   - **Synchronous lifetime boundary:** `VLMPipeline::generate()` consumes and preprocesses the input `ov::Tensor` synchronously before returning.
     Native read access to the caller's pixel buffer ends completely once `generate()` returns, allowing the caller to safely release or reuse the memory.
4. **Copy Boundaries**
   - **Caller preparation copy:** Reading `.raw` bytes from disk into RAM.
   - **Internal OpenVINO copies:** Inside `generate()`,
     OpenVINO copies the pixels into its own internal buffers to resize the image, normalize values, and convert `uint8` bytes into floating-point tensors for the model.

## License

This project and the synthetic `fixture_text` image are licensed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). The `fixture_objects` image (`photo-1517842645767-c639042777db`) is governed by the [Unsplash License](https://unsplash.com/license).
