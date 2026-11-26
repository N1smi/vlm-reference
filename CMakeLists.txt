cmake_minimum_required(VERSION 3.20)
project(vlm_reference CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenVINO REQUIRED COMPONENTS Runtime)
find_package(OpenVINOGenAI REQUIRED)

add_executable(vlm_runner src/vlm-reference.cpp)

target_link_libraries(vlm_runner PRIVATE
        openvino::runtime
        openvino::genai
)