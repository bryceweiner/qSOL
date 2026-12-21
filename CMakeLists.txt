cmake_minimum_required(VERSION 3.24)
project(QwenSOL LANGUAGES C CXX ASM)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(QSOL_ENABLE_LLM "Build with native llama.cpp Gemma-4-E4B engine" ON)
option(QSOL_ENABLE_YELLOWSTONE "Enable optional Phase 3b Yellowstone gRPC adapter" OFF)
option(QSOL_BUILD_TESTS "Build CTest unit and integration suite" ON)
set(QSOL_LLM_BACKEND "auto" CACHE STRING "LLM backend: auto|metal|vulkan|rocm|cuda|cpu")

find_package(Threads REQUIRED)
find_package(OpenSSL REQUIRED)
find_package(SQLite3 REQUIRED)

# 1. Build vendored blst (BLS12-381 for Alpenglow BlockFinalizationCert)
set(BLST_DIR "${CMAKE_SOURCE_DIR}/third_party/blst")
set(BLST_LIB "${BLST_DIR}/libblst.a")
add_custom_command(
    OUTPUT "${BLST_LIB}"
    COMMAND "${CMAKE_SOURCE_DIR}/third_party/blst/build.sh"
    WORKING_DIRECTORY "${BLST_DIR}"
    COMMENT "Building third_party/blst static library"
)
add_custom_target(qsol_blst_build DEPENDS "${BLST_LIB}")
add_library(blst STATIC IMPORTED GLOBAL)
set_target_properties(blst PROPERTIES IMPORTED_LOCATION "${BLST_LIB}")
add_dependencies(blst qsol_blst_build)

# 2. Build thin Rust staticlib crates/qsol-svm (Agave 4.5.1 sBPF v3 + v0/v1 tx + shred/footer + IDL)
set(QSOL_SVM_MANIFEST "${CMAKE_SOURCE_DIR}/crates/qsol-svm/Cargo.toml")
set(QSOL_SVM_LIB "${CMAKE_SOURCE_DIR}/crates/qsol-svm/target/release/libqsol_svm.a")
file(GLOB_RECURSE QSOL_SVM_SOURCES
    "${CMAKE_SOURCE_DIR}/crates/qsol-svm/src/*.rs"
    "${CMAKE_SOURCE_DIR}/crates/qsol-svm/Cargo.toml"
)
add_custom_command(
    OUTPUT "${QSOL_SVM_LIB}"
    COMMAND cargo build --release --manifest-path "${QSOL_SVM_MANIFEST}"
    DEPENDS ${QSOL_SVM_SOURCES}
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    COMMENT "Building Rust libqsol_svm.a (Agave 4.5.1)"
    USES_TERMINAL
)
add_custom_target(qsol_svm_build ALL DEPENDS "${QSOL_SVM_LIB}")
add_library(qsol_svm_ffi STATIC IMPORTED GLOBAL)
set_target_properties(qsol_svm_ffi PROPERTIES IMPORTED_LOCATION "${QSOL_SVM_LIB}")
add_dependencies(qsol_svm_ffi qsol_svm_build)

# 3. Optional native llama.cpp (Metal / Vulkan / ROCm gfx1151 / best-effort CUDA / CPU)
if(QSOL_ENABLE_LLM)
    set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    add_subdirectory("${CMAKE_SOURCE_DIR}/third_party/llama.cpp" "${CMAKE_BINARY_DIR}/llama.cpp" EXCLUDE_FROM_ALL)
endif()

# 4. Core C++20 static library
add_library(qsol_core STATIC
    src/core/encoding.cpp
    src/core/config.cpp
    src/core/http_client.cpp
    src/consensus/consensus.cpp
    src/store/store.cpp
    src/runtime/runtime.cpp
    src/source/source.cpp
    src/relay/relay.cpp
    src/relay/turbine_ingest.cpp
    src/relay/gossip_client.cpp
    src/api/api_server.cpp
    src/llm/agent_safety.cpp
    src/llm/llm_engine.cpp
    src/diff/diff.cpp
)

target_include_directories(qsol_core PUBLIC
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src"
    "${CMAKE_SOURCE_DIR}/third_party/blst/bindings"
    "${CMAKE_SOURCE_DIR}/third_party"
)

target_link_libraries(qsol_core PUBLIC
    blst
    qsol_svm_ffi
    SQLite::SQLite3
    OpenSSL::SSL
    OpenSSL::Crypto
    Threads::Threads
)

if(APPLE)
    target_link_libraries(qsol_core PUBLIC
        "-framework Security"
        "-framework CoreFoundation"
        "-framework SystemConfiguration"
    )
elseif(UNIX)
    target_link_libraries(qsol_core PUBLIC dl m)
endif()

if(QSOL_ENABLE_LLM)
    target_compile_definitions(qsol_core PUBLIC QSOL_HAS_LLAMA=1)
    target_include_directories(qsol_core PUBLIC
        "${CMAKE_SOURCE_DIR}/third_party/llama.cpp/include"
        "${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml/include"
    )
    target_link_libraries(qsol_core PUBLIC llama ggml)
    if(QSOL_LLM_BACKEND STREQUAL "metal" OR (QSOL_LLM_BACKEND STREQUAL "auto" AND APPLE))
        target_compile_definitions(qsol_core PUBLIC QSOL_BACKEND_METAL=1)
    elseif(QSOL_LLM_BACKEND STREQUAL "vulkan")
        target_compile_definitions(qsol_core PUBLIC QSOL_BACKEND_VULKAN=1)
    elseif(QSOL_LLM_BACKEND STREQUAL "rocm")
        target_compile_definitions(qsol_core PUBLIC QSOL_BACKEND_ROCM=1)
    elseif(QSOL_LLM_BACKEND STREQUAL "cuda")
        target_compile_definitions(qsol_core PUBLIC QSOL_BACKEND_CUDA=1)
    endif()
endif()

# 5. Executables: qsol (developer light node) and qsol-relay (self-hostable stateless relay)
add_executable(qsol src/cli/qsol_main.cpp)
target_link_libraries(qsol PRIVATE qsol_core)

add_executable(qsol-relay src/cli/qsol_relay_main.cpp)
target_link_libraries(qsol-relay PRIVATE qsol_core)

# 6. Tests
if(QSOL_BUILD_TESTS)
    enable_testing()
    add_executable(qsol_tests tests/qsol_tests.cpp)
    target_link_libraries(qsol_tests PRIVATE qsol_core)
    add_test(NAME qsol_unit_and_integration COMMAND qsol_tests)

    if(QSOL_ENABLE_LLM)
        add_executable(qsol_llm_metal_test tests/qsol_llm_metal_test.cpp)
        target_link_libraries(qsol_llm_metal_test PRIVATE qsol_core)
        if(EXISTS "${CMAKE_SOURCE_DIR}/models/gemma-4-E4B-qsol-v18-Q6_K.gguf")
            add_test(NAME qsol_llm_live_test
                     COMMAND qsol_llm_metal_test "${CMAKE_SOURCE_DIR}/models/gemma-4-E4B-qsol-v18-Q6_K.gguf")
        endif()
    endif()
endif()
