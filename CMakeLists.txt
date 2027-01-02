cmake_minimum_required(VERSION 3.16)

project(LiteNPU
  VERSION 0.1.0
  DESCRIPTION "C++ ABI-compatible NPU and LLM inference framework built on lite-com for Qualcomm Hexagon HTP"
  LANGUAGES C CXX
)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(FetchContent)

option(LITENPU_BUILD_SHARED "Build litenpu as a shared library" ON)
option(LITENPU_BUILD_TESTS "Build lite-npu unit and integration tests" ${PROJECT_IS_TOP_LEVEL})
option(LITENPU_BUILD_EXAMPLES "Build lite-npu CLI example" ${PROJECT_IS_TOP_LEVEL})
option(LITENPU_BUILD_SERVER "Build litenpu_server, an HTTP server" ${PROJECT_IS_TOP_LEVEL})
option(LITENPU_BUILD_HEXAGON_SKEL "Build Hexagon DSP skeleton (requires HEXAGON_SDK_ROOT)" OFF)

# On Windows, place all DLLs (including fetched xpcom.dll) and executables in one directory
# so test binaries and the CLI find their shared dependencies without PATH tweaks.
if(WIN32 AND PROJECT_IS_TOP_LEVEL)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
  set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()

# Ensure lite-com builds as a shared library so liblitenpu.so and dynamic plugins
# share one unified COM runtime.
set(XPCOM_BUILD_SHARED ON CACHE BOOL "Build lite-com shared library" FORCE)
set(XPCOM_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(XPCOM_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../lite-com/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_LITE_COM)
  message(STATUS "lite-npu: using sibling lite-com at ${CMAKE_CURRENT_SOURCE_DIR}/../lite-com")
  set(FETCHCONTENT_SOURCE_DIR_LITE_COM "${CMAKE_CURRENT_SOURCE_DIR}/../lite-com" CACHE PATH "" FORCE)
endif()

FetchContent_Declare(
  lite_com
  GIT_REPOSITORY https://github.com/ngyihsin/lite-com.git
  GIT_TAG main
)
FetchContent_MakeAvailable(lite_com)

# Find Python3 in this scope (FetchContent_MakeAvailable runs lite-com in a child scope).
find_package(Python3 COMPONENTS Interpreter REQUIRED)

if(MSVC)
  add_compile_options(/utf-8)
endif()

# Generate ABI-stable C++17 COM interfaces from idl/litenpu.xpidl.
xpcom_generate_idl(
  TARGET litenpu_idl
  IDLS "${CMAKE_CURRENT_SOURCE_DIR}/idl/litenpu.xpidl"
)
set_target_properties(litenpu_idl PROPERTIES
  INTERFACE_INCLUDE_DIRECTORIES
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/xpcom_idl_litenpu_idl>;$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>;$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)

if(LITENPU_BUILD_SHARED)
  set(_litenpu_lib_type SHARED)
else()
  set(_litenpu_lib_type STATIC)
endif()

set(LITENPU_QUANT_SOURCES
  src/core/quant.cpp
  src/core/quant_iq_tables.cpp
  src/core/quant_encode_k.cpp
  src/core/quant_encode_weighted.cpp
)

# Fused multiply-add would make the encoders write slightly different files on different processors.
if(NOT MSVC)
  set_property(SOURCE src/core/quant.cpp src/core/quant_encode_k.cpp src/core/quant_encode_weighted.cpp
    APPEND PROPERTY COMPILE_OPTIONS -ffp-contract=off)
endif()
set(LITENPU_KERNEL_SOURCES
  src/core/cpu_kernels.cpp
  src/core/recurrent_kernels.cpp
  src/core/thread_pool.cpp
)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64)$" AND CMAKE_SIZEOF_VOID_P EQUAL 8)
  list(APPEND LITENPU_QUANT_SOURCES src/core/quant_simd_avx2.cpp)
  set_source_files_properties(src/core/quant.cpp PROPERTIES
    COMPILE_DEFINITIONS "LITENPU_HAS_AVX2_DISPATCH=1"
  )
  if(MSVC)
    set_source_files_properties(src/core/quant_simd_avx2.cpp PROPERTIES
      COMPILE_OPTIONS "/arch:AVX2"
    )
  else()
    set_source_files_properties(src/core/quant_simd_avx2.cpp PROPERTIES
      COMPILE_OPTIONS "-mavx2;-mfma;-mf16c"
    )
  endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$" AND CMAKE_SYSTEM_NAME MATCHES "^(Linux|Android|Darwin)$")
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag("-march=armv8.2-a+dotprod" LITENPU_HAS_DOTPROD_FLAG)
  if(LITENPU_HAS_DOTPROD_FLAG)
    list(APPEND LITENPU_QUANT_SOURCES src/core/quant_int8_neon_dotprod.cpp)
    set_source_files_properties(src/core/quant_int8_neon_dotprod.cpp PROPERTIES
      COMPILE_OPTIONS "-march=armv8.2-a+dotprod"
    )
    set_source_files_properties(src/core/quant.cpp PROPERTIES
      COMPILE_DEFINITIONS "LITENPU_HAS_DOTPROD_DISPATCH=1"
    )
  endif()
endif()

add_library(litenpu ${_litenpu_lib_type}
  ${LITENPU_QUANT_SOURCES}
  ${LITENPU_KERNEL_SOURCES}
  src/core/cpu_backend.cpp
  src/core/runtime.cpp
  src/qnn/qnn_engine.cpp
  src/llm/architecture.cpp
  src/llm/gguf.cpp
  src/llm/pre_tokenizer.cpp
  src/llm/unicode.cpp
  src/llm/tokenizer.cpp
  src/llm/chat_prompt.cpp
  src/llm/chat_reply.cpp
  src/llm/chat_template.cpp
  src/llm/jinja.cpp
  src/llm/json.cpp
  src/llm/sampler.cpp
  src/llm/sampler_chain.cpp
  src/llm/drafter.cpp
  src/llm/grammar.cpp
  src/llm/json_schema.cpp
  src/llm/tool_grammar.cpp
  src/llm/schema_pattern.cpp
  src/llm/kv_cells.cpp
  src/llm/llama_engine.cpp
  src/llm/recurrent.cpp
)
add_library(litenpu::litenpu ALIAS litenpu)

target_compile_features(litenpu PUBLIC cxx_std_17)
set_target_properties(litenpu PROPERTIES
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
  POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
  VERSION ${PROJECT_VERSION}
  SOVERSION ${PROJECT_VERSION_MAJOR}
)

if(LITENPU_BUILD_SHARED)
  target_compile_definitions(litenpu
    PUBLIC LITENPU_SHARED_BUILD
    PRIVATE LITENPU_BUILDING_LIB
  )
endif()

target_include_directories(litenpu
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_link_libraries(litenpu
  PUBLIC
    xpcom::xpcom
    litenpu_idl
  PRIVATE
    $<$<BOOL:${CMAKE_DL_LIBS}>:${CMAKE_DL_LIBS}>
)

if(MSVC)
  target_compile_options(litenpu PRIVATE /W4)
else()
  target_compile_options(litenpu PRIVATE -Wall -Wextra -Wpedantic)
endif()

# ---------------------------------------------------------------------------
# Dynamic Qualcomm Hexagon HTP backend plugin (loaded via dlopen at runtime)
# Deliberately compiles quant/cpu_kernels/qnn_engine directly so zero non-COM
# C++ symbols cross the plugin .so boundary.
# ---------------------------------------------------------------------------
add_library(litenpu_hexagon_plugin MODULE
  src/hexagon/fastrpc_driver.cpp
  src/hexagon/htp_simulator.cpp
  src/hexagon/hexagon_plugin.cpp
  src/qnn/qnn_engine.cpp
  ${LITENPU_QUANT_SOURCES}
  ${LITENPU_KERNEL_SOURCES}
)

target_compile_features(litenpu_hexagon_plugin PRIVATE cxx_std_17)
set_target_properties(litenpu_hexagon_plugin PROPERTIES
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
  POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
)
target_include_directories(litenpu_hexagon_plugin PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_link_libraries(litenpu_hexagon_plugin PRIVATE
  xpcom::xpcom
  litenpu_idl
  $<$<BOOL:${CMAKE_DL_LIBS}>:${CMAKE_DL_LIBS}>
)
if(MSVC)
  target_compile_options(litenpu_hexagon_plugin PRIVATE /W4)
else()
  target_compile_options(litenpu_hexagon_plugin PRIVATE -Wall -Wextra -Wpedantic)
endif()

# ---------------------------------------------------------------------------
# Sample dynamically loadable QHPI Custom OpPackage plugin
# ---------------------------------------------------------------------------
add_library(litenpu_sample_qhpi_pkg MODULE
  examples/qhpi_custom_op/sample_qhpi_package.cpp
  ${LITENPU_QUANT_SOURCES}
)
target_compile_features(litenpu_sample_qhpi_pkg PRIVATE cxx_std_17)
set_target_properties(litenpu_sample_qhpi_pkg PROPERTIES
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
  POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
)
target_include_directories(litenpu_sample_qhpi_pkg PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_link_libraries(litenpu_sample_qhpi_pkg PRIVATE
  xpcom::xpcom
  litenpu_idl
)
if(MSVC)
  target_compile_options(litenpu_sample_qhpi_pkg PRIVATE /W4)
else()
  target_compile_options(litenpu_sample_qhpi_pkg PRIVATE -Wall -Wextra -Wpedantic)
endif()

# Optional Hexagon SDK DSP skeleton build.
if(LITENPU_BUILD_HEXAGON_SKEL)
  add_subdirectory(dsp)
endif()

# ---------------------------------------------------------------------------
# Install & find_package(LiteNPU) support
# ---------------------------------------------------------------------------
set(LITENPU_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/LiteNPU")

install(TARGETS litenpu litenpu_idl litenpu_hexagon_plugin litenpu_sample_qhpi_pkg
  EXPORT LiteNPUTargets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
)

install(DIRECTORY include/litenpu
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
)

install(FILES "${CMAKE_CURRENT_BINARY_DIR}/xpcom_idl_litenpu_idl/litenpu.hpp"
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
)

install(FILES THIRD_PARTY_NOTICES DESTINATION "${CMAKE_INSTALL_DOCDIR}")

install(EXPORT LiteNPUTargets
  FILE LiteNPUTargets.cmake
  NAMESPACE litenpu::
  DESTINATION "${LITENPU_INSTALL_CMAKEDIR}"
)

configure_package_config_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/LiteNPUConfig.cmake.in"
  "${CMAKE_CURRENT_BINARY_DIR}/LiteNPUConfig.cmake"
  INSTALL_DESTINATION "${LITENPU_INSTALL_CMAKEDIR}"
)

write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/LiteNPUConfigVersion.cmake"
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion
)

install(FILES
  "${CMAKE_CURRENT_BINARY_DIR}/LiteNPUConfig.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/LiteNPUConfigVersion.cmake"
  DESTINATION "${LITENPU_INSTALL_CMAKEDIR}"
)

# ---------------------------------------------------------------------------
# GGUF code for the programs and tests: the quantizer and the synthetic test models
# It is not in the litenpu library and does not use it, so no C++ standard library types cross that boundary.
# ---------------------------------------------------------------------------
if(LITENPU_BUILD_EXAMPLES OR LITENPU_BUILD_TESTS)
  find_package(Threads REQUIRED)
  add_library(litenpu_gguf_tools STATIC
    src/llm/gguf_quantize.cpp
    src/llm/importance_matrix.cpp
    src/llm/synthetic_gguf.cpp
    src/llm/architecture.cpp
    src/llm/gguf.cpp
    src/core/thread_pool.cpp
    ${LITENPU_QUANT_SOURCES}
  )
  target_compile_features(litenpu_gguf_tools PUBLIC cxx_std_17)
  set_target_properties(litenpu_gguf_tools PROPERTIES CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
  target_include_directories(litenpu_gguf_tools PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
  )
  target_link_libraries(litenpu_gguf_tools PUBLIC xpcom::xpcom Threads::Threads)
  if(MSVC)
    target_compile_options(litenpu_gguf_tools PRIVATE /W4)
  else()
    target_compile_options(litenpu_gguf_tools PRIVATE -Wall -Wextra -Wpedantic)
  endif()
endif()

# ---------------------------------------------------------------------------
# CLI Demo (llama.cpp-style frontend using ONLY the lite-com C++ ABI)
# ---------------------------------------------------------------------------
if(LITENPU_BUILD_EXAMPLES)
  add_executable(litenpu_cli examples/llama_npu_cli.cpp)
  target_link_libraries(litenpu_cli PRIVATE litenpu::litenpu litenpu_gguf_tools)
  target_compile_definitions(litenpu_cli PRIVATE
    LITENPU_HEXAGON_PLUGIN_PATH="$<TARGET_FILE:litenpu_hexagon_plugin>"
    LITENPU_SAMPLE_QHPI_PKG_PATH="$<TARGET_FILE:litenpu_sample_qhpi_pkg>"
  )
  add_dependencies(litenpu_cli litenpu_hexagon_plugin litenpu_sample_qhpi_pkg)
  if(MSVC)
    target_compile_options(litenpu_cli PRIVATE /W4)
  else()
    target_compile_options(litenpu_cli PRIVATE -Wall -Wextra -Wpedantic)
  endif()
endif()

# ---------------------------------------------------------------------------
# Offline quantizer (counterpart of llama-quantize)
# ---------------------------------------------------------------------------
if(LITENPU_BUILD_EXAMPLES)
  add_executable(litenpu_quantize examples/litenpu_quantize.cpp)
  target_link_libraries(litenpu_quantize PRIVATE litenpu_gguf_tools)
  if(MSVC)
    target_compile_options(litenpu_quantize PRIVATE /W4)
  else()
    target_compile_options(litenpu_quantize PRIVATE -Wall -Wextra -Wpedantic)
  endif()
endif()

# ---------------------------------------------------------------------------
# Measurements of speed and quality (like llama-bench and llama-perplexity)
# ---------------------------------------------------------------------------
if(LITENPU_BUILD_EXAMPLES)
  # The commit is that of the last time CMake ran, which this makes happen after each commit.
  set(LITENPU_BUILD_COMMIT "unknown")
  find_package(Git QUIET)
  if(GIT_FOUND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.git")
    execute_process(COMMAND "${GIT_EXECUTABLE}" rev-parse --short=9 HEAD
      WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" OUTPUT_VARIABLE LITENPU_GIT_COMMIT
      OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE LITENPU_GIT_RESULT)
    execute_process(COMMAND "${GIT_EXECUTABLE}" rev-parse --git-path logs/HEAD
      WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" OUTPUT_VARIABLE LITENPU_GIT_LOG
      OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if(LITENPU_GIT_RESULT EQUAL 0)
      set(LITENPU_BUILD_COMMIT "${LITENPU_GIT_COMMIT}")
      get_filename_component(LITENPU_GIT_LOG "${LITENPU_GIT_LOG}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
      if(EXISTS "${LITENPU_GIT_LOG}")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${LITENPU_GIT_LOG}")
      endif()
    endif()
  endif()

  foreach(tool litenpu_bench litenpu_perplexity)
    add_executable(${tool} examples/${tool}.cpp)
    target_link_libraries(${tool} PRIVATE litenpu::litenpu litenpu_gguf_tools)
    target_compile_definitions(${tool} PRIVATE
      LITENPU_HEXAGON_PLUGIN_PATH="$<TARGET_FILE:litenpu_hexagon_plugin>"
      LITENPU_BUILD_COMMIT="${LITENPU_BUILD_COMMIT}"
    )
    add_dependencies(${tool} litenpu_hexagon_plugin)
    if(MSVC)
      target_compile_options(${tool} PRIVATE /W4)
    else()
      target_compile_options(${tool} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
  endforeach()
endif()

# ---------------------------------------------------------------------------
# HTTP server (like llama-server)
# ---------------------------------------------------------------------------
if(LITENPU_BUILD_SERVER)
  find_package(Threads REQUIRED)
  add_library(litenpu_httplib INTERFACE)
  target_include_directories(litenpu_httplib SYSTEM INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/cpp-httplib")
  target_compile_definitions(litenpu_httplib INTERFACE
    CPPHTTPLIB_LISTEN_BACKLOG=512
    CPPHTTPLIB_REQUEST_URI_MAX_LENGTH=8192
  )
  target_link_libraries(litenpu_httplib INTERFACE Threads::Threads)
  if(WIN32)
    target_compile_definitions(litenpu_httplib INTERFACE WIN32_LEAN_AND_MEAN NOMINMAX)
    target_link_libraries(litenpu_httplib INTERFACE ws2_32)
  endif()

  # A library, so that the tests can use it too.
  add_library(litenpu_server_core STATIC
    examples/server/api.cpp
    examples/server/chat.cpp
    examples/server/http_server.cpp
    examples/server/scheduler.cpp
    src/llm/json.cpp
  )
  target_include_directories(litenpu_server_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/examples"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
  )
  target_link_libraries(litenpu_server_core PUBLIC litenpu::litenpu PRIVATE litenpu_httplib)
  add_executable(litenpu_server examples/server/litenpu_server.cpp)
  target_link_libraries(litenpu_server PRIVATE litenpu_server_core)
  target_compile_definitions(litenpu_server PRIVATE
    LITENPU_HEXAGON_PLUGIN_PATH="$<TARGET_FILE:litenpu_hexagon_plugin>"
  )
  add_dependencies(litenpu_server litenpu_hexagon_plugin)
  foreach(target litenpu_server_core litenpu_server)
    if(MSVC)
      target_compile_options(${target} PRIVATE /W4 /bigobj)
    else()
      target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
  endforeach()
endif()

# ---------------------------------------------------------------------------
# CTest Unit & Integration Tests
# ---------------------------------------------------------------------------
if(LITENPU_BUILD_TESTS)
  enable_testing()

  # Mock Qualcomm libcdsprpc.so to verify real dlopen FastRPC transport path.
  add_library(mock_cdsprpc SHARED
    tests/mock_cdsprpc.cpp
    src/hexagon/htp_simulator.cpp
    ${LITENPU_QUANT_SOURCES}
    ${LITENPU_KERNEL_SOURCES}
  )
  target_compile_features(mock_cdsprpc PRIVATE cxx_std_17)
  target_include_directories(mock_cdsprpc PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
  )
  target_link_libraries(mock_cdsprpc PRIVATE xpcom::xpcom)
  if(MSVC)
    target_compile_options(mock_cdsprpc PRIVATE /W4)
  else()
    target_compile_options(mock_cdsprpc PRIVATE -Wall -Wextra -Wpedantic)
  endif()

  function(litenpu_add_test name src)
    add_executable(${name} ${src} ${ARGN})
    target_include_directories(${name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(${name} PRIVATE litenpu::litenpu)
    target_compile_definitions(${name} PRIVATE
      LITENPU_HEXAGON_PLUGIN_PATH="$<TARGET_FILE:litenpu_hexagon_plugin>"
      LITENPU_MOCK_CDSPRPC_PATH="$<TARGET_FILE:mock_cdsprpc>"
      LITENPU_SAMPLE_QHPI_PKG_PATH="$<TARGET_FILE:litenpu_sample_qhpi_pkg>"
    )
    add_dependencies(${name} litenpu_hexagon_plugin mock_cdsprpc litenpu_sample_qhpi_pkg)
    if(MSVC)
      target_compile_options(${name} PRIVATE /W4)
    else()
      target_compile_options(${name} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME ${name} COMMAND ${name})
    set_tests_properties(${name} PROPERTIES TIMEOUT 60)
  endfunction()

  litenpu_add_test(test_abi_and_hexagon tests/test_abi_and_hexagon.cpp)
  litenpu_add_test(test_npu_ops tests/test_npu_ops.cpp ${LITENPU_QUANT_SOURCES} ${LITENPU_KERNEL_SOURCES})
  litenpu_add_test(test_gguf_llama tests/test_gguf_llama.cpp)
  target_link_libraries(test_gguf_llama PRIVATE litenpu_gguf_tools)
  litenpu_add_test(test_graph_memory tests/test_graph_memory.cpp)
  litenpu_add_test(test_batch tests/test_batch.cpp src/llm/kv_cells.cpp)
  target_link_libraries(test_batch PRIVATE litenpu_gguf_tools)
  set_tests_properties(test_batch PROPERTIES TIMEOUT 400)  # about 50 times slower with ThreadSanitizer
  litenpu_add_test(test_chat_and_sampling tests/test_chat_and_sampling.cpp src/llm/sampler.cpp)
  target_link_libraries(test_chat_and_sampling PRIVATE litenpu_gguf_tools)
  litenpu_add_test(test_samplers tests/test_samplers.cpp)
  target_link_libraries(test_samplers PRIVATE litenpu_gguf_tools)
  litenpu_add_test(test_speculative tests/test_speculative.cpp)
  target_link_libraries(test_speculative PRIVATE litenpu_gguf_tools)
  add_test(NAME test_speculative_exact COMMAND test_speculative)  # with the kernels for F32 activations
  set_tests_properties(test_speculative_exact PROPERTIES ENVIRONMENT "LITENPU_DISABLE_INT8_ACT=1")
  set_tests_properties(test_speculative test_speculative_exact PROPERTIES TIMEOUT 400)  # slow with a sanitizer
  litenpu_add_test(test_architectures tests/test_architectures.cpp)
  target_link_libraries(test_architectures PRIVATE litenpu_gguf_tools)
  set_tests_properties(test_architectures PROPERTIES TIMEOUT 180)  # slow with a sanitizer
  litenpu_add_test(test_recurrent tests/test_recurrent.cpp)
  target_link_libraries(test_recurrent PRIVATE litenpu_gguf_tools)
  litenpu_add_test(test_grammar tests/test_grammar.cpp)
  target_link_libraries(test_grammar PRIVATE litenpu_gguf_tools)
  litenpu_add_test(test_json_schema tests/test_json_schema.cpp)
  target_link_libraries(test_json_schema PRIVATE litenpu_gguf_tools)
  litenpu_add_test(test_tool_grammar tests/test_tool_grammar.cpp src/llm/json.cpp)
  target_link_libraries(test_tool_grammar PRIVATE litenpu_gguf_tools)
  set_tests_properties(test_tool_grammar PROPERTIES TIMEOUT 180)  # slow with a sanitizer
  litenpu_add_test(test_qnn_qhpi tests/test_qnn_qhpi.cpp ${LITENPU_QUANT_SOURCES})

  litenpu_add_test(test_tokenizer tests/test_tokenizer.cpp
    src/llm/architecture.cpp src/llm/gguf.cpp src/llm/pre_tokenizer.cpp src/llm/tokenizer.cpp
    src/llm/unicode.cpp)
  set_tests_properties(test_tokenizer PROPERTIES TIMEOUT 180)  # slow with a sanitizer

  litenpu_add_test(test_chat_reply tests/test_chat_reply.cpp src/llm/chat_reply.cpp src/llm/json.cpp)
  litenpu_add_test(test_jinja tests/test_jinja.cpp src/llm/jinja.cpp src/llm/json.cpp src/llm/pre_tokenizer.cpp
    src/llm/unicode.cpp)
  if(LITENPU_BUILD_EXAMPLES)
    litenpu_add_test(test_bench tests/test_bench.cpp src/llm/json.cpp)
    target_link_libraries(test_bench PRIVATE litenpu_gguf_tools)
    target_include_directories(test_bench PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/examples")
    target_compile_definitions(test_bench PRIVATE LITENPU_BENCH_PATH="$<TARGET_FILE:litenpu_bench>")
    add_dependencies(test_bench litenpu_bench)

    litenpu_add_test(test_perplexity tests/test_perplexity.cpp src/llm/json.cpp)
    target_link_libraries(test_perplexity PRIVATE litenpu_gguf_tools)
    target_include_directories(test_perplexity PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/examples")
    target_compile_definitions(test_perplexity PRIVATE LITENPU_PERPLEXITY_PATH="$<TARGET_FILE:litenpu_perplexity>")
    add_dependencies(test_perplexity litenpu_perplexity)
  endif()

  if(LITENPU_BUILD_SERVER)
    litenpu_add_test(test_server tests/test_server.cpp)
    target_link_libraries(test_server PRIVATE litenpu_server_core litenpu_httplib litenpu_gguf_tools)
    target_compile_definitions(test_server PRIVATE LITENPU_SERVER_PATH="$<TARGET_FILE:litenpu_server>")
    add_dependencies(test_server litenpu_server)
    set_tests_properties(test_server PROPERTIES TIMEOUT 300)  # slow with a sanitizer
  endif()

  add_executable(test_quantize tests/test_quantize.cpp)
  target_link_libraries(test_quantize PRIVATE litenpu_gguf_tools)
  if(MSVC)
    target_compile_options(test_quantize PRIVATE /W4)
  else()
    target_compile_options(test_quantize PRIVATE -Wall -Wextra -Wpedantic)
  endif()
  add_test(NAME test_quantize COMMAND test_quantize)
  set_tests_properties(test_quantize PROPERTIES TIMEOUT 180)  # slow in debug builds with a sanitizer

  # Opt-in real-model GGUF end-to-end runner (invoked by scripts/verify_real_gguf.py in CI).
  add_executable(test_real_gguf tests/test_real_gguf.cpp)
  target_link_libraries(test_real_gguf PRIVATE litenpu::litenpu)
  target_compile_definitions(test_real_gguf PRIVATE
    LITENPU_HEXAGON_PLUGIN_PATH="$<TARGET_FILE:litenpu_hexagon_plugin>"
  )
  add_dependencies(test_real_gguf litenpu_hexagon_plugin)
  if(MSVC)
    target_compile_options(test_real_gguf PRIVATE /W4)
  else()
    target_compile_options(test_real_gguf PRIVATE -Wall -Wextra -Wpedantic)
  endif()
endif()
