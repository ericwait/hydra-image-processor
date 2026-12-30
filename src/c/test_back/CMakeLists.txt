# test_back and test_accuracy exercise the CUDA backend, so they are skipped
# for HYDRA_CPU_ONLY builds.
if(NOT HYDRA_CPU_ONLY)
    add_executable(test_back test.cpp)
    target_link_libraries(test_back PRIVATE HydraCudaStatic)
    target_include_directories(test_back PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../Cuda)
    target_compile_features(test_back PRIVATE cxx_std_17)

    add_executable(test_accuracy test_accuracy.cpp)
    target_link_libraries(test_accuracy PRIVATE HydraCudaStatic)
    target_include_directories(test_accuracy PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../Cuda)
    target_compile_features(test_accuracy PRIVATE cxx_std_17)

    # Register tests with CTest
    add_test(NAME CppAccuracyTest COMMAND test_accuracy)
endif()

# test_cpu_parity is pure C++17 and builds in both dual and HYDRA_CPU_ONLY
# builds: the CPU correctness tests always run, and the CPU-vs-GPU parity
# tests run when a CUDA device is present.
add_executable(test_cpu_parity test_cpu_parity.cpp)
target_link_libraries(test_cpu_parity PRIVATE HydraCudaStatic)
target_include_directories(test_cpu_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../Cuda)
target_compile_features(test_cpu_parity PRIVATE cxx_std_17)

add_test(NAME CppCpuParityTest COMMAND test_cpu_parity)
