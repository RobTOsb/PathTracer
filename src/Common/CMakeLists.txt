add_library(Common STATIC Camera.cpp CpuProfiler.cpp)

target_include_directories(Common PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

# CPU profile scopes are PIX CPU events too, for PIX timing captures. The D3D12 library deploys the DLL.
target_link_libraries(Common PRIVATE WinPixEventRuntime)
target_compile_definitions(Common PRIVATE USE_PIX)
