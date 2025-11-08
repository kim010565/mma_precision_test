cmake_minimum_required(VERSION 3.10)
set(name_project "main")

project(main LANGUAGES C CXX CUDA)
find_package(CUDA REQUIRED)
unset (CUDA_USE_STATIC_CUDA_RUNTIME CACHE)
option (CUDA_USE_STATIC_CUDA_RUNTIME OFF)
set(CMAKE_CUDA_ARCHITECTURES "120a")
set(SYS_CUDART_PATH "/usr/local/cuda")
include_directories (${SYS_CUDART_PATH}/include)
link_directories (${SYS_CUDART_PATH}/lib64)
set(CUDA_NVCC_FLAGS -gencode arch=compute_120a,code=sm_120a)
file(GLOB mainfile "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/*.cu")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
find_library(CUDART_LIBRARY cudart ${CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES})
find_library(CUBLASLT_LIBRARY cublasLt ${CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES})
cuda_add_executable(${name_project} ${mainfile})
target_link_libraries(${name_project}
    ${CUDART_LIBRARY}
    ${CUBLASLT_LIBRARY}
)

set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS}")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS}")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if (CMAKE_BUILD_TYPE AND (CMAKE_BUILD_TYPE STREQUAL "Debug"))
    set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -Wall -D_DEBUG")
    message("Using Debug Mode: ${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_DEBUG}")
else ()
    set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -Wall -Werror")
    message("Using Release Mode: ${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_RELEASE}")
endif ()
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -pg -march=native -mtune=native -fpermissive") 

include_directories(${CMAKE_CURRENT_SOURCE_DIR})

target_link_libraries(${name_project} stdc++fs)
