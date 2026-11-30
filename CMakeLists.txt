cmake_minimum_required(VERSION 3.17)

project("PhotonMapping")

include(cmake/check-compiler.cmake)

set(SOURCE_FILES main.cpp )

configure_file(include/project_constants.h.in ${PROJECT_BINARY_DIR}/project_constants.h @ONLY)

find_package(CUDAToolkit REQUIRED)

if(NOT DEFINED CMAKE_CUDA_COMPILER AND NOT DEFINED ENV{CUDACXX} AND CUDAToolkit_NVCC_EXECUTABLE)
	set(CMAKE_CUDA_COMPILER ${CUDAToolkit_NVCC_EXECUTABLE})
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
	set(CMAKE_CUDA_ARCHITECTURES native)
endif()
enable_language(CUDA)
set(CMAKE_CUDA_STANDARD 17)

include_directories("include")
include(cmake/add-libraries-linux.cmake)

set(
	CUDA_SOURCE_FILES
		source/cuda/kdtree.cu
		source/cuda/photon_map.cu
)
add_executable(PhotonMapping ${SOURCE_FILES} ${CUDA_SOURCE_FILES})
set_target_properties(PhotonMapping PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

include(cmake/target-link-libraries-linux.cmake)

target_include_directories(PhotonMapping PUBLIC ${CMAKE_BINARY_DIR})