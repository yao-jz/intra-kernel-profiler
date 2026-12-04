# CUPTI region profiler injection libraries
#
# Standalone usage:  make -j
#
# CUPTI location: by default <CUDA toolkit>/extras/CUPTI. Override with -DCUPTI_HOME=<dir>
# (e.g. the nvidia-cuda-cupti wheel directory .../site-packages/nvidia/cu13), or set
# CUPTI_INCLUDE_DIR / CUPTI_LIB_DIR directly. Installs that ship only a versioned
# libcupti.so.<N> (no libcupti.so symlink) are supported.

cmake_minimum_required(VERSION 3.20)

find_package(CUDAToolkit REQUIRED)

set(CUPTI_HOME "${CUDAToolkit_LIBRARY_DIR}/../extras/CUPTI" CACHE PATH "CUPTI root (include/ and lib64/ or lib/)")
set(CUPTI_INCLUDE_DIR "${CUPTI_HOME}/include" CACHE PATH "CUPTI include dir")
if (EXISTS "${CUPTI_HOME}/lib64")
  set(_ikp_cupti_lib_default "${CUPTI_HOME}/lib64")
else()
  set(_ikp_cupti_lib_default "${CUPTI_HOME}/lib")
endif()
set(CUPTI_LIB_DIR "${_ikp_cupti_lib_default}" CACHE PATH "CUPTI lib dir")

find_library(IKP_CUPTI_LIBRARY
  NAMES cupti libcupti.so.13 libcupti.so.12
  PATHS "${CUPTI_LIB_DIR}" "${CUDAToolkit_LIBRARY_DIR}"
  NO_DEFAULT_PATH)
if (NOT IKP_CUPTI_LIBRARY)
  message(FATAL_ERROR "libcupti not found under ${CUPTI_LIB_DIR}; set CUPTI_HOME or CUPTI_LIB_DIR")
endif()
get_filename_component(_ikp_cupti_lib_dir "${IKP_CUPTI_LIBRARY}" DIRECTORY)

function(add_cupti_injector target source)
  add_library(${target} SHARED ${source})
  set_target_properties(${target} PROPERTIES BUILD_RPATH "${_ikp_cupti_lib_dir}" INSTALL_RPATH "${_ikp_cupti_lib_dir}")
  target_include_directories(${target} PRIVATE ${CUDAToolkit_INCLUDE_DIRS} ${CUPTI_INCLUDE_DIR})
  target_link_directories(${target} PRIVATE ${CUDAToolkit_LIBRARY_DIR}/stubs)
  target_link_libraries(${target} PRIVATE ${IKP_CUPTI_LIBRARY} CUDA::cudart CUDA::cuda_driver dl pthread)
endfunction()

add_cupti_injector(ikp_cupti_pcsamp        src/ikp_cupti_pcsamp_inject.cpp)
add_cupti_injector(ikp_cupti_sassmetrics   src/ikp_cupti_sassmetrics_inject.cpp)
add_cupti_injector(ikp_cupti_instrexec     src/ikp_cupti_instrexec_inject.cpp)
# PM sampling needs cupti_pmsampling.h and cupti_profiler_host.h (CUDA 12.6+). Host-side metric
# evaluation is part of libcupti, which loads libnvperf_host/libnvperf_target at run time.
add_cupti_injector(ikp_cupti_pmsamp        src/ikp_cupti_pmsamp_inject.cpp)
