# libquant -- the built-in quantisers (spec §4.5). Host C++, and the card paths of trellis GPTQ and
# the m2xfp4 scale search where radiance has a device build.
#
# Links rad_abi and nothing else, like every plugin (beside the HIP runtime for the card path):
# abi/rad_quant.h is the whole contract, which keeps it substitutable by a third-party quantiser.
# Built in radiance's tree, or standalone against an installed radiance
# (`cmake -S libquant -B build -DCMAKE_PREFIX_PATH=<radiance prefix>`); see cmake/RadAddPlugin.cmake.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(libquant LANGUAGES CXX)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
  if(RAD_HIP_FOUND)
    enable_language(HIP)
    rad_hip_rule_fixes()
  endif()
endif()

file(GLOB LQ_SRC CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)

# Trellis GPTQ, the m2xfp4 search, ParoQuant, AutoRound and rule=search on the card (lq_gpu.h) where radiance has a device build; the host-only build answers
# --gpus with RAD_E_UNSUPPORTED (lq_gpu.cpp).
set(LQ_HIP_SRC "")
if(RAD_HIP_FOUND)
  set(LQ_HIP_SRC ${CMAKE_CURRENT_SOURCE_DIR}/lq_tcq_gpu.hip
                 ${CMAKE_CURRENT_SOURCE_DIR}/lq_m2xfp_gpu.hip
                 ${CMAKE_CURRENT_SOURCE_DIR}/lq_chol_gpu.hip
                 ${CMAKE_CURRENT_SOURCE_DIR}/lq_paro_gpu.hip
                 ${CMAKE_CURRENT_SOURCE_DIR}/lq_search_gpu.hip)
endif()

rad_add_plugin(libquant quantizers SOURCES ${LQ_SRC} HIP_SOURCES ${LQ_HIP_SRC}
               INCLUDES ${CMAKE_CURRENT_SOURCE_DIR})
if(LQ_HIP_SRC)
  target_compile_definitions(libquant PRIVATE LQ_CARD=1)
  # GPTQ's Hessian factor on the card (lq_chol_gpu.hip): rocSOLVER over rocBLAS, beside the runtime.
  get_filename_component(LQ_ROCM_LIB "${RAD_HIP_RUNTIME}" DIRECTORY)
  find_library(LQ_ROCSOLVER rocsolver HINTS "${LQ_ROCM_LIB}" REQUIRED)
  find_library(LQ_ROCBLAS rocblas HINTS "${LQ_ROCM_LIB}" REQUIRED)
  target_link_libraries(libquant PRIVATE ${LQ_ROCSOLVER} ${LQ_ROCBLAS})
  # The host process has the HIP runtime loaded already; rocSOLVER and rocBLAS it does not.
  set_target_properties(libquant PROPERTIES BUILD_RPATH "${LQ_ROCM_LIB}" INSTALL_RPATH "${LQ_ROCM_LIB}")
endif()

# -ffp-contract=off: quantiser output is a stored file, so two builds must produce the same bytes. A
# compiler-chosen FMA can move a value on a rounding boundary into the next code.
target_compile_options(libquant PRIVATE -ffp-contract=off)

# Optional OpenMP over rows (GPTQ and round-to-nearest over large tables are long serial loops).
# Rows are independent, so the result does not depend on the thread count.
find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
  target_link_libraries(libquant PRIVATE OpenMP::OpenMP_CXX)
else()
  message(STATUS "libquant: no OpenMP -- quantisers will run single-threaded")
endif()

# GPTQ's Hessian factorisations through LAPACK where OpenBLAS is installed (lq_gptq.cpp): the
# built-in loops are single-threaded and take hours on a 21504-wide down projection.
find_library(LQ_OPENBLAS openblas)
if(LQ_OPENBLAS)
  target_compile_definitions(libquant PRIVATE RAD_LQ_LAPACK=1)
  target_link_libraries(libquant PRIVATE ${LQ_OPENBLAS})
endif()
