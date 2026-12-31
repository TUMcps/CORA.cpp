# dependencies - Eigen, the virtual environment, the Python found and the compiler flags of cora_flags
#
# Included by CMakeLists.txt; the variables and options are its.

# Authors:       Claude Sonnet 5.5
# Written:       30-September-2026
# Last update:   22-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

# ------------------------------------------ dependencies -------------------------------------------

find_package(Eigen3 NO_MODULE)
if(NOT Eigen3_FOUND)
  # No installed Eigen (Windows, a bare macOS): take the release, header only.
  include(FetchContent)
  FetchContent_Declare(eigen3 URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
                       DOWNLOAD_EXTRACT_TIMESTAMP TRUE SOURCE_SUBDIR headers-only)
  FetchContent_MakeAvailable(eigen3)
  # only the headers: Eigen's own CMake project would add its BLAS (Fortran) and tests
  add_library(Eigen3::Eigen INTERFACE IMPORTED)
  target_include_directories(Eigen3::Eigen SYSTEM INTERFACE "${eigen3_SOURCE_DIR}")
endif()
find_package(OpenMP COMPONENTS CXX)  # optional: Apple's clang has none without libomp
if(CORACPP_VENV)
  # The virtual environment of the project: created once, filled from the requirements, and the
  # Python that the rest of the configuration uses. 3.10 is the oldest Python of onnx==1.21.0
  # (requirements-vnncomp.txt).
  set(venv_min_python 3.10)
  set(venv "${CMAKE_SOURCE_DIR}/.venv")
  # the interpreter inside the environment (Windows puts it under Scripts)
  if(WIN32)
    set(venv_python "${venv}/Scripts/python.exe")
  else()
    set(venv_python "${venv}/bin/python")
  endif()
  if(NOT EXISTS "${venv_python}")
    find_package(Python3 ${venv_min_python} REQUIRED COMPONENTS Interpreter)
    message(STATUS "creating ${venv} with Python ${Python3_VERSION}")
    execute_process(COMMAND "${Python3_EXECUTABLE}" -m venv "${venv}" COMMAND_ERROR_IS_FATAL ANY)
  endif()
  # an environment made earlier must be new enough as well
  execute_process(COMMAND "${venv_python}" -c "import platform; print(platform.python_version())"
                  OUTPUT_VARIABLE venv_python_version OUTPUT_STRIP_TRAILING_WHITESPACE
                  COMMAND_ERROR_IS_FATAL ANY)
  if(venv_python_version VERSION_LESS venv_min_python)
    message(FATAL_ERROR "${venv} has Python ${venv_python_version}; the requirements need ${venv_min_python} "
                        "or newer. Delete ${venv} and configure with -DPython3_EXECUTABLE=<a newer python>.")
  endif()
  file(STRINGS "${CMAKE_SOURCE_DIR}/${CORACPP_VENV_REQUIREMENTS}" venv_torch REGEX "^torch")
  if(venv_torch)
    # torch from the PyTorch index alone: pip takes the highest version over all indexes, and on
    # Windows PyPI's newer torch is a CPU build
    message(STATUS "installing torch from ${CORACPP_VENV_TORCH_INDEX} into ${venv}")
    execute_process(COMMAND "${venv_python}" -m pip install -q torch --index-url "${CORACPP_VENV_TORCH_INDEX}"
                    COMMAND_ERROR_IS_FATAL ANY)
  endif()
  message(STATUS "installing ${CORACPP_VENV_REQUIREMENTS} into ${venv}")
  execute_process(COMMAND "${venv_python}" -m pip install -q -r "${CMAKE_SOURCE_DIR}/${CORACPP_VENV_REQUIREMENTS}"
                  COMMAND_ERROR_IS_FATAL ANY)
  unset(Python3_EXECUTABLE CACHE)
  set(Python3_EXECUTABLE "${venv_python}")
  set(Python3_FIND_VIRTUALENV ONLY)
endif()
# the Python found (or the virtual environment just created) is the one the build uses
find_package(Python3 COMPONENTS Interpreter Development.Module)

add_library(cora_flags INTERFACE)
target_link_libraries(cora_flags INTERFACE Eigen3::Eigen)
# No fused multiply-add from a product and a sum: CORALean's float operations round both, and so do the
# lean backend and the host code behind the proven results. Compilers contract by default where the CPU
# has the instruction (-march=native; every arm64). The flag is an INTERFACE one, for the library and for
# all that compiles its headers: an inline function or an Eigen template exists once per program, and the
# linker may keep the copy of either side. Explicit instructions (Eigen's matrix products, libtorch) stay.
if(NOT MSVC)
  target_compile_options(cora_flags INTERFACE -ffp-contract=off)
elseif(MSVC_VERSION LESS 1930)
  # before Visual Studio 2022 the default /fp:precise contracts and no option turns that off alone;
  # /fp:strict never contracts. From 2022 on /fp:precise does not contract (only with /fp:contract).
  target_compile_options(cora_flags INTERFACE /fp:strict)
endif()
if(MINGW)
  # MinGW's libgomp needs libgomp-1.dll next to the module, and its static form needs dlerror.
  message(STATUS "OpenMP: not used with MinGW, the library runs on one thread")
elseif(OpenMP_CXX_FOUND)
  target_link_libraries(cora_flags INTERFACE OpenMP::OpenMP_CXX)
else()
  message(STATUS "OpenMP: not found, the library runs on one thread where it would use several")
endif()
if(MSVC)
  # /utf-8: the sources are UTF-8; /bigobj: Eigen templates; the defines keep <cmath> and <windows.h> tame.
  target_compile_options(cora_flags INTERFACE /utf-8 /bigobj /EHsc /W4
                         "$<$<CONFIG:Release>:/O2>")
  # MSVC has no -march=native; AVX2 is what the x64 CPUs of the last decade run.
  if(CORACPP_NATIVE AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64")
    target_compile_options(cora_flags INTERFACE "$<$<CONFIG:Release>:/arch:AVX2>")
  endif()
  if(CORACPP_WERROR)
    target_compile_options(cora_flags INTERFACE /WX)
  endif()
  target_compile_definitions(cora_flags INTERFACE _USE_MATH_DEFINES NOMINMAX _CRT_SECURE_NO_WARNINGS
                             "$<$<CONFIG:Release>:NDEBUG;EIGEN_NO_DEBUG>")
else()
  # Eigen's AVX512 triangular-solve kernel makes GCC 16 report uninitialized values and out-of-bounds
  # accesses that are not there; those two are off so that a real warning is visible.
  target_compile_options(cora_flags INTERFACE -Wall -Wextra)
  if(CORACPP_WERROR)
    target_compile_options(cora_flags INTERFACE -Werror)
  endif()
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(cora_flags INTERFACE -Wno-maybe-uninitialized -Wno-array-bounds)
    # A local that hides another local is MSVC's C4456 (an error under /WX); GCC finds it with =local.
    target_compile_options(cora_flags INTERFACE -Wshadow=local)
    # GCC 12-13 report libstdc++'s own copies (a std::vector<std::array<...>>, a std::string) as a
    # stringop overflow or a restrict violation (GCC bugs 107138, 105329); there they stay warnings.
    if(CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 12 AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 14)
      target_compile_options(cora_flags INTERFACE -Wno-error=stringop-overflow -Wno-error=restrict)
    endif()
  endif()
  target_compile_options(cora_flags INTERFACE "$<$<CONFIG:Debug>:-O0;-g>")
  # -O0 of the preset `coverage` stays: optimized code has no counter for some of its lines
  if(NOT CMAKE_CXX_FLAGS_RELEASE MATCHES "-O0")
    target_compile_options(cora_flags INTERFACE "$<$<CONFIG:Release>:-O3>")
  endif()
  target_compile_definitions(cora_flags INTERFACE "$<$<CONFIG:Release>:NDEBUG;EIGEN_NO_DEBUG>")
  if(CORACPP_NATIVE AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    target_compile_options(cora_flags INTERFACE "$<$<CONFIG:Release>:-march=native>")
    # GCC 12's SLP vectorizer miscompiles a short loop of double comparisons under -O3 with AVX-512
    # (a std::vector compared entry by entry gives false for equal values; test_neural_network_softmax
    # fails on an AVX-512 CPU, passes with -O2, -march=x86-64-v3 or -fno-tree-slp-vectorize).
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 13)
      target_compile_options(cora_flags INTERFACE "$<$<CONFIG:Release>:-fno-tree-slp-vectorize>")
    endif()
  endif()
endif()
if(MINGW)
  # The runtime DLLs of another MinGW on PATH (Git, Strawberry Perl, MATLAB) would be loaded first.
  target_link_options(cora_flags INTERFACE -static)
endif()
if(UNIX AND NOT APPLE AND NOT MINGW)
  # An uncaught error names the user's functions from the dynamic symbol table (global/stack_frames.cpp):
  # the programs of this build export theirs; an installed CORA leaves the choice to its users (-rdynamic).
  target_link_options(cora_flags INTERFACE $<BUILD_INTERFACE:-rdynamic>)
endif()
if(CORACPP_BLAS)
  target_compile_definitions(cora_flags INTERFACE EIGEN_USE_BLAS)
  target_link_libraries(cora_flags INTERFACE openblas)
endif()
if(UNIX AND DEFINED ENV{CONDA_PREFIX})
  # The conda compiler's libstdc++ and the conda libraries are found at run time without an activation.
  target_include_directories(cora_flags SYSTEM INTERFACE "$ENV{CONDA_PREFIX}/include")
  target_link_options(cora_flags INTERFACE "-L$ENV{CONDA_PREFIX}/lib" "-Wl,-rpath,$ENV{CONDA_PREFIX}/lib")
endif()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
