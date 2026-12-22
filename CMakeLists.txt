# CMakeLists - the library, its tests and examples, and the Python package
#
#   cmake -S . -B build && cmake --build build --parallel       configure and build everything
#   ctest --test-dir build -j4 --output-on-failure              conventions, C++ tests, examples, Python tests
#   cmake -S . -B build -DCORACPP_TORCH=OFF                     without libtorch (Eigen only)
#   cmake -S . -B build-debug -DCMAKE_BUILD_TYPE=Debug          -O0 -g
#   scripts/with_env.sh scripts/build.sh                        the same inside the conda environment (Linux, WSL2)
#
# Linux, macOS and Windows (MSVC, MinGW, clang). Options (-D...): CORACPP_TORCH=AUTO|ON|OFF
# (libtorch from the torch package of the Python found, or CORACPP_TORCH_DIR=/path),
# CORACPP_NATIVE=ON (-march=native), CORACPP_BLAS=OFF (external BLAS), CORACPP_PYTHON=AUTO|ON|OFF
# (the Python package). The library needs the compiler and Eigen (found, else fetched); the Python
# package needs the Python development files and numpy.

# Authors:       Claude Sonnet 5.5
# Written:       30-September-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

cmake_minimum_required(VERSION 3.22)

# An activated conda environment sets CXXFLAGS to its own -O2 flags; the build type decides here.
unset(ENV{CXXFLAGS})

# The msvc presets need the environment of vcvars64.bat (a VS Developer prompt). Without it, a configure can
# cache the linker and archiver of another toolchain on PATH (Strawberry Perl, Git for Windows, MinGW), and
# later configures keep them even with the right environment. project() would then fail obscurely, so the
# checks come before it.
option(CORACPP_REQUIRE_MSVC "Stop unless MSVC's environment is set (the msvc presets set it)" OFF)
if(CORACPP_REQUIRE_MSVC)
  if(NOT DEFINED ENV{VCToolsInstallDir})
    message(FATAL_ERROR "The msvc presets need MSVC's environment: configure from a Developer Command Prompt "
      "for VS or after vcvars64.bat.")
  endif()
  # the cached tools of an earlier configure: link.exe and lib.exe, or not yet found
  foreach(tool_exe IN ITEMS "CMAKE_LINKER;[Ll][Ii][Nn][Kk]" "CMAKE_AR;[Ll][Ii][Bb]")
    list(GET tool_exe 0 tool)
    list(GET tool_exe 1 exe)
    if(DEFINED CACHE{${tool}} AND NOT "${${tool}}" MATCHES "(^|[/\\\\])${exe}\\.[Ee][Xx][Ee]$")
      message(FATAL_ERROR "${tool} is ${${tool}}, from another toolchain: an earlier configure ran without "
        "MSVC's environment. Delete CMakeCache.txt and CMakeFiles of the build folder and configure again.")
    endif()
  endforeach()
endif()
# The version, one source: YEAR.MAJOR.MINOR (PEP 440, tags and texts with a "v"), with .devN until the
# first release, counted up per upload to PyPI (#546). project() takes the three numbers.
set(CORACPP_VERSION "2027.0.0.dev1")
string(REGEX MATCH "^[0-9]+\\.[0-9]+\\.[0-9]+" coracpp_version_numbers "${CORACPP_VERSION}")
project(CORA VERSION ${coracpp_version_numbers} LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Release (-O3), Debug (-O0 -g)" FORCE)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)  # the Python module is a shared object
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Backstop of the check before project(): the msvc presets got another compiler.
if(CORACPP_REQUIRE_MSVC AND NOT MSVC)
  message(FATAL_ERROR "The msvc presets need MSVC, not ${CMAKE_CXX_COMPILER_ID}. Configure from a Developer "
    "Command Prompt for VS or after vcvars64.bat.")
endif()

# the switches of the build, then the settings of libtorch, the virtual environment and Python
option(CORACPP_NATIVE "Compile for this CPU (-march=native; /arch:AVX2 with MSVC)" ON)
option(CORACPP_WERROR "Warnings are errors (the presets and CI set it; -DCORACPP_WERROR=OFF opts out locally)" OFF)
option(CORACPP_BLAS "Let Eigen call an external BLAS (changes which library does the arithmetic)" OFF)
option(CORACPP_CHECKS "Compile the input checks of the public entry points in (OFF: compiled out)" ON)
option(CORACPP_SHARED "libcora as a shared library: a change relinks it alone, not every program (not MSVC; the dev preset)" OFF)
set(CORACPP_TORCH AUTO CACHE STRING "libtorch: AUTO (if the Python has torch), ON, OFF, DOWNLOAD (fetch a CPU libtorch)")
set(CORACPP_TORCH_VERSION "2.14.0" CACHE STRING "The libtorch that CORACPP_TORCH=DOWNLOAD fetches")
set(CORACPP_TORCH_VARIANT "cpu" CACHE STRING "cpu, or a CUDA variant such as cu126 (Linux and Windows)")
option(CORACPP_VENV "Create .venv and pip install CORACPP_VENV_REQUIREMENTS into it, and use its Python" OFF)
set(CORACPP_VENV_REQUIREMENTS "scripts/requirements-python-torch.txt" CACHE STRING "The requirements file the virtual environment gets")
set(CORACPP_VENV_TORCH_INDEX "https://download.pytorch.org/whl/cpu" CACHE STRING "Where pip gets torch for the virtual environment (.../whl/cu126 for CUDA)")
set(CORACPP_PYTHON AUTO CACHE STRING "The Python package: AUTO (if Python.h and numpy are there), ON, OFF")
set(CORACPP_TEST_BACKEND_SOURCES "" CACHE STRING "Sources of backends to test (docs/backend.md): compiled into the two tests that every backend must pass, which take the backends by name")
set(CORACPP_TORCH_DIR "" CACHE PATH "The torch package directory (default: that of the Python found)")
set(CORACPP_TORCH_ABI "" CACHE STRING "The C++11 ABI of that torch, 0 or 1 (default: asked of the Python)")

# With the shared library a program is not relinked when only the library changed (its symbols resolve
# when it starts).
if(CORACPP_SHARED)
  set(CMAKE_LINK_DEPENDS_NO_SHARED ON)
endif()

# The compiler cache (the dev preset): ccache, else sccache, when one is found and no launcher is given.
option(CORACPP_CCACHE "Compile through ccache or sccache when one is found (the dev preset)" OFF)
if(CORACPP_CCACHE AND NOT CMAKE_CXX_COMPILER_LAUNCHER)
  find_program(CORACPP_CCACHE_PROGRAM NAMES ccache sccache)
  if(CORACPP_CCACHE_PROGRAM)
    set(CMAKE_CXX_COMPILER_LAUNCHER "${CORACPP_CCACHE_PROGRAM}")
  endif()
endif()

# The linker of the library and the programs: auto takes mold, else lld, else gold, the first that the
# compiler accepts as -fuse-ld=; empty keeps the compiler's own (GNU ld links the test programs at half
# gold's speed, docs/CONTRIBUTING.md).
set(CORACPP_LINKER "" CACHE STRING "The linker: mold, lld, gold, auto (the first of them found) or empty (the compiler's)")
if(CORACPP_LINKER AND NOT MSVC)
  include(CheckLinkerFlag)
  set(linkers "${CORACPP_LINKER}")
  if(CORACPP_LINKER STREQUAL "auto")
    set(linkers mold lld gold)
  endif()
  foreach(linker IN LISTS linkers)
    check_linker_flag(CXX "-fuse-ld=${linker}" CORACPP_HAS_LINKER_${linker})
    if(CORACPP_HAS_LINKER_${linker})
      add_link_options("-fuse-ld=${linker}")
      message(STATUS "CORA.cpp: linking with ${linker}")
      break()
    endif()
  endforeach()
endif()

include(scripts/cmake/dependencies.cmake)
include(scripts/cmake/oracle.cmake)

include(scripts/cmake/torch.cmake)

# ---------------------------------------- the library ---------------------------------------------
# include/cora/ holds the public headers, src/ the implementation and the private headers; both
# mirror MATLAB CORA's folders, one operation per file. Sources are found, so a new operation needs
# no edit here. cora/config.h records the options that change the headers.

if(CORACPP_CHECKS)
  set(CORACPP_CHECKS_VALUE 1)
else()
  set(CORACPP_CHECKS_VALUE 0)
endif()
configure_file("${CMAKE_SOURCE_DIR}/include/cora/config.h.in" "${CMAKE_BINARY_DIR}/include/cora/config.h" @ONLY)

file(GLOB_RECURSE lib_sources CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/src/*.cpp")
list(FILTER lib_sources EXCLUDE REGEX "/src/global/python/")
# the main function of the program cora-mcp (scripts/cmake/mcp.cmake)
list(FILTER lib_sources EXCLUDE REGEX "/src/global/mcp/cora_mcp\\.cpp$")
list(FILTER lib_sources EXCLUDE REGEX "/src/global/backend/torch\\.cpp$")
if(CORACPP_HAS_TORCH)
  list(APPEND lib_sources "${CMAKE_SOURCE_DIR}/src/global/backend/torch.cpp")
  list(FILTER lib_sources EXCLUDE REGEX "/src/nn/train/private/priv_train_unavailable\\.cpp$")
else()
  # the training's optimizer, losses and methods are written on libtorch's autograd
  list(FILTER lib_sources EXCLUDE REGEX "/src/nn/train/private/priv_(train|optimizer|module|trainer|loss|custom_backward|point_loss|set_loss|madry_loss|gowal_loss|trades_loss|sabr_loss|loss_common)\\.cpp$")
  # reinforcement learning is written on the same autograd
  list(FILTER lib_sources EXCLUDE REGEX "/src/nn/rl/")
endif()

include(scripts/cmake/docs.cmake)
include(scripts/cmake/library.cmake)
# the version of the library, one source: CORACPP_VERSION above; only version.cpp is compiled with it
set_source_files_properties("${CMAKE_SOURCE_DIR}/src/global/version.cpp" PROPERTIES
                            COMPILE_DEFINITIONS "CORACPP_VERSION=\"${CORACPP_VERSION}\"")
# the files of src/global/rng are the ones compiled with fast math, so the logarithm and the sine of Box-Muller
# vectorize; everything that results depend on keeps strict IEEE arithmetic.
if(MSVC)
  set(fast_math /fp:fast)
else()
  set(fast_math -ffast-math)
endif()
file(GLOB_RECURSE rng_sources CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/src/global/rng/*.cpp")
set_source_files_properties(${rng_sources} PROPERTIES COMPILE_OPTIONS "${fast_math}")
# The lean backend (the reference operations of host_tensor.cpp) rounds every product and every sum,
# as CORALean does: no fused multiply-add.
if(NOT MSVC)
  set_source_files_properties("${CMAKE_SOURCE_DIR}/src/global/backend/host_tensor.cpp" PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
  # The float Krylov iteration of CORALean (Arnoldi, residuals, error bound) and its sound reach
  # round every product and sum too, in their host loops and in the sparse products they call.
  file(GLOB_RECURSE sparse_sources CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/src/global/sparse_matrix/*.cpp")
  set_source_files_properties(${sparse_sources}
                              "${CMAKE_SOURCE_DIR}/src/dynamics/linear_sys/private/priv_krylov_float.cpp"
                              "${CMAKE_SOURCE_DIR}/src/dynamics/linear_sys/private/priv_krylov_lyapunov.cpp"
                              "${CMAKE_SOURCE_DIR}/src/dynamics/linear_sys/private/priv_krylov_sets.cpp"
                              "${CMAKE_SOURCE_DIR}/src/dynamics/linear_sys/private/priv_krylov_track.cpp"
                              "${CMAKE_SOURCE_DIR}/src/dynamics/linear_sys/algorithms/krylov.cpp"
                              "${CMAKE_SOURCE_DIR}/src/dynamics/linear_sys/private/priv_verify_correction.cpp"
                              "${CMAKE_SOURCE_DIR}/src/dynamics/linear_sys/private/priv_verify_energy.cpp"
                              "${CMAKE_SOURCE_DIR}/src/dynamics/linear_sys/private/priv_verify_exp_ball.cpp"
                              "${CMAKE_SOURCE_DIR}/src/dynamics/linear_sys/private/priv_verify_ra_support_function.cpp"
                              "${CMAKE_SOURCE_DIR}/src/dynamics/nonlinear_sys/private/priv_tune_adaptive.cpp"
                              "${CMAKE_SOURCE_DIR}/src/sets/zonotope/reduce_adaptive.cpp"
                              "${CMAKE_SOURCE_DIR}/src/dynamics/hybrid_automaton/location/private/priv_calc_basis.cpp"
                              "${CMAKE_SOURCE_DIR}/src/dynamics/hybrid_automaton/location/private/priv_defect.cpp"
                              "${CMAKE_SOURCE_DIR}/src/dynamics/hybrid_automaton/location/private/priv_guard_intersect_zono_girard.cpp"
                              PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
  # the elimination of rescale's 'iter' rounds as CORALean's ConZonotope.ksiIterativeCora
  set_source_files_properties("${CMAKE_SOURCE_DIR}/src/sets/con_zonotope/rescale.cpp"
                              PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
  # the sound zonotope reach of linear systems, its Taylor cache and inverse round as CORALean's
  # verifyZonoStepFloat and reachAdaptiveSoundFloat
  set_source_files_properties("${CMAKE_SOURCE_DIR}/src/dynamics/linear_sys/private/priv_verify_zonotope_step.cpp"
                              "${CMAKE_SOURCE_DIR}/src/dynamics/linear_sys/private/priv_verify_zonotope_pass.cpp"
                              "${CMAKE_SOURCE_DIR}/src/dynamics/linear_sys/private/priv_reach_adaptive_sound.cpp"
                              "${CMAKE_SOURCE_DIR}/src/dynamics/linear_sys/private/priv_taylor_lin_sys.cpp"
                              "${CMAKE_SOURCE_DIR}/src/dynamics/linear_sys/private/priv_inverse.cpp"
                              "${CMAKE_SOURCE_DIR}/src/dynamics/linear_sys/private/priv_verify_time.cpp"
                              PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
  # the dense simplex pivots and prices as CORALean's linprogFloat: every product and sum rounded
  set_source_files_properties("${CMAKE_SOURCE_DIR}/src/global/linprog.cpp" PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
  # the tests of polygon pieces round every product as CORALean's Polygon float definitions
  set_source_files_properties("${CMAKE_SOURCE_DIR}/src/sets/polygon/private/priv_host_pieces.cpp" PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
  # the facet normals of a zonotope (determinants and lengths) are CORALean's roundings too
  set_source_files_properties("${CMAKE_SOURCE_DIR}/src/sets/zonotope/private/priv_zonotope_facet_normals.cpp" PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
  # the Chebyshev program of a polytope sums the squares of a row as CORALean's chebyshevCenterFloat
  set_source_files_properties("${CMAKE_SOURCE_DIR}/src/sets/polytope/private/priv_linear_programs.cpp" PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
  # the cost and the offset of a constrained zonotope's programs round as CORALean's factor programs
  set_source_files_properties("${CMAKE_SOURCE_DIR}/src/sets/con_zonotope/private/priv_linear_programs.cpp" PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
  # the rows of a cut are carried onto the factors as CORALean's cutFloat
  set_source_files_properties("${CMAKE_SOURCE_DIR}/src/sets/con_zonotope/cut.cpp" PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
  # the host loops of the constrained polynomial zonotope round as CORALean's ConPolyZono
  set_source_files_properties("${CMAKE_SOURCE_DIR}/src/sets/poly_zonotope/private/priv_get_subset.cpp"
                              "${CMAKE_SOURCE_DIR}/src/sets/con_poly_zono/reduce.cpp"
                              "${CMAKE_SOURCE_DIR}/src/sets/con_poly_zono/split.cpp"
                              "${CMAKE_SOURCE_DIR}/src/sets/con_poly_zono/split_longest_gen.cpp"
                              PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
endif()

# ------------------------------------------- tests ------------------------------------------------
# tests/ mirrors src/; a test ending in _torch needs libtorch. test_codingConventions.py checks the
# conventions of the sources, and coverage.py --check (the tags, the coverage tables, the ratchet) run first.
# Every test has one label of its kind (ctest -L): unit, oracle (lean bit for bit against CORALean),
# backend-<name> (an oracle test's body on another backend, against lean within tol), gradcheck (the
# _torch tests), python, example; long (the extra cases of a slow test, `name:long`, nightly only).

enable_testing()

# The backends other than lean that this build has, from the library's sources (lean is the reference).
set(coracpp_backends "")
foreach(source IN LISTS lib_sources)
  if(source MATCHES "/src/global/backend/([a-z]+)\\.cpp$" AND NOT CMAKE_MATCH_1 STREQUAL "lean")
    list(APPEND coracpp_backends "${CMAKE_MATCH_1}")
  endif()
endforeach()

# A test with its label; every test is added here (the conventions test refuses a bare add_test).
function(cora_add_test name label)
  if(label STREQUAL "")
    message(FATAL_ERROR "the test ${name} has no label")
  endif()
  add_test(NAME ${name} ${ARGN})
  set_tests_properties(${name} PROPERTIES LABELS ${label})
endfunction()

# The label of the C++ test tests/<relative> by its folder and name: gradcheck for _torch, oracle in a
# folder oracle/ (unit for the *_agreement, *_enclosure and *_bound tests there, which are not bit-exact).
function(cora_test_label relative out)
  get_filename_component(name "${relative}" NAME_WE)
  if(name MATCHES "_torch$")
    set(${out} gradcheck PARENT_SCOPE)
  elseif(relative MATCHES "(^|/)oracle/" AND NOT name MATCHES "_(agreement|enclosure|bound)$")
    set(${out} oracle PARENT_SCOPE)
  else()
    set(${out} unit PARENT_SCOPE)
  endif()
endfunction()

# An executable `name` from `source`, in a folder of the build that mirrors the source tree (for every
# configuration of a multi-config generator too).
function(cora_executable name source folder)
  add_executable(${name} "${source}")
  target_link_libraries(${name} PRIVATE cora)
  set(directory "${CMAKE_BINARY_DIR}/${folder}")
  set_target_properties(${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${directory}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${directory}" RUNTIME_OUTPUT_DIRECTORY_RELEASE "${directory}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${directory}")
endfunction()

# Windows finds libtorch's DLLs through PATH: the tests that run a program get it in front.
# ctest runs the tests side by side, so each gets one thread (a test about threads sets its own).
function(cora_run_environment test)
  set_property(TEST ${test} APPEND PROPERTY ENVIRONMENT "CORACPP_NUM_THREADS=1")
  if(WIN32 AND CORACPP_HAS_TORCH)
    set_property(TEST ${test} APPEND PROPERTY ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${CORACPP_TORCH_LIB}")
  endif()
  # the tests that talk to CORALean find the oracle through these variables
  if(coracpp_oracle_env)
    set_property(TEST ${test} APPEND PROPERTY ENVIRONMENT "${coracpp_oracle_env}")
  endif()
endfunction()

if(Python3_EXECUTABLE)
  cora_add_test(coverage unit
                COMMAND "${Python3_EXECUTABLE}" scripts/coverage/coverage.py --check
                WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
  cora_add_test(coverage/checker unit
                COMMAND "${Python3_EXECUTABLE}" tests/global/test_coverage.py
                WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
  cora_add_test(conventions unit
                COMMAND "${Python3_EXECUTABLE}" tests/global/test_coding_conventions.py
                WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
endif()

# the tests of the scripts (scripts/ci): tests/global/test_*.py, but the conventions test above
file(GLOB_RECURSE script_tests CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/tests/global/test_*.py")
foreach(source IN LISTS script_tests)
  get_filename_component(name "${source}" NAME_WE)
  if(Python3_EXECUTABLE AND NOT name STREQUAL "test_coding_conventions")
    # the test of the documentation generator runs the program just built
    set(test_arguments "")
    if(name STREQUAL "test_gen_docs")
      set(test_arguments "$<TARGET_FILE:gen_docs>")
    endif()
    cora_add_test(global/${name} unit COMMAND "${Python3_EXECUTABLE}" "${source}" ${test_arguments})
  endif()
endforeach()

file(GLOB_RECURSE test_sources CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/tests/test_*.cpp")
foreach(source IN LISTS test_sources)
  file(RELATIVE_PATH relative "${CMAKE_SOURCE_DIR}/tests" "${source}")
  get_filename_component(name "${source}" NAME_WE)
  get_filename_component(folder "${relative}" DIRECTORY)
  if(name MATCHES "_torch$" AND NOT CORACPP_HAS_TORCH)
    continue()
  endif()
  cora_executable(${name} "${source}" "tests/${folder}")
  target_include_directories(${name} PRIVATE "${CMAKE_SOURCE_DIR}/tests" "${CMAKE_SOURCE_DIR}/src")
  # the two tests that every backend must pass also hold the sources of the backends under test
  if(name STREQUAL "test_tensor_equivalence" OR name STREQUAL "test_tensor_overrides")
    target_sources(${name} PRIVATE ${CORACPP_TEST_BACKEND_SOURCES})
  endif()
  # a test on the data of the benchmarks reads it as the benchmark programs do
  file(READ "${source}" benchmark_text)
  if(benchmark_text MATCHES "benchmark_(data|run)\\.h")
    target_include_directories(${name} PRIVATE "${CMAKE_SOURCE_DIR}/examples/cpp/benchmarks")
    target_compile_definitions(${name} PRIVATE
      "CORACPP_BENCHMARK_DATA=\"${CMAKE_SOURCE_DIR}/examples/data/benchmarks\"")
  endif()
  cora_test_label("${relative}" label)
  cora_add_test(${folder}/${name} ${label} COMMAND ${name})
  cora_run_environment(${folder}/${name})
  file(READ "${source}" test_text)
  # the long tier (label long, the nightly): a test with extra cases under test::long_tier() runs again
  # with them, every pass at once
  if(test_text MATCHES "test::long_tier\\(\\)")
    cora_add_test(${folder}/${name}:long long COMMAND ${name})
    cora_run_environment(${folder}/${name}:long)
    set_property(TEST ${folder}/${name}:long APPEND PROPERTY ENVIRONMENT "CORACPP_TEST_LONG=1")
  endif()
  # a test of the oracle helper's run: its lean pass here, and its body once per other backend
  if(test_text MATCHES "oracle::run\\(")
    set_property(TEST ${folder}/${name} APPEND PROPERTY ENVIRONMENT "CORACPP_ORACLE_PASS=lean")
    foreach(backend IN LISTS coracpp_backends)
      cora_add_test(${folder}/${name}:${backend} backend-${backend} COMMAND ${name})
      cora_run_environment(${folder}/${name}:${backend})
      set_property(TEST ${folder}/${name}:${backend} APPEND PROPERTY ENVIRONMENT "CORACPP_ORACLE_PASS=${backend}")
    endforeach()
  endif()
endforeach()

# ------------------------------------------ examples ----------------------------------------------
# One small file per topic in examples/cpp; the ones that name libtorch types need it. Every example
# starts with its "CORA info (example):" block: it is injected here, not written in each file.

file(GLOB example_sources CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/examples/cpp/example_*.cpp")
foreach(source IN LISTS example_sources)
  get_filename_component(name "${source}" NAME_WE)
  # an example that includes the torch header needs libtorch
  file(READ "${source}" example_text)
  if(example_text MATCHES "backend/torch\\.h" AND NOT CORACPP_HAS_TORCH)
    continue()
  endif()
  cora_executable(${name} "${source}" "examples/cpp")
  # an example on the data of the benchmarks reads it as the benchmark programs do
  if(example_text MATCHES "benchmark_(data|run|neur_net)\\.h")
    target_include_directories(${name} PRIVATE "${CMAKE_SOURCE_DIR}/examples/cpp/benchmarks")
    target_compile_definitions(${name} PRIVATE
      "CORACPP_BENCHMARK_DATA=\"${CMAKE_SOURCE_DIR}/examples/data/benchmarks\"")
  endif()
  if(MSVC)
    target_compile_options(${name} PRIVATE /FI cora/global/banner.h)
  else()
    target_compile_options(${name} PRIVATE -include cora/global/banner.h)
  endif()
  target_compile_definitions(${name} PRIVATE "CORACPP_PROGRAM=\"${name}.cpp\"")
  # the figures an example writes go to its own folder, not into the source tree
  cora_add_test(examples/${name} example COMMAND ${name} WORKING_DIRECTORY "${CMAKE_BINARY_DIR}/examples")
  cora_run_environment(examples/${name})
endforeach()
file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/examples")

# The changed-line coverage of a pull request (.github/workflows/line-coverage.yml): only these sources
# (paths relative to the source tree, scripts/ci/affected_tests.py --units) get gcov counters, unoptimised;
# every other object is the core build's, so the compiler cache has it. The programs link with
# CMAKE_EXE_LINKER_FLAGS=--coverage. After the per-file options above, which set rather than append.
set(CORACPP_COVERAGE_UNITS "" CACHE STRING "sources compiled with gcov counters (the changed-line coverage of CI)")
foreach(unit IN LISTS CORACPP_COVERAGE_UNITS)
  set_property(SOURCE "${CMAKE_SOURCE_DIR}/${unit}" APPEND PROPERTY COMPILE_OPTIONS --coverage -O0 -Wno-error)
endforeach()

include(scripts/cmake/install.cmake)

include(scripts/cmake/mcp.cmake)

include(scripts/cmake/python.cmake)

include(scripts/cmake/benchmarks.cmake)

# ----------------------------------------  END OF CODE  ----------------------------------------- #
