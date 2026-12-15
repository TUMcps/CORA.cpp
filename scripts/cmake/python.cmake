# python - the cora Python package: the compiled module and the Python files beside it
#
# Included by CMakeLists.txt; the variables and options are its.

# Authors:       Claude Sonnet 5.5
# Written:       30-September-2026
# Last update:   15-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

# ------------------------------------------- Python -----------------------------------------------
# The cora package: the compiled module and the Python files beside it, in <build>/cora. Put the
# build directory on PYTHONPATH. It runs on numpy and Eigen; with the torch package of the Python it
# also takes torch tensors (CORACPP_PYTHON_TORCH, the bindings' torch part). pybind11 comes with that
# torch, else from the Python environment, else it is fetched.

set(python_ok OFF)
set(python_missing "")
if(NOT CORACPP_PYTHON STREQUAL "OFF")
  if(NOT Python3_EXECUTABLE)
    set(python_missing "no Python 3 interpreter was found")
  elseif(NOT Python3_Development.Module_FOUND)
    # e.g. a system Python without its -dev package; a standalone Python (uv, conda) ships them
    string(CONCAT python_missing "${Python3_EXECUTABLE} has no development files (Python.h); install them "
                       "(e.g. python3-dev), or point -DPython3_EXECUTABLE=... at a Python that has them "
                       "(`uv python install 3.11`, conda)")
  else()
    # the package imports numpy, and the build imports the package to write its type stubs
    # the module carries the file name extension of the Python found
    execute_process(COMMAND "${Python3_EXECUTABLE}" -c "import numpy"
                    RESULT_VARIABLE numpy_result OUTPUT_QUIET ERROR_QUIET)
    if(numpy_result EQUAL 0)
      set(python_ok ON)
    else()
      set(python_missing "${Python3_EXECUTABLE} has no numpy")
    endif()
  endif()
  if(NOT python_ok AND CORACPP_PYTHON STREQUAL "AUTO")
    message(STATUS "Python: ${python_missing}, so the Python package is not built")
  endif()
endif()
if(CORACPP_PYTHON STREQUAL "ON" AND NOT python_ok)
  message(FATAL_ERROR "CORACPP_PYTHON=ON, but ${python_missing}")
endif()

if(python_ok)
  # the bindings take torch tensors when the torch of the Python environment is the libtorch in use
  set(python_torch OFF)
  if(CORACPP_HAS_TORCH)
    find_library(torch_python torch_python HINTS "${CORACPP_TORCH_LIB}" NO_DEFAULT_PATH)
    if(torch_python)
      set(python_torch ON)
    endif()
  endif()
  # pybind11 from the Python, else a fetched copy; with torch_python the bindings come from torch
  if(NOT python_torch)
    execute_process(COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
                    OUTPUT_VARIABLE pybind11_dir ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE
                    RESULT_VARIABLE pybind11_result)
    if(pybind11_result EQUAL 0)
      list(APPEND CMAKE_PREFIX_PATH "${pybind11_dir}")
    endif()
    find_package(pybind11 CONFIG QUIET)
    if(NOT pybind11_FOUND)
      include(FetchContent)
      FetchContent_Declare(pybind11 URL https://github.com/pybind/pybind11/archive/refs/tags/v2.13.6.tar.gz
                           DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
      FetchContent_MakeAvailable(pybind11)
    endif()
  endif()

  execute_process(COMMAND "${Python3_EXECUTABLE}" -c
                  "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))"
                  OUTPUT_VARIABLE extension_suffix OUTPUT_STRIP_TRAILING_WHITESPACE)
  # the module, linked to the library, and to torch_python or the headers of pybind11
  file(GLOB binding_sources CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/src/global/python/bindings/*.cpp")
  # the docstrings of the bindings are generated from the headers (scripts/cmake/docs.cmake)
  add_library(_cora MODULE "${CMAKE_SOURCE_DIR}/src/global/python/bindings.cpp" ${binding_sources}
              "${generated_dir}/global/python/docstrings.cpp")
  add_dependencies(_cora generated_docs)
  target_link_libraries(_cora PRIVATE cora Python3::Module)
  target_include_directories(_cora PRIVATE "${CMAKE_SOURCE_DIR}/src" "${generated_dir}")
  if(python_torch)
    target_compile_definitions(_cora PRIVATE CORACPP_PYTHON_TORCH)
    target_link_directories(_cora PRIVATE "${CORACPP_TORCH_LIB}")
    target_link_libraries(_cora PRIVATE torch_python)
  else()
    target_link_libraries(_cora PRIVATE pybind11::headers)
  endif()
  # the module is built into build/cora, next to the Python files copied there
  set(module_directory "${CMAKE_BINARY_DIR}/cora")
  set_target_properties(_cora PROPERTIES PREFIX "" SUFFIX "${extension_suffix}" CXX_VISIBILITY_PRESET hidden
    LIBRARY_OUTPUT_DIRECTORY "${module_directory}" RUNTIME_OUTPUT_DIRECTORY "${module_directory}"
    LIBRARY_OUTPUT_DIRECTORY_DEBUG "${module_directory}" LIBRARY_OUTPUT_DIRECTORY_RELEASE "${module_directory}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${module_directory}" RUNTIME_OUTPUT_DIRECTORY_RELEASE "${module_directory}")

  # the Python files and hand-written stubs (.pyi) of the package (its submodules' folders included)
  # are copied beside the module when they change
  set(python_source "${CMAKE_SOURCE_DIR}/src/global/python/cora")
  file(GLOB_RECURSE python_files RELATIVE "${python_source}" CONFIGURE_DEPENDS "${python_source}/*.py"
       "${python_source}/*.pyi")
  set(copied)
  foreach(file IN LISTS python_files)
    get_filename_component(file_folder "${file}" DIRECTORY)
    add_custom_command(OUTPUT "${CMAKE_BINARY_DIR}/cora/${file}"
                       COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/cora/${file_folder}"
                       COMMAND "${CMAKE_COMMAND}" -E copy "${python_source}/${file}" "${CMAKE_BINARY_DIR}/cora/${file}"
                       DEPENDS "${python_source}/${file}")
    list(APPEND copied "${CMAKE_BINARY_DIR}/cora/${file}")
  endforeach()
  # the guide for AI assistants (AGENTS.md, generated by scripts/gen_agents_guide.py) goes with the package
  add_custom_command(OUTPUT "${CMAKE_BINARY_DIR}/cora/AGENTS.md"
                     COMMAND "${CMAKE_COMMAND}" -E copy "${CMAKE_SOURCE_DIR}/AGENTS.md" "${CMAKE_BINARY_DIR}/cora/AGENTS.md"
                     DEPENDS "${CMAKE_SOURCE_DIR}/AGENTS.md")
  list(APPEND copied "${CMAKE_BINARY_DIR}/cora/AGENTS.md")
  # and the examples with their index, which the MCP server serves (cora.mcp, mcp.cmake's list)
  foreach(file IN LISTS mcp_data)
    if(NOT file STREQUAL "AGENTS.md")
      get_filename_component(file_folder "${file}" DIRECTORY)
      add_custom_command(OUTPUT "${CMAKE_BINARY_DIR}/cora/${file}"
                         COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/cora/${file_folder}"
                         COMMAND "${CMAKE_COMMAND}" -E copy "${CMAKE_SOURCE_DIR}/${file}" "${CMAKE_BINARY_DIR}/cora/${file}"
                         DEPENDS "${CMAKE_SOURCE_DIR}/${file}")
      list(APPEND copied "${CMAKE_BINARY_DIR}/cora/${file}")
    endif()
  endforeach()
  # and the code of the library for the tool source: src/ and, as the package has no headers of its
  # own, include/cora with config.h (stage_sources.cmake, mcp.cmake's list of src/)
  set(python_sources_stamp "${CMAKE_BINARY_DIR}/CMakeFiles/python_sources.stamp")
  file(GLOB_RECURSE python_headers CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/include/cora/*.h"
       "${CMAKE_SOURCE_DIR}/include/cora/*.def")
  add_custom_command(OUTPUT "${python_sources_stamp}"
                     COMMAND "${CMAKE_COMMAND}" "-DSOURCE=${CMAKE_SOURCE_DIR}" "-DTO=${CMAKE_BINARY_DIR}/cora"
                             "-DHEADERS=${CMAKE_BINARY_DIR}/include/cora/config.h"
                             -P "${CMAKE_SOURCE_DIR}/scripts/cmake/stage_sources.cmake"
                     COMMAND "${CMAKE_COMMAND}" -E touch "${python_sources_stamp}"
                     DEPENDS ${mcp_sources} ${python_headers} "${CMAKE_BINARY_DIR}/include/cora/config.h"
                             "${CMAKE_SOURCE_DIR}/scripts/cmake/stage_sources.cmake"
                     COMMENT "Staging the sources and headers of the package")
  list(APPEND copied "${python_sources_stamp}")
  # building the module alone (a target of the tests, `--target _cora`) also copies the files:
  # build/cora with the module and without __init__.py is a namespace package, and `import cora`
  # then has no `cora.__file__` and none of the names (#482)
  add_custom_target(python_files DEPENDS ${copied})
  add_dependencies(_cora python_files)

  # the type stubs, written from the signatures of the module just built (scripts/stubs.py), and
  # py.typed (PEP 561) beside them: the editor completes and type-checks `cora`
  set(stub_files "${module_directory}/_cora/__init__.pyi" "${module_directory}/_cora/lean.pyi"
                 "${module_directory}/_cora/alg.pyi"
                 "${module_directory}/_help.pyi" "${module_directory}/_choices.pyi"
                 "${module_directory}/py.typed")
  add_custom_command(OUTPUT ${stub_files}
                     COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=${CMAKE_BINARY_DIR}"
                             "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/scripts/stubs.py" --out "${module_directory}"
                     DEPENDS _cora ${copied} "${CMAKE_SOURCE_DIR}/scripts/stubs.py"
                     COMMENT "Generating cora/_cora/*.pyi")
  add_custom_target(python ALL DEPENDS _cora python_files ${stub_files})

  # the package, stubs included, as the install component `python`: <prefix>/python/cora in the install
  # tree (put <prefix>/python on PYTHONPATH), the top of the wheel when scikit-build-core builds it
  # (pyproject.toml)
  if(SKBUILD)
    set(python_install_dir "cora")
  else()
    set(python_install_dir "python/cora")
  endif()
  install(DIRECTORY "${module_directory}/" DESTINATION "${python_install_dir}" COMPONENT python
          PATTERN "__pycache__" EXCLUDE)

  cora_add_test(python python
                COMMAND "${Python3_EXECUTABLE}" -m unittest discover -s tests/python
                WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
  if(WIN32)
    set(python_path "${CMAKE_BINARY_DIR}")
  else()
    set(python_path "${CMAKE_BINARY_DIR}:$ENV{PYTHONPATH}")
  endif()
  # the examples the tests build and run use this build directory, in the current environment
  set_property(TEST python APPEND PROPERTY ENVIRONMENT "PYTHONPATH=${python_path}"
               "CORACPP_BUILD=${CMAKE_BINARY_DIR}" "CORACPP_ENV=none")
  cora_run_environment(python)
endif()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
