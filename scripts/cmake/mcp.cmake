# mcp - the MCP server of CORA++: the program cora-mcp and the guide, docs, examples and code it serves
#
# Included by CMakeLists.txt after install.cmake; the variables are its. The program goes to <build>/bin
# and the data it serves (AGENTS.md, the project docs of docs/index.md with the index, examples/index.md
# and the examples, and the code of src/ for the tool source) to <build>/share/cora, each file at its
# path in the repository (share/cora/docs/CONTRIBUTING.md, share/cora/README.md, share/cora/src/...),
# so that the links between the docs still hold; this is the layout of the installation (<prefix>/bin,
# <prefix>/share/cora), so that the program finds its data beside it in both. The Python package
# carries the same data in its own folder, with include/ too (python.cmake).

# Authors:       Claude Opus 5.5, Claude Sonnet 5.6
# Written:       15-December-2026
# Last update:   22-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

# the program, linked to the library, beside share/cora
add_executable(cora-mcp "${CMAKE_SOURCE_DIR}/src/global/mcp/cora_mcp.cpp")
target_link_libraries(cora-mcp PRIVATE cora)
set(mcp_bin "${CMAKE_BINARY_DIR}/bin")
set_target_properties(cora-mcp PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${mcp_bin}"
  RUNTIME_OUTPUT_DIRECTORY_DEBUG "${mcp_bin}" RUNTIME_OUTPUT_DIRECTORY_RELEASE "${mcp_bin}"
  RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${mcp_bin}")
# the installed program finds the library in ../lib and, beside it, the libraries the library links
# (the directory of libtorch in a torch build: CMake drops the build RPATH on installing)
set_target_properties(cora-mcp PROPERTIES INSTALL_RPATH_USE_LINK_PATH TRUE)
if(APPLE)
  set_target_properties(cora-mcp PROPERTIES INSTALL_RPATH "@loader_path/../${CMAKE_INSTALL_LIBDIR}")
elseif(NOT WIN32)
  set_target_properties(cora-mcp PROPERTIES INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
endif()
# CMake's link path leaves out directories inside the source and build trees, where the downloaded
# libtorch and the .venv of the torch presets lie
if(CORACPP_TORCH_LIB AND NOT WIN32)
  set_property(TARGET cora-mcp APPEND PROPERTY INSTALL_RPATH "${CORACPP_TORCH_LIB}")
endif()

# the docs it serves: the links of docs/index.md (scripts/gen_docs_index.py), relative to docs/
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/docs/index.md")
file(STRINGS "${CMAKE_SOURCE_DIR}/docs/index.md" mcp_doc_lines REGEX "^- \\[")
set(mcp_docs "docs/index.md")
foreach(line IN LISTS mcp_doc_lines)  # a summary with ';' splits its line: the rest matches no link
  if(line MATCHES "^- \\[[^]]*\\]\\(([^)]*)\\)")
    cmake_path(SET doc_path NORMALIZE "docs/${CMAKE_MATCH_1}")
    list(APPEND mcp_docs "${doc_path}")
  endif()
endforeach()

# the data it serves, staged in the build when it changes: the guide, the docs, the examples
set(mcp_share "${CMAKE_BINARY_DIR}/share/cora")
file(GLOB mcp_examples RELATIVE "${CMAKE_SOURCE_DIR}" CONFIGURE_DEPENDS
     "${CMAKE_SOURCE_DIR}/examples/python/example_*.py" "${CMAKE_SOURCE_DIR}/examples/cpp/example_*.cpp")
set(mcp_data "AGENTS.md" ${mcp_docs} "examples/index.md" ${mcp_examples})
list(REMOVE_DUPLICATES mcp_data)
set(mcp_staged)
foreach(file IN LISTS mcp_data)
  get_filename_component(file_folder "${file}" DIRECTORY)
  add_custom_command(OUTPUT "${mcp_share}/${file}"
                     COMMAND "${CMAKE_COMMAND}" -E make_directory "${mcp_share}/${file_folder}"
                     COMMAND "${CMAKE_COMMAND}" -E copy "${CMAKE_SOURCE_DIR}/${file}" "${mcp_share}/${file}"
                     DEPENDS "${CMAKE_SOURCE_DIR}/${file}")
  list(APPEND mcp_staged "${mcp_share}/${file}")
endforeach()
# and the code of the library for the tool source, at share/cora/src (stage_sources.cmake)
file(GLOB_RECURSE mcp_sources CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/src/*.cpp" "${CMAKE_SOURCE_DIR}/src/*.h"
     "${CMAKE_SOURCE_DIR}/src/*.def")
set(mcp_sources_stamp "${CMAKE_BINARY_DIR}/CMakeFiles/mcp_sources.stamp")
add_custom_command(OUTPUT "${mcp_sources_stamp}"
                   COMMAND "${CMAKE_COMMAND}" "-DSOURCE=${CMAKE_SOURCE_DIR}" "-DTO=${mcp_share}"
                           -P "${CMAKE_SOURCE_DIR}/scripts/cmake/stage_sources.cmake"
                   COMMAND "${CMAKE_COMMAND}" -E touch "${mcp_sources_stamp}"
                   DEPENDS ${mcp_sources} "${CMAKE_SOURCE_DIR}/scripts/cmake/stage_sources.cmake"
                   COMMENT "Staging the sources that cora-mcp serves")
add_custom_target(mcp_data DEPENDS ${mcp_staged} "${mcp_sources_stamp}")
add_dependencies(cora-mcp mcp_data)

# the installation: the program, and the docs and the examples beside AGENTS.md (install.cmake). The
# program is OPTIONAL: a build of the target cora alone (ci.yml's job instructions) installs the library
# without it; a full build has it, and install/consumer builds it and checks that it is installed.
install(TARGETS cora-mcp RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}" OPTIONAL)
foreach(file IN LISTS mcp_data)
  if(NOT file STREQUAL "AGENTS.md")
    get_filename_component(file_folder "${file}" DIRECTORY)
    install(FILES "${CMAKE_SOURCE_DIR}/${file}" DESTINATION "${CMAKE_INSTALL_DATADIR}/cora/${file_folder}")
  endif()
endforeach()
install(DIRECTORY "${CMAKE_SOURCE_DIR}/src/" DESTINATION "${CMAKE_INSTALL_DATADIR}/cora/src"
        FILES_MATCHING PATTERN "*.cpp" PATTERN "*.h" PATTERN "*.def" REGEX "/global/python/cora$" EXCLUDE)
# the library looks for the data of the installation there too (a program of one's own that serves)
set_source_files_properties("${CMAKE_SOURCE_DIR}/src/global/mcp/private/priv_data_folders.cpp" PROPERTIES
                            COMPILE_DEFINITIONS "CORACPP_DATA_DIR=\"${CMAKE_INSTALL_FULL_DATADIR}/cora\"")
# the links of the tool source: the commit of this checkout at configure time ("" outside git, then
# main), and the repository as the last place of the files
find_package(Git QUIET)
set(mcp_commit "")
if(GIT_FOUND)
  execute_process(COMMAND "${GIT_EXECUTABLE}" rev-parse --show-toplevel HEAD WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
                  OUTPUT_VARIABLE mcp_git OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE mcp_git_failed ERROR_QUIET)
  # only a checkout of this repository, not a folder inside another one (an unpacked sdist)
  string(REPLACE "\n" ";" mcp_git "${mcp_git}")
  list(LENGTH mcp_git mcp_git_lines)
  if(mcp_git_failed EQUAL 0 AND mcp_git_lines EQUAL 2)
    list(GET mcp_git 0 mcp_top)
    file(REAL_PATH "${mcp_top}" mcp_top)
    file(REAL_PATH "${CMAKE_SOURCE_DIR}" mcp_root)
    if(mcp_top STREQUAL mcp_root)
      list(GET mcp_git 1 mcp_commit)
    endif()
  endif()
endif()
set_source_files_properties("${CMAKE_SOURCE_DIR}/src/global/mcp/private/priv_tool_source.cpp" PROPERTIES
                            COMPILE_DEFINITIONS "CORACPP_GIT_COMMIT=\"${mcp_commit}\";CORACPP_SOURCE_DIR=\"${CMAKE_SOURCE_DIR}\"")

# ----------------------------------------  END OF CODE  ----------------------------------------- #
