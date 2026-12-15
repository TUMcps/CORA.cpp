# mcp - the MCP server of CORA++: the program cora-mcp and the guide, docs and examples it serves
#
# Included by CMakeLists.txt after install.cmake; the variables are its. The program goes to <build>/bin
# and the data it serves (AGENTS.md, the project docs of docs/index.md with the index, examples/index.md
# and the examples) to <build>/share/cora, each file at its path in the repository (share/cora/docs/
# CONTRIBUTING.md, share/cora/README.md), so that the links between the docs still hold; this is the
# layout of the installation (<prefix>/bin, <prefix>/share/cora), so that the program finds its data
# beside it in both. The Python package carries the same data in its own folder (python.cmake).

# Authors:       Claude Opus 5.5
# Written:       15-December-2026
# Last update:   15-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

# the program, linked to the library, beside share/cora
add_executable(cora-mcp "${CMAKE_SOURCE_DIR}/src/global/mcp/cora_mcp.cpp")
target_link_libraries(cora-mcp PRIVATE cora)
set(mcp_bin "${CMAKE_BINARY_DIR}/bin")
set_target_properties(cora-mcp PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${mcp_bin}"
  RUNTIME_OUTPUT_DIRECTORY_DEBUG "${mcp_bin}" RUNTIME_OUTPUT_DIRECTORY_RELEASE "${mcp_bin}"
  RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${mcp_bin}")
# the installed program finds the library in ../lib
if(APPLE)
  set_target_properties(cora-mcp PROPERTIES INSTALL_RPATH "@loader_path/../${CMAKE_INSTALL_LIBDIR}")
elseif(NOT WIN32)
  set_target_properties(cora-mcp PROPERTIES INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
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
add_custom_target(mcp_data DEPENDS ${mcp_staged})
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
# the library looks for the data of the installation there too (a program of one's own that serves)
set_source_files_properties("${CMAKE_SOURCE_DIR}/src/global/mcp/private/priv_data_folders.cpp" PROPERTIES
                            COMPILE_DEFINITIONS "CORACPP_DATA_DIR=\"${CMAKE_INSTALL_FULL_DATADIR}/cora\"")

# ----------------------------------------  END OF CODE  ----------------------------------------- #
