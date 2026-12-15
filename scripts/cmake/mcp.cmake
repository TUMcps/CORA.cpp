# mcp - the MCP server of CORA++: the program cora-mcp and the guide and examples it serves
#
# Included by CMakeLists.txt after install.cmake; the variables are its. The program goes to <build>/bin
# and the data it serves (AGENTS.md, examples/index.md and the examples) to <build>/share/cora, the
# layout of the installation (<prefix>/bin, <prefix>/share/cora), so that the program finds its data
# beside it in both. The Python package carries the same data in its own folder (python.cmake).

# Authors:       Claude Opus 5.5
# Written:       15-December-2026
# Last update:   ---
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

# the data it serves, staged in the build when it changes: the guide, the index, the examples
set(mcp_share "${CMAKE_BINARY_DIR}/share/cora")
file(GLOB mcp_examples RELATIVE "${CMAKE_SOURCE_DIR}" CONFIGURE_DEPENDS
     "${CMAKE_SOURCE_DIR}/examples/python/example_*.py" "${CMAKE_SOURCE_DIR}/examples/cpp/example_*.cpp")
set(mcp_data "AGENTS.md" "examples/index.md" ${mcp_examples})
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

# the installation: the program, and the index and the examples beside AGENTS.md (install.cmake). The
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
