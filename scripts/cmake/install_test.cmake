# install_test - installs the build into BUILD/install-test and builds and runs a tiny consumer
#
# against it (tests/install/consumer), with the compile and link flags of the build (a sanitized
# or coverage static library needs its runtime at the link); the ctest install/consumer.
#
#   cmake -DBUILD=build -DSOURCE=. -DGENERATOR=Ninja -DCXX=g++ -DCXX_FLAGS= -DLINK_FLAGS= -DCONFIG=Release -P install_test.cmake

# Authors:       Claude Sonnet 5.5
# Written:       02-November-2026
# Last update:   15-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

set(prefix "${BUILD}/install-test/prefix")
set(consumer "${BUILD}/install-test/consumer")
file(REMOVE_RECURSE "${BUILD}/install-test")
if(NOT CONFIG)
  set(CONFIG Release)
endif()
# the installed programs first: a CI shard builds only its test programs, not cora-mcp
execute_process(COMMAND "${CMAKE_COMMAND}" --build "${BUILD}" --target cora-mcp --config "${CONFIG}"
                OUTPUT_QUIET COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${CMAKE_COMMAND}" --install "${BUILD}" --prefix "${prefix}" --config "${CONFIG}"
                OUTPUT_QUIET COMMAND_ERROR_IS_FATAL ANY)
# the program is OPTIONAL in install(): here it was built, so it must be installed
file(GLOB server "${prefix}/bin/cora-mcp" "${prefix}/bin/cora-mcp.exe")
if(NOT server)
  message(FATAL_ERROR "install/consumer: cora-mcp is not installed in ${prefix}/bin")
endif()
# and the docs it serves, at their paths in the repository (mcp.cmake)
if(NOT EXISTS "${prefix}/share/cora/docs/index.md" OR NOT EXISTS "${prefix}/share/cora/docs/CONTRIBUTING.md")
  message(FATAL_ERROR "install/consumer: the docs of cora-mcp are not installed in ${prefix}/share/cora/docs")
endif()
# and the code it serves: the installed server reads a header and a source file of the installation,
# marked here so that the copies of the repository cannot stand in for them
set(reduce "${prefix}/share/cora/src/sets/zonotope/reduce.cpp")
set(header "${prefix}/include/cora/sets/zonotope/zonotope.h")
if(NOT EXISTS "${reduce}")
  message(FATAL_ERROR "install/consumer: the sources of cora-mcp are not installed in ${prefix}/share/cora/src")
endif()
file(APPEND "${reduce}" "// the installed reduce.cpp\n")
file(APPEND "${header}" "// the installed zonotope.h\n")
# the installed program asked for the code of a name and for the header
file(WRITE "${BUILD}/install-test/source.jsonl"
     "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"source\",\"arguments\":{\"name\":\"Zonotope.reduce\"}}}\n"
     "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"source\",\"arguments\":{\"path\":\"include/cora/sets/zonotope/zonotope.h\"}}}\n")
execute_process(COMMAND "${server}" INPUT_FILE "${BUILD}/install-test/source.jsonl" OUTPUT_VARIABLE replies
                RESULT_VARIABLE served)
if(NOT served EQUAL 0 OR NOT replies MATCHES "the installed reduce.cpp" OR NOT replies MATCHES "the installed zonotope.h")
  message(FATAL_ERROR "install/consumer: cora-mcp does not serve the installed code: ${replies}")
endif()
execute_process(COMMAND "${CMAKE_COMMAND}" -S "${SOURCE}/tests/install/consumer" -B "${consumer}"
                        -G "${GENERATOR}" "-DCMAKE_CXX_COMPILER=${CXX}" "-DCMAKE_CXX_FLAGS=${CXX_FLAGS}" "-DCMAKE_EXE_LINKER_FLAGS=${LINK_FLAGS}"
                        "-DCMAKE_BUILD_TYPE=${CONFIG}"
                        "-DCMAKE_PREFIX_PATH=${prefix}"
                RESULT_VARIABLE configured)
if(NOT configured EQUAL 0)
  message(FATAL_ERROR "install/consumer: find_package(CORA) failed against ${prefix}")
endif()
# the consumer is built and run: the installed package must work end to end
execute_process(COMMAND "${CMAKE_COMMAND}" --build "${consumer}" --config "${CONFIG}"
                COMMAND_ERROR_IS_FATAL ANY)
file(GLOB_RECURSE program "${consumer}/consumer" "${consumer}/consumer.exe")
list(GET program 0 program)
execute_process(COMMAND "${program}" RESULT_VARIABLE ran OUTPUT_VARIABLE out ERROR_VARIABLE out)
message("${out}")
if(NOT ran EQUAL 0)
  message(FATAL_ERROR "install/consumer: the program failed")
endif()
# the C++ program of README.md
file(GLOB_RECURSE program "${consumer}/quickstart" "${consumer}/quickstart.exe")
list(GET program 0 program)
execute_process(COMMAND "${program}" OUTPUT_VARIABLE out ERROR_VARIABLE out)
if(NOT out MATCHES "^verified")
  message(FATAL_ERROR "install/consumer: the quickstart of README.md printed: ${out}")
endif()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
