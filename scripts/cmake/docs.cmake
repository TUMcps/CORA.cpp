# docs - the documentation generated from the headers: the records of help and the docstrings of the bindings
#
# Included by CMakeLists.txt before library.cmake; adds the generated records to lib_sources. The program
# scripts/gen_docs.cpp is built first, as a program of the machine that builds, and runs when a header, the
# documentation block of a source file or a binding changes. It writes into <build>/generated/ (global/doc_records.cpp
# for the library, global/python/docstrings.{h,cpp} for the Python module, documented_names.txt for the tests);
# nothing generated is committed.

# Authors:       Claude Sonnet 5.5
# Written:       10-December-2026
# Last update:   14-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

set(generated_dir "${CMAKE_BINARY_DIR}/generated")

# the program: the standard library only, so that it builds with every compiler the library does
add_executable(gen_docs "${CMAKE_SOURCE_DIR}/scripts/gen_docs.cpp")
target_compile_features(gen_docs PRIVATE cxx_std_20)
if(MSVC)
  target_compile_options(gen_docs PRIVATE /utf-8 /EHsc /W4)
  if(CORACPP_WERROR)
    target_compile_options(gen_docs PRIVATE /WX)
  endif()
else()
  target_compile_options(gen_docs PRIVATE -Wall -Wextra)
  # GCC 13 reports a false -Wmaybe-uninitialized inside std::regex (a moved-from std::function in
  # libstdc++'s NFA construction); -Werror would make it fatal, so only this warning is exempted here
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(gen_docs PRIVATE -Wno-maybe-uninitialized)
  endif()
  if(CORACPP_WERROR)
    target_compile_options(gen_docs PRIVATE -Werror)
  endif()
endif()

# what it reads: the public headers, the first comment block of the source files, the bindings
file(GLOB_RECURSE doc_inputs CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/include/cora/*.h" "${CMAKE_SOURCE_DIR}/src/*.cpp"
     "${CMAKE_SOURCE_DIR}/src/global/python/bindings/bindings.h")
# and the examples, which the records name where they use a function
file(GLOB doc_examples CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/examples/cpp/example_*.cpp"
     "${CMAKE_SOURCE_DIR}/examples/python/example_*.py")
list(APPEND doc_inputs ${doc_examples})
set(doc_files "${generated_dir}/global/doc_records.cpp" "${generated_dir}/global/python/docstrings.h"
              "${generated_dir}/global/python/docstrings.cpp" "${generated_dir}/documented_names.txt")
add_custom_command(OUTPUT ${doc_files}
                   COMMAND gen_docs "${CMAKE_SOURCE_DIR}" "${generated_dir}"
                   DEPENDS gen_docs ${doc_inputs}
                   COMMENT "Generating the documentation from the headers"
                   VERBATIM)
# one target owns the command, so that the library and the Python module both wait for it
add_custom_target(generated_docs DEPENDS ${doc_files})

list(APPEND lib_sources "${generated_dir}/global/doc_records.cpp")

# ----------------------------------------  END OF CODE  ----------------------------------------- #
