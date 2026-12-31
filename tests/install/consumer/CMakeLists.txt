# CMakeLists - a program outside CORA.cpp that finds the installed package (the ctest install/consumer)

# Authors:       Claude Sonnet 5.5
# Written:       02-November-2026
# Last update:   30-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

cmake_minimum_required(VERSION 3.22)
project(consumer LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(CORA REQUIRED)
add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE CORA::cora)

# the C++ program of README.md's quickstart, as it stands there
file(READ "${CMAKE_CURRENT_LIST_DIR}/../../../README.md" readme)
string(FIND "${readme}" "```cpp\n" start)
if(start EQUAL -1)
  message(FATAL_ERROR "README.md: no C++ program in the quickstart")
endif()
math(EXPR start "${start} + 7")
string(SUBSTRING "${readme}" ${start} -1 readme)
string(FIND "${readme}" "```" end)
string(SUBSTRING "${readme}" 0 ${end} quickstart)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/quickstart.cpp" "${quickstart}")
add_executable(quickstart "${CMAKE_CURRENT_BINARY_DIR}/quickstart.cpp")
target_link_libraries(quickstart PRIVATE CORA::cora)

# ----------------------------------------  END OF CODE  ----------------------------------------- #
