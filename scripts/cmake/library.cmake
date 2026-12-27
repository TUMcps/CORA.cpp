# library - the target cora, built per folder of src/ so that the build reports each folder when done
#
# Included by CMakeLists.txt; lib_sources is its.

# Authors:       Claude Sonnet 5.5, Claude Opus 5.5
# Written:       01-October-2026
# Last update:   25-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

# With CORACPP_PREBUILT the target cora only passes on that file and the flags of a library built here: the
# test jobs of CI share one build of the library. The file must come from the same sources and options.
if(CORACPP_PREBUILT)
  if(NOT EXISTS "${CORACPP_PREBUILT}")
    message(FATAL_ERROR "CORACPP_PREBUILT: ${CORACPP_PREBUILT} does not exist")
  endif()
  add_library(cora INTERFACE)
  target_include_directories(cora INTERFACE "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
                             "$<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/include>" "$<INSTALL_INTERFACE:include>")
  # installed, the file lies in the library folder like one that was built here (the test install/consumer)
  include(GNUInstallDirs)
  get_filename_component(prebuilt_name "${CORACPP_PREBUILT}" NAME)
  install(FILES "${CORACPP_PREBUILT}" DESTINATION "${CMAKE_INSTALL_LIBDIR}")
  target_link_libraries(cora INTERFACE "$<BUILD_INTERFACE:${CORACPP_PREBUILT}>"
                        "$<INSTALL_INTERFACE:$<INSTALL_PREFIX>/${CMAKE_INSTALL_LIBDIR}/${prebuilt_name}>" cora_flags)
  # the documentation generator, which the library waits for and a test runs
  add_dependencies(cora gen_docs)
  if(CORACPP_HAS_TORCH)
    target_link_libraries(cora INTERFACE "$<BUILD_INTERFACE:cora_torch>" "$<INSTALL_INTERFACE:CORA::torch>")
  endif()
  return()
endif()

# A folder of src/ is a group: src/<top>/<class>/ for a class folder, src/<top>/ otherwise. Each
# group is an object library; once its objects are built, a stamp prints "ok <group>", and the top
# folders that have class folders print a summary after their classes.
if(WIN32)
  set(done_mark "ok")  # the Windows console does not show UTF-8 by default
else()
  set(done_mark "✔")
endif()

# the library is built per folder of src/ (one level below a top folder, private/ aside)
set(group_names "")
foreach(source IN LISTS lib_sources)
  # the generated sources (scripts/cmake/docs.cmake) lie in the build directory, in the folders of src/ they stand for
  if(source MATCHES "^${generated_dir}/")
    file(RELATIVE_PATH relative "${generated_dir}" "${source}")
  else()
    file(RELATIVE_PATH relative "${CMAKE_SOURCE_DIR}/src" "${source}")
  endif()
  string(REPLACE "/" ";" parts "${relative}")
  list(LENGTH parts count)
  list(GET parts 0 top)
  set(leaf "${top}")
  if(count GREATER 2)
    list(GET parts 1 second)
    if(NOT second STREQUAL "private")
      set(leaf "${top}/${second}")
    endif()
  endif()
  # every source joins the group of its leaf folder; a new group remembers its top folder
  string(MAKE_C_IDENTIFIER "${leaf}" id)
  list(APPEND group_${id}_sources "${source}")
  if(NOT leaf IN_LIST group_names)
    list(APPEND group_names "${leaf}")
    set(group_${id}_leaf "${leaf}")
    set(group_${id}_top "${top}")
  endif()
endforeach()

# the top folders that have class folders
set(top_names "")
foreach(leaf IN LISTS group_names)
  string(MAKE_C_IDENTIFIER "${leaf}" id)
  if(NOT leaf STREQUAL group_${id}_top)
    list(APPEND top_names "${group_${id}_top}")
  endif()
endforeach()
list(REMOVE_DUPLICATES top_names)

# one custom target per line of the report; each waits for the one before, so that the report reads
# as a tree whatever order the objects finish in (the objects themselves do not wait for it)
set(report_script "${CMAKE_SOURCE_DIR}/scripts/cmake/progress_stamp.cmake")
# Ninja shows a step by its comment (else by its whole command); Makefiles print every comment.
if(CMAKE_GENERATOR MATCHES "Ninja")
  set(report_comment "reporting the build")
else()
  set(report_comment "")
endif()
# The files a line covers go into a file, one per line and per configuration: a folder's object
# list passes cmd.exe's 8191 characters on Windows (src/sets/interval/ alone has 105 objects).
function(cora_report name covers stamp label bold previous)
  set(list_file "${CMAKE_BINARY_DIR}/progress/${name}-$<CONFIG>.txt")
  file(GENERATE OUTPUT "${list_file}" CONTENT "${covers}")
  add_custom_target(${name}
    COMMENT "${report_comment}"
    COMMAND ${CMAKE_COMMAND} "-DCOVERS_FILE=${list_file}" "-DSTAMP=${stamp}" "-DLABEL=${label}"
            "-DBOLD=${bold}" -P "${report_script}"
    VERBATIM)
  if(previous)
    add_dependencies(${name} ${previous})
  endif()
endfunction()

# the folders become targets in a fixed order, so that the progress lines read the same each time
list(SORT group_names)
set(tops "")
foreach(leaf IN LISTS group_names)
  string(MAKE_C_IDENTIFIER "${leaf}" id)
  list(APPEND tops "${group_${id}_top}")
endforeach()
list(REMOVE_DUPLICATES tops)

set(object_expressions "")
set(previous "")
foreach(top IN LISTS tops)
  set(top_stamps "")
  foreach(leaf IN LISTS group_names)
    string(MAKE_C_IDENTIFIER "${leaf}" id)
    if(NOT group_${id}_top STREQUAL top)
      continue()
    endif()
    # one object library per group, with the include paths and flags of the library
    add_library(cora_${id} OBJECT ${group_${id}_sources})
    target_include_directories(cora_${id} PUBLIC "${CMAKE_SOURCE_DIR}/include" "${CMAKE_BINARY_DIR}/include"
                               PRIVATE "${CMAKE_SOURCE_DIR}/src")
    target_link_libraries(cora_${id} PUBLIC cora_flags)
    add_dependencies(cora_${id} generated_docs)
    if(CORACPP_HAS_TORCH)
      target_link_libraries(cora_${id} PUBLIC cora_torch)
    endif()
    list(APPEND object_expressions "$<TARGET_OBJECTS:cora_${id}>")

    # a class folder is indented under its top folder, whose summary follows
    # the label of the progress line of this folder: a top folder alone, its files, or a subfolder
    if(NOT top IN_LIST top_names)
      set(label "${done_mark} ${leaf}/")
    elseif(leaf STREQUAL top)
      set(label "  ${done_mark} ${leaf}/ (files)")
    else()
      set(label "  ${done_mark} ${leaf}/")
    endif()
    # a progress line per group, printed when its objects were rebuilt
    set(stamp "${CMAKE_BINARY_DIR}/progress/${id}.stamp")
    cora_report(cora_done_${id} "$<JOIN:$<TARGET_OBJECTS:cora_${id}>,\n>" "${stamp}" "${label}" OFF
                "${previous}")
    add_dependencies(cora_done_${id} cora_${id})
    list(APPEND top_stamps "${stamp}")
    set(previous cora_done_${id})
  endforeach()
  if(top IN_LIST top_names)
    string(REPLACE ";" "\n" covers "${top_stamps}")
    cora_report(cora_done_top_${top} "${covers}" "${CMAKE_BINARY_DIR}/progress/top_${top}.stamp"
                "${done_mark} ${top}/" ON "${previous}")
    set(previous cora_done_top_${top})
  endif()
endforeach()
add_custom_target(cora_progress DEPENDS ${previous})

# the library is the union of the object libraries; it waits for the progress lines. Static, but shared
# with CORACPP_SHARED (development and test builds, not MSVC): a change then relinks the library alone,
# not each of the about 1100 programs that link it.
if(CORACPP_SHARED_VALUE)
  add_library(cora SHARED ${object_expressions})
else()
  add_library(cora STATIC ${object_expressions})
endif()
add_dependencies(cora cora_progress)
target_include_directories(cora PUBLIC "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
                           "$<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/include>" "$<INSTALL_INTERFACE:include>")
target_link_libraries(cora PUBLIC cora_flags)
if(CORACPP_HAS_TORCH)
  # installed, libtorch is CORA::torch, which CORAConfig.cmake defines from the recorded torch path
  target_link_libraries(cora PUBLIC "$<BUILD_INTERFACE:cora_torch>" "$<INSTALL_INTERFACE:CORA::torch>")
  # a shared library finds libtorch once installed, too: CMake drops the build RPATH on installing
  if(CORACPP_SHARED_VALUE AND CORACPP_TORCH_LIB)
    set_target_properties(cora PROPERTIES INSTALL_RPATH "${CORACPP_TORCH_LIB}")
  endif()
endif()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
