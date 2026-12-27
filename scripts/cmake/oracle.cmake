# oracle - the CORALean oracle that the lean tests, examples and Python package run against
#
# Included by CMakeLists.txt. CORACPP_ORACLE is OFF, DOWNLOAD (the release pinned in
# scripts/coralean.cmake) or a command that starts the oracle; the tests skip what needs it when OFF.

# Authors:       Claude Sonnet 5.5
# Written:       30-September-2026
# Last update:   27-December-2026
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

set(CORACPP_ORACLE "OFF" CACHE STRING "The CORALean oracle: OFF, DOWNLOAD, or the command that starts it")

# The command of the oracle, fetching the pinned release if asked to.
function(cora_oracle_command out)
  set(setting "${CORACPP_ORACLE}")
  if(setting STREQUAL "DOWNLOAD")
    include("${CMAKE_SOURCE_DIR}/scripts/coralean.cmake")
    if(CORALEAN_VERSION STREQUAL "unpublished" OR CORALEAN_ARCHIVE_SHA256 STREQUAL "")
      message(FATAL_ERROR "CORACPP_ORACLE=DOWNLOAD: no CORALean oracle is pinned yet; "
                          "point CORACPP_ORACLE at a local build instead (docs/CONTRIBUTING.md)")
    endif()
    # a present file with the pinned hash is not fetched again
    set(directory "${CMAKE_BINARY_DIR}/coralean/${CORALEAN_VERSION}")
    set(archive "${directory}/${CORALEAN_ARCHIVE}")
    # a failed transfer is tried again: the last one with the hash, which ends the configuration
    foreach(wait 5 20 60 180)
      if(NOT EXISTS "${archive}")
        file(DOWNLOAD "${CORALEAN_URL}/${CORALEAN_ARCHIVE}" "${archive}" STATUS result SHOW_PROGRESS)
        list(GET result 0 status)
        # no half archive is left behind
        if(status)
          file(REMOVE "${archive}")
          message(STATUS "CORALean oracle: ${result}, next try in ${wait} s")
          execute_process(COMMAND "${CMAKE_COMMAND}" -E sleep ${wait})
        endif()
      endif()
    endforeach()
    # checks the hash; fetches the archive only if it is not there yet
    file(DOWNLOAD "${CORALEAN_URL}/${CORALEAN_ARCHIVE}" "${archive}"
         EXPECTED_HASH SHA256=${CORALEAN_ARCHIVE_SHA256} SHOW_PROGRESS)
    set(file "${directory}/${CORALEAN_ORACLE_ASSET}")
    if(NOT EXISTS "${file}")
      file(ARCHIVE_EXTRACT INPUT "${archive}" DESTINATION "${directory}")
    endif()
    file(CHMOD "${file}" PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE)
    set(setting "${file}")
  endif()
  set(${out} "${setting}" PARENT_SCOPE)
endfunction()

set(coracpp_oracle_env "")
if(NOT CORACPP_ORACLE STREQUAL "OFF")
  cora_oracle_command(command)
  set(coracpp_oracle_env "CORACPP_ORACLE=${command}")
  message(STATUS "CORALean oracle: ${command}")
endif()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
