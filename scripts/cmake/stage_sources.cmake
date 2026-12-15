# stage_sources - copies the code of the library that the MCP tool source serves into a folder
#
# The .cpp, .h and .def files of src/ go to TO/src, and with HEADERS those of include/cora (with the
# config.h of the build) to TO/include/cora, each at its path in the repository. file(COPY) keeps the
# time of a file that did not change. The custom commands of mcp.cmake (<build>/share/cora) and
# python.cmake (the package folder, which has no include/ of its own) run it when a file changes.
#
#   cmake -DSOURCE=<repository> -DTO=<folder> [-DHEADERS=<build>/include/cora/config.h] -P stage_sources.cmake

# Authors:       Claude Opus 5.5
# Written:       15-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

# the library's sources, without the folders of the Python package's own files
file(COPY "${SOURCE}/src/" DESTINATION "${TO}/src" FILES_MATCHING PATTERN "*.cpp" PATTERN "*.h" PATTERN "*.def"
     REGEX "/global/python/cora$" EXCLUDE)
# the public headers, and the config.h that the build wrote from config.h.in
if(HEADERS)
  file(COPY "${SOURCE}/include/cora/" DESTINATION "${TO}/include/cora" FILES_MATCHING PATTERN "*.h" PATTERN "*.def")
  file(COPY "${HEADERS}" DESTINATION "${TO}/include/cora")
endif()

# ----------------------------------------  END OF CODE  ----------------------------------------- #
