// priv_data_folders - the folders that hold AGENTS.md and examples/ for the MCP server
//
// The folders of the options as given; without them share/cora beside the program (the build
// stages it in <build>/share/cora beside <build>/bin, the installation in <prefix>/share/cora
// beside <prefix>/bin) and share/cora of the installation the library was built for, those of
// them that exist. The Python package gives its own folder, which holds both.
//
// Syntax:
//           folders = priv_data_folders(given);
//
// Inputs:
//           given - the folders of the options; empty for the default ones
//
// Outputs:
//           folders - the folders to search, in order
//
// See also: priv.h, priv_find_file

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no server for AI assistants.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/mcp/private/priv.h"

#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#elif defined(__APPLE__)
#include <cstdint>
#include <mach-o/dyld.h>
#endif

// the share/cora of the installation (set by scripts/cmake/install.cmake)
#ifndef CORACPP_DATA_DIR
#define CORACPP_DATA_DIR ""
#endif

namespace cora::mcp {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The file of the running program; empty if the system does not say.
std::filesystem::path aux_program() {
#ifdef _WIN32
    std::wstring path(32768, L'\0');
    const DWORD n = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    path.resize(n);
    return path;
#elif defined(__APPLE__)
    char path[4096];
    uint32_t size = sizeof(path);
    return _NSGetExecutablePath(path, &size) == 0 ? std::filesystem::path(path)
                                                  : std::filesystem::path();
#else
    std::error_code error;
    return std::filesystem::read_symlink("/proc/self/exe", error);
#endif
}

/// The folders among the candidates that exist.
std::vector<std::string> aux_existing(const std::vector<std::filesystem::path> &candidates) {
    std::vector<std::string> folders;
    for (const std::filesystem::path &folder : candidates) {
        std::error_code error;
        if (!folder.empty() && std::filesystem::is_directory(folder, error)) {
            folders.push_back(folder.string());
        }
    }
    return folders;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<std::string> priv_data_folders(const std::vector<std::string> &given) {
    // 1. the given folders as they are
    if (!given.empty()) {
        return given;
    }
    // 2. share/cora beside the program, and of the installation
    const std::filesystem::path program = aux_program();
    const std::vector<std::filesystem::path> candidates = {
        program.empty() ? std::filesystem::path()
                        : program.parent_path().parent_path() / "share" / "cora",
        std::filesystem::path(CORACPP_DATA_DIR)};
    // 3. result: those that exist
    return aux_existing(candidates);
}

} // namespace cora::mcp

// ---------------------------------------  END OF CODE  ---------------------------------------- //
