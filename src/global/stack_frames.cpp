// stack_frames - the frames of the user's code under an uncaught error, as Python's traceback
//
// Syntax:
//           std::vector<void *> addresses = capture_frames();
//           std::vector<Frame> frames = user_frames(addresses, false);
//
// See also: global/stack_frames.h, global/terminal.cpp

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       14-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB shows the stack of an error in its own Command Window.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/stack_frames.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <ranges>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if !defined(_WIN32) && (defined(__linux__) || defined(__APPLE__))
#define CORA_HAS_BACKTRACE 1
#include <cxxabi.h>
#include <dlfcn.h>
#include <execinfo.h>
#endif

namespace cora::detail {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

#ifdef CORA_HAS_BACKTRACE

/// The most frames kept.
constexpr int kMaxFrames = 48;

/// The runtime libraries under the user's program: libc, libstdc++, libgomp and the loader, on
/// macOS libc++, the libsystem_* libraries (a thread's start) and dyld.
constexpr std::array<std::string_view, 10> kRuntime = {
    "libc.",      "libstdc++", "libgomp", "libm.",      "libgcc",
    "libpthread", "ld-linux",  "libc++",  "libsystem_", "dyld"};

/// Whether the mangled `symbol` is a function of std. A template's demangled name begins with its
/// return type ("void* std::__1::__thread_proxy<...>"), so the name alone does not tell.
bool aux_in_std(std::string_view symbol) {
    // 1. result: nested in std, or std's own short form
    return symbol.starts_with("_ZSt") || symbol.starts_with("_ZNSt") ||
           symbol.starts_with("_ZNKSt");
}

/// `symbol` demangled, without its parameter list ("ns::f(int) const" is "ns::f").
std::string aux_function(const char *symbol) {
    // 1. the demangled name, else the symbol as it is
    int status = 0;
    char *demangled = abi::__cxa_demangle(symbol, nullptr, nullptr, &status);
    std::string name = demangled != nullptr && status == 0 ? demangled : symbol;
    // NOLINTNEXTLINE(cppcoreguidelines-no-malloc,cppcoreguidelines-owning-memory): __cxa_demangle's
    std::free(demangled);
    // 2. the parameter list: from the "(" that matches the last ")" to the end
    int depth = 0;
    for (std::size_t i = name.rfind(')') == std::string::npos ? 0 : name.rfind(')') + 1; i-- > 0;) {
        depth += name[i] == ')' ? 1 : name[i] == '(' ? -1 : 0;
        if (depth == 0) {
            name.erase(i);
            break;
        }
    }
    // 3. result
    return name;
}

/// The last part of a path.
std::string aux_basename(const char *path) {
    const std::string_view full(path != nullptr ? path : "");
    return std::string(full.substr(full.find_last_of('/') + 1));
}


// The frames --------------------------------------------------------------------------------------

/// The frame of the return address `address`: the module and, if its symbol table has it, the name.
Frame aux_frame(void *address, bool &in_std) {
    // 1. the call is one byte before the address it returns to
    char *call = static_cast<char *>(address) - 1;
    // 2. the module and the symbol around it
    Dl_info info{};
    Frame frame;
    if (dladdr(call, &info) != 0) {
        frame.module = aux_basename(info.dli_fname);
        frame.offset = static_cast<std::size_t>(call - static_cast<char *>(info.dli_fbase)) + 1;
        frame.function = info.dli_sname != nullptr ? aux_function(info.dli_sname) : "";
        in_std = info.dli_sname != nullptr && aux_in_std(info.dli_sname);
    }
    // 3. result
    return frame;
}


// The library -------------------------------------------------------------------------------------

/// Whether a frame belongs to the library or the runtime under the user's program.
bool aux_is_library(const Frame &frame) {
    // 1. the library itself, named or in its shared library
    const std::string_view function = frame.function;
    if (function.starts_with("cora::") || frame.module.starts_with("libcora")) {
        return true;
    }
    // 2. the runtime: the C library's start, the loader and the standard library
    if (function.starts_with("std::") || function.starts_with("__") ||
        function.starts_with("_start") || function.starts_with("_init") ||
        function.starts_with("_dl_")) {
        return true;
    }
    // 3. the runtime libraries
    if (std::ranges::any_of(kRuntime,
                            [&](std::string_view m) { return frame.module.starts_with(m); })) {
        return true;
    }
    // 4. result: a frame without a name in another shared library
    return function.empty() && frame.module.starts_with("lib");
}

/// The return addresses of the calling stack, without the frame of this function.
[[gnu::noinline]] std::vector<void *> aux_capture() {
    // 1. the return addresses of the stack
    void *addresses[kMaxFrames];
    const int count = backtrace(addresses, kMaxFrames);
    // 2. result: the first is the return into this function
    return std::vector<void *>(addresses + 1, addresses + std::max(count, 1));
}

/// The frames of `addresses`, from the outermost, the user's only unless `full`: a function of the
/// library without a symbol (static, in an anonymous namespace) is told by lying inside the
/// outermost frame of the library.
std::vector<Frame> aux_frames(const std::vector<void *> &addresses, bool full) {
    std::vector<Frame> frames;
    // 1. every address, from the outermost
    bool inside = false;
    for (void *address : addresses | std::views::reverse) {
        bool in_std = false;
        Frame frame = aux_frame(address, in_std);
        inside = inside || frame.function.starts_with("cora::");
        if (full || !(in_std || aux_is_library(frame) || (inside && frame.function.empty()))) {
            frames.push_back(std::move(frame));
        }
    }
    // 2. result
    return frames;
}

#else // no way to capture a stack: no frames

std::vector<void *> aux_capture() { return {}; }

std::vector<Frame> aux_frames(const std::vector<void *> &, bool) { return {}; }

#endif // CORA_HAS_BACKTRACE

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<void *> capture_frames() {
    // 1. result: the return addresses, none where the platform has no way
    return aux_capture();
}

std::vector<Frame> user_frames(const std::vector<void *> &addresses, bool full) {
    // 1. result: the frames of the user, the outermost first
    return aux_frames(addresses, full);
}

std::string frame_line(const Frame &frame) {
    // 1. the function, "??" if its symbol is not known
    const std::string function = frame.function.empty() ? "??" : frame.function;
    // 2. the source line, if it is known
    if (frame.line > 0) {
        return "at " + frame.file + ":" + std::to_string(frame.line) + " in " + function;
    }
    // 3. result: else the place in the module
    char offset[32];
    std::snprintf(offset, sizeof offset, "+0x%zx", frame.offset);
    return "in " + function + " (" + (frame.module.empty() ? "??" : frame.module) + offset + ")";
}

} // namespace cora::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
