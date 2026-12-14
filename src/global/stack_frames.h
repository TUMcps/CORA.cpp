// stack_frames - the frames of the user's code under an uncaught error, as Python's traceback
//
// An error captures the return addresses of its stack where it is raised (a few microseconds,
// only on the error path). Only the terminate handler turns them into names: the frames inside
// the library are dropped (CORA_TRACEBACK=full keeps them), the user's remain, outermost first.
// The names come from the dynamic symbol table (dladdr; the executables of the library are linked
// with -rdynamic); a build without it, and Windows, show the place of the call in the library.
//
// Syntax:
//           std::vector<void *> addresses = capture_frames();
//           std::vector<Frame> frames = user_frames(addresses, full);
//           std::string line = frame_line(frames.front());
//
// See also: cora/global/error.h, global/terminal.cpp

// Authors:       Claude Sonnet 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB shows the stack of an error in its own Command Window.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <cstddef>
#include <string>
#include <vector>

namespace cora::detail {

/// A frame of the stack: the function, where it stands, and the source line if it is known.
struct Frame {
    std::string function;   ///< "parity::level_two", "" if the symbol is unknown
    std::string module;     ///< the file name of the executable or library, "app", "libfoo.so"
    std::size_t offset = 0; ///< the address in the module, hexadecimal in the text
    std::string file;       ///< the source file, "" if unknown
    std::size_t line = 0;   ///< the source line, 0 if unknown
};

/// The return addresses of the calling stack (at most 48), none where the platform has no way.
std::vector<void *> capture_frames();

/// The frames of `addresses` that are not the library's (all with `full`), outermost first.
std::vector<Frame> user_frames(const std::vector<void *> &addresses, bool full);

/// "at file:line in function" if the line is known, else "in function (module+0xoffset)".
std::string frame_line(const Frame &frame);

} // namespace cora::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
