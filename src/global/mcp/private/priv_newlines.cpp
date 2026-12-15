// priv_newlines - the line ends of a text as LF
//
// Every CR before an LF dropped: a Windows program's text mode writes CRLF, the output of the
// tool run is LF on every system. A CR alone (a line of progress drawn again) stays.
//
// Syntax:
//           out = priv_newlines(text);
//
// Inputs:
//           text - any string
//
// Outputs:
//           out - the text with each CRLF as LF
//
// See also: priv.h, priv_run_process

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no server for AI assistants.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/mcp/private/priv.h"

#include <cstddef>
#include <string>

namespace cora::mcp {


// ===========================================  MAIN  =========================================== //

std::string priv_newlines(const std::string &text) {
    // 1. the text, empty
    std::string out;
    // 2. each character but a CR before an LF
    for (std::size_t k = 0; k < text.size(); ++k) {
        const bool crlf = text[k] == '\r' && k + 1 < text.size() && text[k + 1] == '\n';
        out += crlf ? std::string() : std::string(1, text[k]);
    }
    // 3. result: the text
    return out;
}

} // namespace cora::mcp

// ---------------------------------------  END OF CODE  ---------------------------------------- //
