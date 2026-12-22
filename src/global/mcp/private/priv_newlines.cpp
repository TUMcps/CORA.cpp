// priv_newlines - the line ends of a text as LF
//
// Every CR before an LF dropped, a run of them too: a Windows program's text mode writes CRLF (and
// CR CRLF for a CRLF of the program), the output of the tool run is LF on every system. A CR alone
// (a line of progress drawn again) stays.
//
// Syntax:
//           out = priv_newlines(text);
//
// Inputs:
//           text - any string
//
// Outputs:
//           out - the text with the CRs before each LF dropped
//
// See also: priv.h, priv_run_process

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       15-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no server for AI assistants.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/mcp/private/priv.h"

#include <string>

namespace cora::mcp {


// ===========================================  MAIN  =========================================== //

std::string priv_newlines(const std::string &text) {
    // 1. the text, empty
    std::string out;
    // 2. each character, an LF after dropping the CRs before it
    for (const char c : text) {
        while (c == '\n' && !out.empty() && out.back() == '\r') {
            out.pop_back();
        }
        out += c;
    }
    // 3. result: the text
    return out;
}

} // namespace cora::mcp

// ---------------------------------------  END OF CODE  ---------------------------------------- //
