// priv_command_line - the command line of a program and its arguments, as Windows takes it
//
// CreateProcessW takes one line, which the program's C runtime splits again (CommandLineToArgvW's
// rules): each argument in quotes; n backslashes before a quote become 2n + 1 and the quote, n
// before the closing quote 2n; other backslashes, spaces and newlines stay as they are. The program
// (the first argument) is quoted the same way; a path has no quote and does not end in a backslash.
//
// Syntax:
//           line = priv_command_line(command);
//
// Inputs:
//           command - the program and its arguments, UTF-8
//
// Outputs:
//           line - the command line, UTF-8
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
#include <vector>

namespace cora::mcp {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// One argument in quotes: n backslashes before a quote become 2n + 1, n before the end 2n.
std::string aux_quoted(const std::string &argument) {
    std::string quoted = "\"";
    std::size_t backslashes = 0;
    for (const char c : argument) {
        // the n backslashes before a quote, already written, once more and one for the quote
        quoted += c == '"' ? std::string(backslashes + 1, '\\') + c : std::string(1, c);
        backslashes = c == '\\' ? backslashes + 1 : 0;
    }
    return quoted + std::string(backslashes, '\\') + "\"";
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::string priv_command_line(const std::vector<std::string> &command) {
    // 1. the line, empty
    std::string line;
    // 2. each argument quoted, after a space
    for (const std::string &argument : command) {
        line.append(line.empty() ? "" : " ").append(aux_quoted(argument));
    }
    // 3. result: the line
    return line;
}

} // namespace cora::mcp

// ---------------------------------------  END OF CODE  ---------------------------------------- //
