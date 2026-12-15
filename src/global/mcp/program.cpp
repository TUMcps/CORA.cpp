// program - the program cora-mcp: the MCP server of CORA++ on stdio
//
// An MCP client starts it and talks to it over its stdin and stdout (in the client's settings:
// "command": "cora-mcp"). The arguments set the language of the calls in help, the Python of the
// tool run and the folders of the guide, the docs and the examples; --help and --version answer and
// end. The command cora-mcp of the Python package runs this function with its Python and its
// package folder, so that both serve the same tools.
//
// Syntax:
//           code = program(args);
//
// Inputs:
//           args - the arguments after the program's name:
//             --language cpp|python   the language of help's calls (default: cpp)
//             --python PATH           the Python of the tool run (default: python3 on PATH)
//             --data DIR              a folder with AGENTS.md, docs/ and examples/; repeatable
//             --help                  what the arguments are
//             --version               the version of CORA++
//
// Outputs:
//           code - 0 when the client closed stdin or after --help and --version
//
// See also: cora/global/mcp.h, serve

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   15-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no server for AI assistants.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/mcp.h"
#include "cora/global/message.h"
#include "cora/global/terminal.h"
#include "cora/global/version.h"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace cora::mcp {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// What --help prints.
const char *const usage =
    "cora-mcp - the MCP server of CORA++ on stdio: search, help, guide, examples, source, run\n"
    "\n"
    "  cora-mcp [--language cpp|python] [--python PATH] [--data DIR]...\n"
    "\n"
    "  --language cpp|python   the language of help's calls (default: cpp)\n"
    "  --python PATH           the Python of the tool run (default: python3 on PATH)\n"
    "  --data DIR              a folder with AGENTS.md, docs/ and examples/ (repeatable)\n"
    "  --help, --version       print this or the version and end\n"
    "\n"
    "An MCP client starts it: \"command\": \"cora-mcp\" in the client's settings.\n";

/// The value after the option at `i`; a missing one raises Error::wrong_value.
const std::string &aux_value(const std::vector<std::string> &args, std::size_t i) {
    if (i + 1 >= args.size()) {
        CORA_FAIL(Error::wrong_value, args[i] + " needs a value; cora-mcp --help lists them");
    }
    return args[i + 1];
}

/// The options of the arguments; none after --help and --version, which print their text.
std::optional<Options> aux_options(const std::vector<std::string> &args) {
    Options options;
    // each option takes a value after it
    for (std::size_t i = 0; i < args.size(); i += 2) {
        const std::string &a = args[i];
        if (a == "--help" || a == "--version") {
            terminal::write(terminal::Stream::out, a == "--help" ? usage : cora::version() + "\n");
            return std::nullopt;
        }
        if (a == "--language" && (aux_value(args, i) == "cpp" || aux_value(args, i) == "python")) {
            options.language = aux_value(args, i) == "cpp" ? Language::cpp : Language::python;
        } else if (a == "--python") {
            options.python = aux_value(args, i);
        } else if (a == "--data") {
            options.data.push_back(aux_value(args, i));
        } else {
            CORA_FAIL(Error::wrong_value, "unknown argument '" + a +
                                              (a == "--language" ? " " + aux_value(args, i) : "") +
                                              "'; cora-mcp --help lists them");
        }
    }
    return options;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int program(const std::vector<std::string> &args) {
    // 1. the options of the arguments; --help and --version have answered
    const std::optional<Options> options = aux_options(args);
    // 2. with them, the server on stdio until the client closes stdin
    if (options) {
        Server(*options).serve();
    }
    // 3. result: done
    return 0;
}

} // namespace cora::mcp

// ---------------------------------------  END OF CODE  ---------------------------------------- //
