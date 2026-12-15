// serve - the MCP server on a pair of streams, on stdio, or with the objects of a program
//
// One JSON-RPC message per line in, one reply per line out, until the input ends (the client
// closes stdin). A line that is no JSON gets the error -32700, an empty line nothing. On stdio the
// replies keep stdout to themselves: what the library prints during a call (std::cout and the
// infos of the terminal) goes to stderr, which MCP clients log. serve(objects) is the hook of a
// C++ program: it serves the tools with the objects by name at the point of the call, as a
// breakpoint would, and returns when the client lets go; the objects must outlive it.
//
// Syntax:
//           server.serve();
//           server.serve(in, out);
//           serve();
//           serve(objects);
//           serve(objects, options);
//
// Inputs:
//           in - the stream of the messages, one per line
//           out - the stream of the replies, one per line
//           objects - the objects by name, {{"Z", Z}, {"sys", sys}}; optional, default: none
//           options - the settings of the server; optional, default: Options{}
//
// See also: cora/global/mcp.h, handle, program

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no server for AI assistants.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/json.h"
#include "cora/global/mcp.h"

#include <iostream>
#include <istream>
#include <ostream>
#include <streambuf>
#include <string>
#include <utility>

namespace cora::mcp {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The reply to one line: null for an empty line, the error -32700 for one that is no JSON.
Json aux_reply(Server &server, std::string line) {
    if (!line.empty() && line.back() == '\r') {
        line.pop_back();
    }
    if (line.find_first_not_of(" \t") == std::string::npos) {
        return Json();
    }
    try {
        return server.handle(Json::parse(line));
    } catch (const Error &e) {
        return Json::object()
            .set("jsonrpc", "2.0")
            .set("id", Json())
            .set("error", Json::object().set("code", -32700).set("message", e.record().text));
    }
}

/// While it lives, std::cout writes to stderr; it gives stdout's buffer to the protocol.
class StdoutToStderr {
  public:
    StdoutToStderr() : stdout_(std::cout.rdbuf(std::cerr.rdbuf())) {}
    StdoutToStderr(const StdoutToStderr &) = delete;
    StdoutToStderr &operator=(const StdoutToStderr &) = delete;
    ~StdoutToStderr() { std::cout.rdbuf(stdout_); }

    /// The buffer of stdout.
    std::streambuf *stdout_buffer() const { return stdout_; }

  private:
    /// The buffer of stdout before.
    std::streambuf *stdout_;
};

} // namespace


// ===========================================  MAIN  =========================================== //

void Server::serve(std::istream &in, std::ostream &out) {
    // 1. the reply of each line, written at once
    for (std::string line; std::getline(in, line);) {
        const Json reply = aux_reply(*this, line);
        if (!reply.is_null()) {
            out << reply.dump() << '\n' << std::flush;
        }
    }
}

void Server::serve() {
    // 1. stdout for the replies alone, what the library prints to stderr
    const StdoutToStderr redirect;
    std::ostream replies(redirect.stdout_buffer());
    // 2. the messages of stdin
    serve(std::cin, replies);
}

void serve(const Objects &objects, Options options) {
    // 1. the server with the objects, on stdio
    Server(std::move(options), [&objects] { return objects; }).serve();
}

} // namespace cora::mcp

// ---------------------------------------  END OF CODE  ---------------------------------------- //
