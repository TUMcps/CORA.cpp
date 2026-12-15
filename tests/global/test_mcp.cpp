// test_mcp - the MCP server: the protocol, the tools, the run tool's limits and live objects
//
// The messages of a client through Server::serve on streams: initialize with its version, a
// notification without reply, the tools listed, a call of each tool, the errors of JSON-RPC and of
// a tool; run stopped at its time limit; the objects of a program listed and inspected. With
// --serve it is the program that tests/python/test_mcp.py drives over pipes: it serves the zonotope
// of the parity test as `Z` (cora::mcp::serve), as a C++ program would at a breakpoint.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no server for AI assistants.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/mcp.h"
#include "cora/global/message.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <filesystem>
#include <sstream>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The root of the repository, which holds AGENTS.md and examples/ as a data folder does.
std::string aux_root() {
    return std::filesystem::path(__FILE__).parent_path().parent_path().parent_path().string();
}

/// A server on the data of the repository, with the calls of help in Python.
mcp::Server aux_server() { return mcp::Server({Language::python, "", {aux_root()}}); }

/// The zonotope that the parity test serves from both languages.
Zonotope aux_zonotope() {
    return Zonotope(test::vec({1.0, 0.0}), Tensor({{1.0, 0.0}, {0.5, 1.0}, {0.0, 0.2}}));
}

/// A request of a method with its parameters.
Json aux_request(int id, const std::string &method, const Json &params = Json::object()) {
    return Json::object()
        .set("jsonrpc", "2.0")
        .set("id", id)
        .set("method", method)
        .set("params", params);
}

/// The structured result of a tool call through the protocol.
Json aux_tool(mcp::Server &server, const std::string &tool, const Json &arguments) {
    const Json params = Json::object().set("name", tool).set("arguments", arguments);
    return server.handle(aux_request(1, "tools/call", params))["result"];
}

/// The replies of a session of lines through serve on streams.
std::vector<Json> aux_session(mcp::Server &server, const std::string &lines) {
    std::istringstream in(lines);
    std::ostringstream out;
    server.serve(in, out);
    std::vector<Json> replies;
    std::istringstream written(out.str());
    for (std::string line; std::getline(written, line);) {
        replies.push_back(Json::parse(line));
    }
    return replies;
}

/// initialize, a notification, ping and tools/list; the errors of the protocol.
void protocol() {
    // a session with a notification, an empty line, a CR, and three kinds of wrong messages
    mcp::Server server = aux_server();
    const std::vector<Json> replies = aux_session(
        server,
        aux_request(1, "initialize", Json::object().set("protocolVersion", "2025-06-18")).dump() +
            "\n" + "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n\n" +
            aux_request(2, "ping").dump() + "\r\n" + aux_request(3, "tools/list").dump() + "\n" +
            "{not json\n" + "[1,2]\n" + aux_request(4, "no/such").dump() + "\n" +
            aux_request(5, "tools/call", Json::object().set("name", "nothing")).dump() + "\n");
    check(replies.size() == 7, "a reply per request, none for the notification and the empty line");
    check(replies[0]["result"]["protocolVersion"].text == "2025-06-18" &&
              replies[0]["result"]["serverInfo"]["name"].text == "cora-mcp" &&
              replies[0]["result"]["capabilities"].find("tools") != nullptr,
          "initialize: the client's version, the server and its capabilities");
    check(replies[1]["id"].integer() == 2 && replies[1]["result"].size() == 0, "ping");
    // the tools listed, then the errors of the protocol
    std::string names;
    for (const Json &t : replies[2]["result"]["tools"].items) {
        names += t["name"].text + " ";
    }
    check(names == "search help guide examples run ",
          "the tools of a server without objects: " + names);
    check(replies[3]["error"]["code"].integer() == -32700 && replies[3]["id"].is_null(),
          "a parse error");
    check(replies[4]["error"]["code"].integer() == -32600, "an array is no request");
    check(replies[5]["error"]["code"].integer() == -32601, "an unknown method");
    check(replies[6]["error"]["code"].integer() == -32602 &&
              replies[6]["error"]["message"].text.find("search") != std::string::npos,
          "an unknown tool names the tools");
    const Json newer = server.handle(
        aux_request(6, "initialize", Json::object().set("protocolVersion", "1999-01-01")));
    check(newer["result"]["protocolVersion"].text == "2025-11-25",
          "an unknown version: the newest one");
}

/// search, help, guide and examples, their errors as results with isError.
void tools() {
    mcp::Server server = aux_server();
    const Json found = aux_tool(server, "search", Json::object().set("query", "Zonotope.reduce"));
    check(found["structuredContent"]["results"][0]["name"].text == "Zonotope.reduce" &&
              !found["isError"].boolean,
          "search: the exact name first");
    const Json outer = aux_tool(
        server, "search",
        Json::object().set("class", "Zonotope").set("guarantee", "outer").set("limit", 500));
    bool all_outer = outer["structuredContent"]["count"].integer() > 0;
    for (const Json &r : outer["structuredContent"]["results"].items) {
        all_outer = all_outer && r["guarantee"].text == "outer" && r["class"].text == "Zonotope";
    }
    check(all_outer, "search: the filters of class and guarantee");
    // help: a page, and an unknown name
    const Json page = aux_tool(server, "help", Json::object().set("name", "Zonotope.reduce"));
    check(page["structuredContent"]["kind"].text == "function" &&
              page["structuredContent"]["language"].text == "python",
          "help: the page, in the server's language");
    const Json unknown = aux_tool(server, "help", Json::object().set("name", "Zonotop.reduse"));
    check(unknown["isError"].boolean && unknown["structuredContent"]["id"].text == "wrongValue",
          "help: an unknown name is an error of the tool, with its record");
    // the guide, the examples and the resources
    const Json guide = aux_tool(server, "guide", Json::object());
    check(guide["content"][0]["text"].text.find("# CORA++ for AI assistants") !=
                  std::string::npos &&
              guide.find("structuredContent") == nullptr,
          "guide: AGENTS.md as plain text");
    const Json listed = aux_tool(server, "examples", Json::object().set("query", "van der pol"));
    const Json source = aux_tool(
        server, "examples", Json::object().set("name", "example_nonlinear_reach_01_van_der_pol"));
    check(listed["structuredContent"]["count"].integer() == 2 &&
              source["content"][0]["text"].text.find(
                  "\"\"\"example_nonlinear_reach_01_van_der_pol") == 0,
          "examples: the list filtered, the source of one in the server's language");
    const Json resources = server.handle(aux_request(7, "resources/list"));
    const Json read =
        server.handle(aux_request(8, "resources/read", Json::object().set("uri", "cora://guide")));
    check(resources["result"]["resources"][0]["uri"].text == "cora://guide" &&
              read["result"]["contents"][0]["text"].text.find("# CORA++") != std::string::npos,
          "resources: the guide listed and read");
}

/// run: the output and exit code of a snippet; stopped at its time limit.
void run() {
    mcp::Server server = aux_server();
    const Json ok =
        aux_tool(server, "run", Json::object().set("code", "print(6 * 7)\nraise SystemExit(3)"));
    check(ok["structuredContent"]["stdout"].text == "42\n" &&
              ok["structuredContent"]["exit_code"].integer() == 3 &&
              !ok["structuredContent"]["timed_out"].boolean,
          "run: stdout and the exit code");
    const Json slow = aux_tool(
        server, "run", Json::object().set("code", "import time\ntime.sleep(30)").set("timeout", 1));
    check(slow["structuredContent"]["timed_out"].boolean &&
              slow["structuredContent"]["seconds"].number() < 10.0,
          "run: killed at the time limit");
    const Json missing = aux_tool(server, "run", Json::object());
    check(missing["isError"].boolean, "run: no code is an error of the tool");
}

/// The objects of a program: listed with their headers, inspected as block and JSON.
void live_objects() {
    const Zonotope Z = aux_zonotope();
    const mcp::Objects objects = {{"Z", Z}};
    mcp::Server server({Language::cpp, "", {aux_root()}}, [&objects] { return objects; });
    const Json listed = aux_tool(server, "objects", Json::object());
    check(listed["structuredContent"]["objects"][0]["name"].text == "Z" &&
              listed["structuredContent"]["objects"][0]["type"].text == "Zonotope",
          "objects: the name and class");
    const Json inspected = aux_tool(server, "inspect", Json::object().set("name", "Z"));
    check(inspected["structuredContent"]["json"]["type"].text == "Zonotope" &&
              inspected["structuredContent"]["display"].text.find("Zonotope") == 0 &&
              inspected["structuredContent"]["display"].text.find('\x1b') == std::string::npos,
          "inspect: the JSON and the plain block");
    check(aux_tool(server, "inspect", Json::object().set("name", "Y"))["isError"].boolean,
          "inspect: an unknown name is an error of the tool");
    server.add_tool({"echo", "the arguments", Json::object(), [](const Json &a) { return a; }});
    check(server.tools().size() == 8 &&
              aux_tool(server, "echo", Json::object().set("x", 1))["structuredContent"]["x"]
                      .integer() == 1,
          "a further tool");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main(int argc, char **argv) {
    // the program that serves Z on stdio, for the test of Python; its data folder is the argument
    if (argc > 2 && std::string(argv[1]) == "--serve") {
        const Zonotope Z = aux_zonotope();
        mcp::serve({{"Z", Z}}, {Language::python, "", {argv[2]}});
        return 0;
    }
    protocol();
    tools();
    run();
    live_objects();
    return test::finish("mcp");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
