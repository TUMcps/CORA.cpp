// test_mcp - the MCP server: the protocol, the tools, the run tool's limits and live objects
//
// The messages of a client through Server::serve on streams: initialize with its version, a
// notification without reply, the tools listed, a call of each tool, the errors of JSON-RPC and of
// a tool; the docs of guide by level (list, table of contents, section) and as resources; source by
// name and by path with its errors and links; run stopped at its time and memory limits; the
// objects of a program listed and inspected; the data folders and their missing files; the
// program's options and stdio; the helpers of the Windows command line and the line ends. With
// --serve it is the program that tests/python/test_mcp.py drives over pipes: it serves the zonotope
// of the parity test as `Z` (cora::mcp::serve), as a C++ program would at a breakpoint.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       15-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no server for AI assistants.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/json.h"
#include "cora/global/mcp.h"
#include "cora/global/message.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/mcp/private/priv.h"
#include "testing.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>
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
    check(names == "search help guide examples source run ",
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
    // search: which operations are proven, with their theorems
    const Json proven = aux_tool(server, "search",
                                 Json::object()
                                     .set("class", "Zonotope")
                                     .set("guarantee", "outer")
                                     .set("proof", "proven")
                                     .set("limit", 500));
    bool all_proven = proven["structuredContent"]["count"].integer() > 0;
    for (const Json &r : proven["structuredContent"]["results"].items) {
        bool variant = false;
        for (const Json &v : r["proof"]["variants"].items) {
            variant = variant || v["status"].text == "proven";
        }
        all_proven = all_proven && (r["proof"]["status"].text == "proven" || variant) &&
                     r["proof"].find("theorems") != nullptr;
    }
    check(all_proven, "search: the filter proof");
    const Json algorithm = aux_tool(
        server, "search", Json::object().set("query", "LinearSys.reach").set("proof", "unproven"));
    check(algorithm["structuredContent"]["results"][0]["name"].text == "LinearSys.reach",
          "search: the proof of an algorithm");
    // search and help: a proven result comes with what it is restricted to
    const Json limited =
        aux_tool(server, "search", Json::object().set("query", "NonlinearSys.reach"));
    check(!limited["structuredContent"]["results"][0]["proof"]["limits"].items.empty(),
          "search: the limits of a proof");
    // search: a question of which every name misses a word, and a plural
    const Json asked =
        aux_tool(server, "search", Json::object().set("query", "linear program solver gurobi"));
    bool linprog = false;
    for (const Json &r : asked["structuredContent"]["results"].items) {
        linprog = linprog || r["name"].text == "linprog";
    }
    check(linprog && asked["structuredContent"].find("note") != nullptr,
          "search: the names that hold most of the words, and a note");
    const Json many = aux_tool(server, "search", Json::object().set("query", "zonotopes"));
    check(many["structuredContent"]["count"].integer() > 0 &&
              many["structuredContent"].find("note") == nullptr,
          "search: a plural finds the singular");
    // search: a function by its name in MATLAB
    const Json matlab = aux_tool(server, "search", Json::object().set("query", "simulateRandom"));
    check(matlab["structuredContent"]["results"][0]["name"].text.ends_with("simulate_random"),
          "search: a name as in MATLAB's CORA");
    // help: short, and in full
    const Json reach = Json::object().set("name", "LinearSys.reach");
    const std::string brief = aux_tool(server, "help", reach)["structuredContent"].dump();
    const std::string full =
        aux_tool(server, "help", Json(reach).set("detail", "full"))["structuredContent"].dump();
    check(2 * brief.size() < full.size() && brief.find("theorems\":[") == std::string::npos &&
              brief.find("\"standard\"") != std::string::npos,
          "help: a short page names the choices, detail full adds the theorems");
    check(aux_tool(server, "help", Json(reach).set("detail", "all"))["isError"].boolean,
          "help: another detail is refused");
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

/// The three levels of guide: the list of the docs, a table of contents, a section; the docs as
/// resources.
void docs() {
    mcp::Server server = aux_server();
    // the list after AGENTS.md; a short doc whole, a long one as its table of contents
    const std::string listed = aux_tool(server, "guide", Json::object())["content"][0]["text"].text;
    check(listed.find("## Project docs") != std::string::npos &&
              listed.find("- `contributing` (contributor, ") != std::string::npos,
          "guide: AGENTS.md, then the list of the docs");
    const Json readme = aux_tool(server, "guide", Json::object().set("name", "readme"));
    check(readme["content"][0]["text"].text.rfind("# CORA++", 0) == 0 &&
              readme.find("structuredContent") == nullptr,
          "guide: a short doc whole");
    const Json contents =
        aux_tool(server, "guide", Json::object().set("name", "contributing"))["structuredContent"];
    bool build = false, fenced = false;
    for (const Json &s : contents["sections"].items) {
        build = build || (s["heading"].text == "Build and test" && s["level"].integer() == 2 &&
                          s["lines"].integer() > 1);
        fenced = fenced || s["heading"].text.rfind(' ', 0) == 0;
    }
    check(contents["path"].text == "docs/CONTRIBUTING.md" && contents["lines"].integer() > 150 &&
              build && !fenced,
          "guide: the table of contents of a long doc, no heading from fenced code");
    // a section by a prefix of its heading, case ignored, up to the next heading of its level
    const std::string section =
        aux_tool(server, "guide",
                 Json::object().set("name", "contributing").set("section", "build AND"))["content"]
                                                                                        [0]["text"]
                                                                                            .text;
    check(section.rfind("## Build and test\n", 0) == 0 &&
              section.find("\n## Code quality") == std::string::npos,
          "guide: a section by a prefix of its heading; got " + section.substr(0, 80));
    // the docs as resources
    const Json resources = server.handle(aux_request(1, "resources/list"));
    bool listed_doc = false;
    for (const Json &r : resources["result"]["resources"].items) {
        listed_doc = listed_doc || (r["uri"].text == "cora://docs/contributing" &&
                                    r["name"].text == "docs/CONTRIBUTING.md");
    }
    const Json read = server.handle(
        aux_request(2, "resources/read", Json::object().set("uri", "cora://docs/readme")));
    check(listed_doc && read["result"]["contents"][0]["mimeType"].text == "text/markdown" &&
              read["result"]["contents"][0]["text"].text.rfind("# CORA++", 0) == 0,
          "resources: a doc listed and read");
}

/// The errors of guide: an unknown doc or section, several sections of a prefix, no index.
void docs_errors() {
    mcp::Server server = aux_server();
    const Json unknown = aux_tool(server, "guide", Json::object().set("name", "nothing"));
    check(unknown["isError"].boolean &&
              unknown["content"][0]["text"].text.find("contributing") != std::string::npos,
          "guide: an unknown doc names the docs");
    const Json section = aux_tool(
        server, "guide", Json::object().set("name", "contributing").set("section", "nowhere"));
    check(section["isError"].boolean &&
              section["content"][0]["text"].text.find("\"Build and test\"") != std::string::npos,
          "guide: an unknown section names the sections");
    const Json several =
        aux_tool(server, "guide", Json::object().set("name", "contributing").set("section", "c"));
    check(several["isError"].boolean &&
              several["content"][0]["text"].text.find("match)") != std::string::npos,
          "guide: a prefix of several sections is an error");
    mcp::Server elsewhere({Language::cpp, "", {"no-such-folder-cora-mcp"}});
    check(aux_tool(elsewhere, "guide", Json::object().set("name", "readme"))["content"][0]["text"]
                  .text.find("the docs: none") != std::string::npos,
          "guide: no index, no docs");
}

/// The text of a file of the repository.
std::string aux_repository_file(const std::string &path) {
    std::ifstream in(std::filesystem::path(aux_root()) / path, std::ios::binary);
    return mcp::priv_newlines(
        {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()});
}

/// source: the declarations and the files of a name, a whole file of a path, the GitHub links.
void source_code() {
    mcp::Server server = aux_server();
    // a name: its declaration in the header with its docstring, the file that implements it
    const Json reduce = aux_tool(
        server, "source", Json::object().set("name", "Zonotope.reduce"))["structuredContent"];
    const Json &declaration = reduce["declarations"][0];
    const Json &file = reduce["implementations"][0];
    check(reduce["name"].text == "Zonotope.reduce" &&
              declaration["header"].text == "cora/sets/zonotope/zonotope.h" &&
              declaration["text"].text.find("///") != std::string::npos &&
              declaration["text"].text.find("reduce(") != std::string::npos &&
              declaration["lines"][0].integer() < declaration["lines"][1].integer(),
          "source: the declaration with its docstring; got " + declaration.dump());
    check(reduce["implementations"].size() == 1 &&
              file["path"].text == "src/sets/zonotope/reduce.cpp" &&
              file["text"].text == aux_repository_file("src/sets/zonotope/reduce.cpp"),
          "source: the whole file that implements it");
    // the links at the ref of the version: the tag, else the commit of the build, else main
    const std::string ref = reduce["ref"].text;
    const std::string kind = reduce["ref_kind"].text;
    const bool known_ref = (kind == "release" && ref.rfind('v', 0) == 0) ||
                           (kind == "commit" && ref.size() == 40) ||
                           (kind == "branch" && ref == "main");
    check(known_ref &&
              file["url"].text == "https://github.com/TUMcps/CORA.cpp/blob/" + ref +
                                      "/src/sets/zonotope/reduce.cpp" &&
              declaration["url"].text == "https://github.com/TUMcps/CORA.cpp/blob/" + ref +
                                             "/include/cora/sets/zonotope/zonotope.h#L" +
                                             std::to_string(declaration["lines"][0].integer()) +
                                             "-L" +
                                             std::to_string(declaration["lines"][1].integer()),
          "source: the GitHub links; got " + ref + " (" + kind + ")");
    check(mcp::priv_source_ref("v2027.1.0", "abc")[0] == "v2027.1.0" &&
              mcp::priv_source_ref("v2027.0.0.dev1", "abc")[1] == "commit" &&
              mcp::priv_source_ref("v2027.0.0.dev1", "")[0] == "main",
          "source: the ref of a release, of a commit, without a commit");
    // another spelling; a class with the files of its constructors
    const Json spelled = aux_tool(
        server, "source", Json::object().set("name", "Zonotope::reduce"))["structuredContent"];
    const Json cls =
        aux_tool(server, "source", Json::object().set("name", "Zonotope"))["structuredContent"];
    bool constructors = false;
    for (const Json &f : cls["implementations"].items) {
        constructors = constructors || f["path"].text == "src/sets/zonotope/zonotope.cpp";
    }
    check(spelled["name"].text == "Zonotope.reduce" &&
              cls["declarations"][0]["text"].text.find("class Zonotope") != std::string::npos &&
              constructors,
          "source: C++ spelling; a class with its constructors' file");
    // a whole file of a path: a header, a source file
    const std::string header = "include/cora/sets/zonotope/zonotope.h";
    const Json whole = aux_tool(server, "source", Json::object().set("path", header));
    check(whole["structuredContent"]["text"].text == aux_repository_file(header) &&
              whole["structuredContent"]["url"].text.find("/blob/" + ref + "/" + header) !=
                  std::string::npos,
          "source: a header whole by its path");
}

/// The errors of source: a path outside src/ and include/cora/, .., a missing file; an unknown,
/// ambiguous or module name; no or both arguments.
void source_errors() {
    mcp::Server server = aux_server();
    bool refused = true;
    for (const char *path :
         {"src/../CMakeLists.txt", "include/cora/../../AGENTS.md", "CMakeLists.txt", "/etc/passwd",
          "include/stdio.h", "src/./global/json.cpp", "src\\global\\json.cpp", "C:/src/x.cpp"}) {
        const Json reply = aux_tool(server, "source", Json::object().set("path", path));
        refused = refused && reply["isError"].boolean &&
                  reply["structuredContent"]["id"].text == "wrongValue";
    }
    check(refused, "source: a path outside src/ and include/cora/ or with .. is refused");
    // a missing file; an unknown name, a bare method, a module; no or both arguments
    const Json missing = aux_tool(server, "source", Json::object().set("path", "src/no_such.cpp"));
    check(missing["isError"].boolean &&
              missing["content"][0]["text"].text.find("src/no_such.cpp") != std::string::npos,
          "source: a missing file");
    const Json unknown = aux_tool(server, "source", Json::object().set("name", "Zonotop.reduse"));
    check(unknown["isError"].boolean &&
              unknown["content"][0]["text"].text.find("Zonotope.reduce") != std::string::npos,
          "source: an unknown name names the closest one");
    const Json several = aux_tool(server, "source", Json::object().set("name", "reduce"));
    check(several["isError"].boolean &&
              several["content"][0]["text"].text.find("Zonotope.reduce") != std::string::npos,
          "source: a bare method of several classes names them");
    const Json module = aux_tool(server, "source", Json::object().set("name", "sets"));
    const Json neither = aux_tool(server, "source", Json::object());
    const Json both =
        aux_tool(server, "source", Json::object().set("name", "Zonotope").set("path", "src/x.cpp"));
    check(module["isError"].boolean && neither["isError"].boolean && both["isError"].boolean,
          "source: a module, no argument and both are errors");
}

/// source on data folders of their own: their src/ first, the include/ beside a share/.
void own_source() {
    const std::filesystem::path prefix =
        std::filesystem::temp_directory_path() / "cora_test_mcp_source";
    std::filesystem::remove_all(prefix);
    const std::filesystem::path share = prefix / "share" / "cora";
    std::filesystem::create_directories(share / "src" / "sets" / "zonotope");
    std::filesystem::create_directories(prefix / "include" / "cora");
    std::ofstream(share / "src" / "sets" / "zonotope" / "reduce.cpp") << "// the own reduce\n";
    std::ofstream(prefix / "include" / "cora" / "own.h") << "// the own header\n";
    mcp::Server own({Language::cpp, "", {share.string()}});
    const Json reduce =
        aux_tool(own, "source", Json::object().set("name", "Zonotope.reduce"))["structuredContent"];
    const Json header = aux_tool(
        own, "source", Json::object().set("path", "include/cora/own.h"))["structuredContent"];
    check(reduce["implementations"][0]["text"].text == "// the own reduce\n" &&
              header["text"].text == "// the own header\n",
          "source: the src/ of a data folder first, the include/ of its installation");
    std::filesystem::remove_all(prefix);
}

/// run: the output and exit code of a snippet; stopped at its time limit.
void run() {
    mcp::Server server = aux_server();
    const Json ok =
        aux_tool(server, "run", Json::object().set("code", "print(6 * 7)\nraise SystemExit(3)"));
    const Json &got = ok["structuredContent"];
    check(got["stdout"].text == "42\n" && got["exit_code"].integer() == 3 &&
              !got["timed_out"].boolean,
          "run: stdout and the exit code; got exit_code " + got["exit_code"].dump() + ", stdout " +
              got["stdout"].dump() + ", stderr " + got["stderr"].dump());
    const Json slow = aux_tool(
        server, "run", Json::object().set("code", "import time\ntime.sleep(30)").set("timeout", 1));
    check(slow["structuredContent"]["timed_out"].boolean &&
              slow["structuredContent"]["seconds"].number() < 10.0,
          "run: killed at the time limit");
    const Json missing = aux_tool(server, "run", Json::object());
    check(missing["isError"].boolean, "run: no code is an error of the tool");
    // a child that leaves the group keeps the pipes open: read for a second more, then closed
    const Json escaped = aux_tool(
        server, "run",
        Json::object()
            .set("code", "import subprocess, sys, time\n"
                         "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(3)'], "
                         "start_new_session=True)\ntime.sleep(30)")
            .set("timeout", 1));
    check(escaped["structuredContent"]["timed_out"].boolean &&
              escaped["structuredContent"]["seconds"].number() < 10.0,
          "run: a child outside the group does not hold the result");
}

/// run: the memory limit, the records of the library's messages, a long output, the hint.
void run_output() {
    mcp::Server server = aux_server();
#ifndef __APPLE__ // macOS enforces no memory limit (priv_run_process)
    const Json big = aux_tool(
        server, "run",
        Json::object().set("code", "x = bytearray(4 << 30)\nprint(len(x))").set("memory", 512));
    check(big["structuredContent"]["exit_code"].integer() != 0 &&
              big["structuredContent"]["stdout"].text.empty(),
          "run: an allocation beyond the memory limit fails; got " + big.dump());
#endif
    // the records among the lines, a line that only looks like one, a long stdout cut
    const Json records =
        aux_tool(server, "run",
                 Json::object()
                     .set("code", "import sys\n"
                                  "print('{\"kind\":\"error\",\"id\":\"wrongValue\"}')\n"
                                  "print('{\"kind\": not json')\n"
                                  "sys.stderr.write('{\"kind\":\"warning\",\"id\":\"w\"}\\n')\n"
                                  "print('x' * 60000)")
                     .set("memory", 0));
    const Json &r = records["structuredContent"];
    check(r["errors"].size() == 1 && r["errors"][0]["id"].text == "wrongValue" &&
              r["warnings"].size() == 1 && r["stdout"].text.rfind('[', 0) == 0 &&
              r["stdout"].text.find("characters cut]") != std::string::npos,
          "run: the records of errors and warnings, the output cut; got " + r.dump());
    const Json hint = aux_tool(
        server, "run",
        Json::object().set("code", "raise ModuleNotFoundError(\"No module named 'cora'\")"));
    check(hint["structuredContent"].find("hint") != nullptr,
          "run: a Python without cora gets the hint");
    // a Python that is not there is an error of the tool
    mcp::Server nowhere({Language::python, "no-such-python-cora-mcp", {aux_root()}});
    const Json absent = aux_tool(nowhere, "run", Json::object().set("code", "pass"));
    check(absent["isError"].boolean && absent["structuredContent"]["id"].text == "install",
          "run: a Python that is not there is Error::install; got " + absent.dump());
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
    check(server.tools().size() == 9 &&
              aux_tool(server, "echo", Json::object().set("x", 1))["structuredContent"]["x"]
                      .integer() == 1,
          "a further tool");
    // a tool of the same name replaces it; an exception that is no Error is an error of the tool
    server.add_tool({"echo", "fails", Json::object(),
                     [](const Json &) -> Json { throw std::runtime_error("broken"); }});
    const Json broken = aux_tool(server, "echo", Json::object());
    check(server.tools().size() == 9 && broken["isError"].boolean &&
              broken["structuredContent"]["text"].text == "broken",
          "a tool replaced; its exception as the result's error");
}

/// The objects of Python: given by their three forms; none at all.
void given_objects() {
    const mcp::Objects objects = {
        {"p", mcp::Object([] { return std::string("Point (dimension 1)"); },
                          [] { return std::string("Point\n  1"); },
                          [] { return std::string("{\"type\":\"Point\"}"); })}};
    mcp::Server server({Language::python, "", {aux_root()}}, [&objects] { return objects; });
    const Json p = aux_tool(server, "inspect", Json::object().set("name", "p"));
    check(p["structuredContent"]["header"].text == "Point (dimension 1)" &&
              p["structuredContent"]["json"]["type"].text == "Point" &&
              aux_tool(server, "objects", Json::object())["structuredContent"]["objects"][0]["type"]
                      .text == "Point",
          "objects of three forms: header, block and JSON");
    mcp::Server empty({Language::python, "", {aux_root()}}, [] { return mcp::Objects(); });
    const Json none = aux_tool(empty, "inspect", Json::object().set("name", "p"));
    check(none["isError"].boolean &&
              none["content"][0]["text"].text.find("none") != std::string::npos,
          "inspect without objects says there are none");
}

/// A data folder of its own: an index whose example is missing, a guide that cannot be read.
std::string aux_folder() {
    const std::filesystem::path folder =
        std::filesystem::temp_directory_path() / "cora_test_mcp_data";
    std::filesystem::remove_all(folder);
    std::filesystem::create_directories(folder / "examples");
    std::ofstream(folder / "examples" / "index.md")
        << "# Examples\r\n- [python/example_gone.py](python/example_gone.py): it is gone\r\n";
    std::ofstream(folder / "AGENTS.md") << "# the guide\n";
    return folder.string();
}

/// The docs of a data folder of its own: CRLF, a ~~~ fence, headings that are none, a doc missing.
void aux_own_docs(const std::string &folder) {
    const std::filesystem::path docs = std::filesystem::path(folder) / "docs";
    std::filesystem::create_directories(docs);
    std::ofstream(docs / "index.md", std::ios::binary)
        << "# Docs\r\n\r\n- [own](own.md) (user): a doc of its own\r\n"
           "- [gone](../gone.md) (contributor): a doc that is gone\r\n- [broken](x.md) no "
           "audience\r\n";
    std::string own =
        "# Own\r\n\r\n## First\r\n~~~\r\n## not a heading\r\n~~~\r\n#######\r\n#x\r\n";
    for (int i = 0; i < 160; ++i) {
        own += "text\r\n";
    }
    // the 160 lines make it long: its table of contents, not the doc
    std::ofstream(docs / "own.md", std::ios::binary) << own + "### Deep\r\n## Second\r\n";
}

/// guide on a data folder of its own: the levels without the repository's docs.
void own_docs() {
    const std::string folder = aux_folder();
    mcp::Server own({Language::python, "", {folder}});
    check(aux_tool(own, "guide", Json::object())["content"][0]["text"].text == "# the guide\n",
          "guide: AGENTS.md alone without an index of docs");
    // with the docs: the table of contents, a section, a doc missing, a line that is no doc
    aux_own_docs(folder);
    const Json contents =
        aux_tool(own, "guide", Json::object().set("name", "own"))["structuredContent"];
    const Json &s = contents["sections"];
    check(s.size() == 4 && s[1]["heading"].text == "First" && s[1]["lines"].integer() == 167 &&
              s[2]["level"].integer() == 3 && s[3]["lines"].integer() == 1,
          "guide: the sections of CRLF lines, fenced code and no headings skipped; got " +
              contents.dump());
    check(aux_tool(own, "guide",
                   Json::object().set("name", "own").set("section", "deep"))["content"][0]["text"]
                  .text == "### Deep\n",
          "guide: a section at the end of the doc");
    const Json gone = aux_tool(own, "guide", Json::object().set("name", "gone"));
    check(gone["isError"].boolean && gone["structuredContent"]["id"].text == "fileNotFound" &&
              gone["content"][0]["text"].text.find("gone.md") != std::string::npos,
          "guide: a doc of the index that is missing; got " + gone.dump());
    check(aux_tool(own, "guide", Json::object())["isError"].boolean &&
              aux_tool(own, "guide", Json::object().set("name", "broken"))["isError"].boolean,
          "guide: the list with a missing doc fails; a line without audience is no doc");
    std::filesystem::remove_all(folder);
}

/// The errors of the tools and of resources; the data folders searched and their files missing.
void errors() {
    mcp::Server server = aux_server();
    check(aux_tool(server, "help", Json::object().set("language", "java"))["isError"].boolean &&
              aux_tool(server, "examples", Json::object().set("name", "example_none"))["isError"]
                  .boolean,
          "help in an unknown language, an unknown example: errors of the tools");
    const Json unnamed = server.handle(aux_request(1, "tools/call", Json::object().set("name", 5)));
    const Json unknown =
        server.handle(aux_request(2, "resources/read", Json::object().set("uri", "cora://x")));
    check(unnamed["error"]["code"].integer() == -32602 &&
              unknown["error"]["code"].integer() == -32002,
          "tools/call without a name; an unknown resource");
    // a folder without a guide, and none at all: the error names the folders searched
    mcp::Server elsewhere({Language::cpp, "", {"no-such-folder-cora-mcp"}});
    check(aux_tool(elsewhere, "guide", Json::object())["content"][0]["text"].text.find(
              "no-such-folder-cora-mcp") != std::string::npos,
          "guide: the folders searched");
    const mcp::Server installed;
    check(installed.tools().size() == 6, "a server on the folders beside the program");
    // an example of the index whose file is missing; a guide that cannot be read
    const std::string folder = aux_folder();
    mcp::Server own({Language::python, "", {folder}});
    check(aux_tool(own, "examples", Json::object().set("name", "example_gone"))["isError"].boolean,
          "examples: a missing file is an error of the tool");
    const std::filesystem::path guide = std::filesystem::path(folder) / "AGENTS.md";
    std::filesystem::permissions(guide, std::filesystem::perms::none);
    if (!std::ifstream(guide)) { // not on Windows, nor as root: those read it anyway
        const Json read =
            own.handle(aux_request(3, "resources/read", Json::object().set("uri", "cora://guide")));
        check(read["error"]["code"].integer() == -32603, "resources/read: an internal error");
    }
    std::filesystem::permissions(guide, std::filesystem::perms::owner_all);
    std::filesystem::remove_all(folder);
}

/// The program: its options, --help and --version, and the server on stdin and stdout.
void program() {
    // the options: their errors, and the texts of --help and --version on stdout
    check(test::raises([] { mcp::program({"--data"}); }, Error::wrong_value) &&
              test::raises([] { mcp::program({"--language", "java"}); }, Error::wrong_value) &&
              test::raises([] { mcp::program({"--port", "1"}); }, Error::wrong_value),
          "program: a missing value, a wrong language, an unknown option");
    check(mcp::program({"--python", "python3", "--version"}) == 0 && mcp::program({"--help"}) == 0,
          "program: --version and --help");
    // the server on stdio: stdin and stdout of the test replaced
    std::istringstream in(aux_request(1, "ping").dump() + "\n");
    std::ostringstream out;
    std::streambuf *const cin = std::cin.rdbuf(in.rdbuf());
    std::streambuf *const cout = std::cout.rdbuf(out.rdbuf());
    mcp::program({"--language", "python", "--data", aux_root()});
    std::cin.clear();
    in.str(aux_request(2, "tools/list").dump() + "\n");
    const Zonotope Z = aux_zonotope();
    mcp::serve({{"Z", Z}}, {Language::cpp, "", {aux_root()}});
    std::cin.rdbuf(cin);
    std::cin.clear();
    std::cout.rdbuf(cout);
    check(out.str().find("\"id\":1") != std::string::npos &&
              out.str().find("\"inspect\"") != std::string::npos,
          "program and serve: the replies on stdout; got " + out.str());
}

/// The helpers of the processes: the command line of Windows, the line ends.
void helpers() {
    check(mcp::priv_command_line({"python", "-c", "print(1)\nraise SystemExit(3)"}) ==
              "\"python\" \"-c\" \"print(1)\nraise SystemExit(3)\"",
          "command line: each argument quoted, a newline kept");
    check(mcp::priv_command_line({"a\"b", "a\\\"b", "a\\b", "a\\", ""}) ==
              "\"a\\\"b\" \"a\\\\\\\"b\" \"a\\b\" \"a\\\\\" \"\"",
          "command line: quotes escaped, backslashes before a quote doubled");
    check(mcp::priv_newlines("42\r\nx\ry\r\n\r") == "42\nx\ry\n\r",
          "line ends: CRLF as LF, a CR alone kept");
    // Windows' text mode writes a CRLF of the program as CR CRLF
    check(mcp::priv_newlines("a\r\r\nb") == "a\nb", "line ends: a run of CRs before an LF");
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
    docs();
    docs_errors();
    own_docs();
    source_code();
    source_errors();
    own_source();
    run();
    run_output();
    live_objects();
    given_objects();
    errors();
    program();
    helpers();
    return test::finish("mcp");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
