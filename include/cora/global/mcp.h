// mcp - the MCP server: the help, guide, docs, examples, code and live objects for AI agents
//
// A Model Context Protocol server answers JSON-RPC 2.0 messages, one per line, on stdin and stdout
// (initialize, ping, tools/list, tools/call, resources/list, resources/read). Its tools: search
// (the names of help with summary, guarantee and differentiability), help (help_json), guide
// (AGENTS.md and the project docs of docs/index.md, a long doc by its table of contents and its
// sections), examples (examples/index.md and the sources), source (the declarations and the source
// files of a name, or a file of src/ or include/cora/, with GitHub links), run (a Python snippet in
// a subprocess, with a time and a memory limit) and, with objects, objects and inspect (the objects
// of a running program by name, their display and JSON). The program cora-mcp serves the first six;
// serve(objects) serves them with the objects at the point of the call and blocks until the client
// closes stdin. Python's cora.mcp runs the same server (cora.mcp.serve(), the command cora-mcp of
// the wheel). Library output during a call goes to stderr, never into the protocol.
//
// Syntax:
//           serve();
//           serve(objects);
//           serve(objects, options);
//           code = program(args);
//           server = Server();
//           server = Server(options);
//           server = Server(options, source);
//           server.add_tool(tool);
//           list = server.tools();
//           result = server.call(name, arguments);
//           reply = server.handle(message);
//           server.serve();
//           server.serve(in, out);
//           object = Object(obj);
//
// Inputs:
//           objects - the objects by name, {{"Z", Z}, {"sys", sys}}; they must outlive the call
//           options - the language of the calls in help, the Python of run, the folders of the
//             guide and the examples (Options); optional, default: Options{}
//           args - the arguments of the program cora-mcp: --language cpp|python, --python PATH,
//             --data DIR (repeatable), --help, --version
//           source - what gives the objects at each call of the tools objects and inspect
//           tool - a further tool: its name, description, JSON schema and function
//           name - the name of a tool, "search"
//           arguments - its arguments, a JSON object
//           message - one JSON-RPC message
//           in - the stream of the messages, one per line
//           out - the stream of the replies, one per line
//           obj - an object with record(): a set, a system, a ReachSet, a network, ...
//
// Outputs:
//           code - the exit code of the program, 0 after the client closed stdin
//           server - the server
//           list - the tools as tools/list returns them: name, description, inputSchema
//           result - the tool's result as tools/call returns it: content, structuredContent,
//             isError
//           reply - the response, or null for a notification
//           object - the object as the server shows it: header, display and JSON
//
// See also: cora/global/help.h, cora/global/json.h, cora/global/display.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   15-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no server for AI assistants.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/json.h"
#include "cora/global/message.h"
#include "cora/global/terminal.h"

#include <functional>
#include <istream>
#include <optional>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

namespace cora::mcp {

/// An object as the server shows it: its header, its block and its JSON, read when a tool asks.
class Object {
  public:
    /// An object of the library, by reference: it must outlive the server.
    template <HasRecord T>
    Object(const T &obj) // NOLINT(google-explicit-constructor): {{"Z", Z}} in serve's list
        : header_([&obj] { return cora::header(obj.record()); }), display_([&obj] {
              return cora::display(obj.record(), terminal::detect(false, "utf-8"));
          }),
          json_([&obj] { return cora::to_json(obj.record()); }) {}

    /// An object given by its three forms (Python's objects: repr, str, to_json).
    Object(std::function<std::string()> header, std::function<std::string()> display,
           std::function<std::string()> json);

    /// "Zonotope (dimension 2, 3 generators)".
    std::string header() const { return header_(); }

    /// The block that printing the object shows, plain.
    std::string display() const { return display_(); }

    /// The JSON object: kind, type, summary and the fields.
    Json json() const { return Json::parse(json_()); }

  private:
    /// The header.
    std::function<std::string()> header_;
    /// The block.
    std::function<std::string()> display_;
    /// The JSON text.
    std::function<std::string()> json_;
};

/// The objects of a server by name, in their order.
using Objects = std::vector<std::pair<std::string, Object>>;

/// A tool of the server.
struct Tool {
    /// Its name, "search".
    std::string name;
    /// What it does, for the assistant.
    std::string description;
    /// The JSON schema of its arguments (an object schema).
    Json input_schema;
    /// The tool: its result from its arguments; a JSON object, or a string for plain text. An
    /// exception becomes a result with isError.
    std::function<Json(const Json &arguments)> function;
};

/// The settings of a server.
struct Options {
    /// The language of the calls that help writes when a call names none.
    Language language = Language::cpp;
    /// The Python of the tool run; "": python3 (python on Windows) on PATH.
    std::string python = "";
    /// The folders that hold AGENTS.md, docs/ and examples/, searched in order; empty: share/cora
    /// beside the program and the folder of the build.
    std::vector<std::string> data = {};
};

/// The MCP server: its tools and the JSON-RPC messages that reach them.
class Server {
  public:
    // Construction -------------------------------------------------------------------------------

    /// A server with the tools search, help, guide, examples, source and run, and objects and
    /// inspect if there is a source of objects.
    explicit Server(Options options = {}, const std::function<Objects()> &source = nullptr);


    // Basic --------------------------------------------------------------------------------------

    /// Adds a tool, or replaces the one of its name.
    void add_tool(Tool tool);

    /// The tools as tools/list gives them.
    Json tools() const;

    /// The settings.
    const Options &options() const { return options_; }


    // Operations ---------------------------------------------------------------------------------

    /// The result of a tool as tools/call gives it; an unknown tool raises Error::wrong_value.
    Json call(const std::string &name, const Json &arguments);

    /// The response to one JSON-RPC message; null for a notification.
    Json handle(const Json &message);

    /// Answers the messages of stdin on stdout until stdin ends; library output goes to stderr.
    void serve();

    /// Answers the messages of `in` on `out`, one per line, until `in` ends.
    void serve(std::istream &in, std::ostream &out);

  private:
    /// The settings.
    Options options_;
    /// The tools, in the order of tools/list.
    std::vector<Tool> tools_;
};

/// Serves the tools with the objects on stdio until the client closes stdin.
void serve(const Objects &objects = {}, Options options = {});

/// The program cora-mcp: reads its arguments and serves on stdio; its exit code.
int program(const std::vector<std::string> &args);

} // namespace cora::mcp

// ---------------------------------------  END OF CODE  ---------------------------------------- //
