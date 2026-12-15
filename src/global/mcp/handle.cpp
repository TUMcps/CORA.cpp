// handle - the reply of the MCP server to one JSON-RPC 2.0 message
//
// The methods of the Model Context Protocol that the server has: initialize (the protocol version
// of the client if the server speaks it, else the newest one; the capabilities tools and
// resources), ping, tools/list, tools/call, resources/list (the guide, the project docs and the
// examples) and resources/read. A notification (no id) gets no reply. The errors are JSON-RPC's:
// -32600 for a message that is no request, -32601 for an unknown method, -32602 for wrong
// parameters (an unknown tool too), -32002 for an unknown resource and -32603 for an error inside
// the server; an error inside a tool is a result with isError (call).
//
// Syntax:
//           reply = server.handle(message);
//
// Inputs:
//           message - one JSON-RPC message: {jsonrpc: "2.0", id, method, params}
//
// Outputs:
//           reply - {jsonrpc: "2.0", id, result} or {jsonrpc: "2.0", id, error: {code, message}};
//             null for a notification
//
// See also: cora/global/mcp.h, call, serve

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   15-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no server for AI assistants.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/json.h"
#include "cora/global/mcp.h"
#include "cora/global/version.h"
#include "global/mcp/private/priv.h"

#include <exception>
#include <string>
#include <utility>
#include <vector>

namespace cora::mcp {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Replies -----------------------------------------------------------------------------------------

/// The protocol versions the server speaks, the newest first.
const std::vector<std::string> versions = {"2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"};

/// The URI of the guide, and the start of those of the docs and of the examples.
const std::string guide_uri = "cora://guide", docs_uri = "cora://docs/",
                  examples_uri = "cora://examples/";

/// The outcome of a method that succeeded: {result}.
Json aux_success(const Json &result) { return Json::object().set("result", result); }

/// The outcome of a method that failed: {error: {code, message}}.
Json aux_failure(int code, const std::string &message) {
    return Json::object().set("error", Json::object().set("code", code).set("message", message));
}

/// The reply to the id: jsonrpc, id and the member of the outcome.
Json aux_reply(const Json &id, const Json &outcome) {
    Json reply = Json::object().set("jsonrpc", "2.0").set("id", id);
    for (const auto &[key, value] : outcome.members) {
        reply.set(key, value);
    }
    return reply;
}

/// The member `key` of an object; nullptr for another value or a missing member.
const Json *aux_member(const Json &message, const std::string &key) {
    return message.kind == Json::Kind::object ? message.find(key) : nullptr;
}


// Methods -----------------------------------------------------------------------------------------

/// initialize: the version, the capabilities, who the server is and how to start.
Json aux_initialize(Server &, const Json &params) {
    const Json *asked = params.find("protocolVersion");
    std::string version = versions.front();
    for (const std::string &v : versions) {
        version = asked && asked->text == v ? v : version;
    }
    // the capabilities, the server and what an assistant does first
    const Json listed = Json::object().set("listChanged", false);
    const Json server = Json::object()
                            .set("name", "cora-mcp")
                            .set("title", "CORA++")
                            .set("version", cora::version());
    return aux_success(
        Json::object()
            .set("protocolVersion", version)
            .set("capabilities", Json::object().set("tools", listed).set("resources", listed))
            .set("serverInfo", server)
            .set(
                "instructions",
                "CORA++ computes reachable sets, verifies specifications and neural networks, and "
                "computes with sets, in C++ and Python. Read the tool guide first; find names with "
                "search, read their pages with help, start from a file of examples, and try code "
                "with run."));
}

/// ping: an empty result.
Json aux_ping(Server &, const Json &) { return aux_success(Json::object()); }

/// tools/list: the tools.
Json aux_tools(Server &server, const Json &) {
    return aux_success(Json::object().set("tools", server.tools()));
}

/// tools/call: the result of the tool; an unknown tool or no name is an error of the parameters.
Json aux_call(Server &server, const Json &params) {
    const Json name = priv_argument(params, "name");
    if (name.kind != Json::Kind::string) {
        return aux_failure(-32602, "params.name must be a string");
    }
    try {
        return aux_success(server.call(name.text, priv_argument(params, "arguments")));
    } catch (const Error &e) {
        return aux_failure(-32602, e.record().text);
    }
}

/// resources/list: the guide, each doc and each example, by their URIs cora://guide,
/// cora://docs/<name>, cora://examples/<path>
Json aux_resources(Server &server, const Json &) {
    const std::vector<std::string> &folders = server.options().data;
    Json list = Json::array();
    if (!priv_find_file(folders, "AGENTS.md").empty()) {
        list.push(Json::object()
                      .set("uri", guide_uri)
                      .set("name", "AGENTS.md")
                      .set("description", "the guide of CORA++ for AI assistants")
                      .set("mimeType", "text/markdown"));
    }
    // the docs of docs/index.md, then the examples of examples/index.md
    for (const Json &d : priv_doc_index(folders).items) {
        list.push(Json::object()
                      .set("uri", docs_uri + d["name"].text)
                      .set("name", d["path"].text)
                      .set("description", d["summary"].text)
                      .set("mimeType", "text/markdown"));
    }
    for (const Json &e : priv_example_index(folders).items) {
        list.push(Json::object()
                      .set("uri", examples_uri + e["path"].text)
                      .set("name", e["path"].text)
                      .set("description", e["summary"].text)
                      .set("mimeType", "text/plain"));
    }
    return aux_success(Json::object().set("resources", list));
}

/// resources/read: the content of the resource of a URI; an unknown one is error -32002.
Json aux_read(Server &server, const Json &params) {
    const std::vector<std::string> &folders = server.options().data;
    const std::string uri = priv_argument(params, "uri").text;
    // the file of the URI: the guide, a doc or an example of the indexes
    std::string relative = uri == guide_uri ? "AGENTS.md" : "";
    for (const Json &d : priv_doc_index(folders).items) {
        relative = uri == docs_uri + d["name"].text ? d["path"].text : relative;
    }
    for (const Json &e : priv_example_index(folders).items) {
        relative = uri == examples_uri + e["path"].text ? "examples/" + e["path"].text : relative;
    }
    const std::string path = relative.empty() ? "" : priv_find_file(folders, relative);
    if (path.empty()) {
        return aux_failure(-32002, "Resource not found: " + uri);
    }
    Json contents = Json::array();
    contents.push(
        Json::object()
            .set("uri", uri)
            .set("mimeType", uri.rfind(examples_uri, 0) == 0 ? "text/plain" : "text/markdown")
            .set("text", priv_read_file(path)));
    return aux_success(Json::object().set("contents", contents));
}

/// The methods by name.
const std::vector<std::pair<std::string, Json (*)(Server &, const Json &)>> methods = {
    {"initialize", aux_initialize},    {"ping", aux_ping},
    {"tools/list", aux_tools},         {"tools/call", aux_call},
    {"resources/list", aux_resources}, {"resources/read", aux_read}};

/// The outcome of a method: its result or error; an unknown method is error -32601, an error
/// inside the server -32603.
Json aux_outcome(Server &server, const std::string &method, const Json &params) {
    try {
        for (const auto &[name, function] : methods) {
            if (name == method) {
                return function(server, params);
            }
        }
        return aux_failure(-32601, "Method not found: " + method);
    } catch (const std::exception &e) {
        return aux_failure(-32603, e.what());
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Json Server::handle(const Json &message) {
    // 1. the method and the id of a request
    const Json *method = aux_member(message, "method");
    const Json *id = aux_member(message, "id");
    // 2. a message that is no request is refused
    if (!method || method->kind != Json::Kind::string) {
        return aux_reply(id ? *id : Json(), aux_failure(-32600, "Invalid Request"));
    }
    // 3. a notification gets no reply
    if (!id) {
        return Json();
    }
    // 4. the outcome of the method, in the reply to the id
    const Json *params = message.find("params");
    return aux_reply(*id, aux_outcome(*this, method->text, params ? *params : Json::object()));
}

} // namespace cora::mcp

// ---------------------------------------  END OF CODE  ---------------------------------------- //
