// bind_mcp - the Python binding of the MCP server: cora.mcp.Server and cora.mcp.program
//
// The server of C++ (mcp.h), so that both languages serve the same tools from one implementation.
// JSON passes as Python's dicts and lists (through the json module). The objects of a session come
// from a function of Python that gives (name, header, display, json) for each, the last three
// functions without arguments; a further tool (cora.mcp's eval) is a function of Python from the
// arguments to a dict or a string. Each function of Python is kept with the GIL held when it is
// released, and called with the GIL taken; serve and program release it while they wait on stdin.
//
// Syntax:
//           server = cora.mcp.Server(language="python", python="", data=[], objects=None)
//           server.add_tool(name, description, input_schema, function)
//           server.tools()
//           server.call(name, arguments)
//           server.handle(message)
//           server.serve()
//           code = cora.mcp.program(args)
//
// See also: bindings/bindings.h, cora/global/mcp.h, cora/mcp.py

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/json.h"
#include "cora/global/mcp.h"
#include "cora/global/message.h"
#include "global/python/bindings/bindings.h"

#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::python;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A function of Python kept alive; released with the GIL held.
std::shared_ptr<py::object> aux_kept(const py::object &function) {
    return {new py::object(function), [](py::object *p) {
                py::gil_scoped_acquire gil;
                delete p;
            }};
}

/// A JSON value as Python's dicts and lists.
py::object aux_python(const Json &value) {
    return py::module_::import("json").attr("loads")(value.dump());
}

/// Python's dicts and lists as a JSON value.
Json aux_json(const py::object &value) {
    return Json::parse(py::module_::import("json").attr("dumps")(value).cast<std::string>());
}

/// A function of Python without arguments that gives a string, callable without the GIL.
std::function<std::string()> aux_text(const py::object &function) {
    const std::shared_ptr<py::object> kept = aux_kept(function);
    return [kept] {
        py::gil_scoped_acquire gil;
        return py::str((*kept)()).cast<std::string>();
    };
}

/// The source of the objects: each (name, header, display, json) that the function gives.
std::function<mcp::Objects()> aux_source(const py::object &function) {
    if (function.is_none()) {
        return nullptr;
    }
    const std::shared_ptr<py::object> kept = aux_kept(function);
    return [kept] {
        py::gil_scoped_acquire gil;
        mcp::Objects objects;
        for (const py::handle item : (*kept)()) {
            const py::tuple t = py::reinterpret_borrow<py::tuple>(item);
            objects.emplace_back(t[0].cast<std::string>(),
                                 mcp::Object(aux_text(t[1]), aux_text(t[2]), aux_text(t[3])));
        }
        return objects;
    };
}

/// cora.mcp.Server: the options of the keywords, the objects of the function.
mcp::Server aux_server(const std::string &language, const std::string &python,
                       const std::vector<std::string> &data, const py::object &objects) {
    if (language != "python" && language != "cpp") {
        CORA_FAIL(Error::wrong_value,
                  "language is \"python\" or \"cpp\", not \"" + language + "\"");
    }
    mcp::Options options{language == "cpp" ? Language::cpp : Language::python, python, data};
    return mcp::Server(std::move(options), aux_source(objects));
}

/// Server.add_tool: a tool whose function is one of Python, from a dict to a dict or a string.
void aux_add_tool(mcp::Server &server, const std::string &name, const std::string &description,
                  const py::object &input_schema, const py::object &function) {
    const std::shared_ptr<py::object> kept = aux_kept(function);
    server.add_tool({name, description, aux_json(input_schema), [kept](const Json &arguments) {
                         py::gil_scoped_acquire gil;
                         const py::object value = (*kept)(aux_python(arguments));
                         return py::isinstance<py::str>(value) ? Json(value.cast<std::string>())
                                                               : aux_json(value);
                     }});
}

/// Server.call: the result of a tool as a dict.
py::object aux_call(mcp::Server &server, const std::string &name, const py::object &arguments) {
    return aux_python(server.call(name, arguments.is_none() ? Json() : aux_json(arguments)));
}

/// Server.handle: the reply to a message as a dict, None for a notification.
py::object aux_handle(mcp::Server &server, const py::object &message) {
    const Json reply = server.handle(aux_json(message));
    return reply.is_null() ? py::object(py::none()) : aux_python(reply);
}

/// Server.serve: stdio until stdin ends, without the GIL.
void aux_serve(mcp::Server &server) {
    py::gil_scoped_release released;
    server.serve();
}

/// cora.mcp.program: the program cora-mcp, without the GIL.
int aux_program(const std::vector<std::string> &args) {
    py::gil_scoped_release released;
    return mcp::program(args);
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// cora.mcp: the server class and the program.
void bind_mcp(py::module_ &top) {
    // Server --------------------------------------------------------------------------------------

    py::module_ m = top.def_submodule("mcp", "The MCP server of CORA++ (cora/mcp.py)");
    py::class_<mcp::Server> cls(m, "Server", docs::mcp_Server);
    cls.def(py::init(&aux_server), py::arg("language") = "python", py::arg("python") = "",
            py::arg("data") = std::vector<std::string>{}, py::arg("objects") = py::none(),
            docs::mcp_Server_Server)
        .def("add_tool", &aux_add_tool, py::arg("name"), py::arg("description"),
             py::arg("input_schema"), py::arg("function"), docs::mcp_Server_add_tool)
        .def(
            "tools", [](const mcp::Server &s) { return aux_python(s.tools()); },
            docs::mcp_Server_tools)
        .def("call", &aux_call, py::arg("name"), py::arg("arguments") = py::none(),
             docs::mcp_Server_call)
        .def("handle", &aux_handle, py::arg("message"), docs::mcp_Server_handle)
        .def("serve", &aux_serve, docs::mcp_Server_serve_none);


    // The program ---------------------------------------------------------------------------------

    m.def("program", &aux_program, py::arg("args"), docs::mcp_program);
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
