// bind_errors - the Python binding of errors, warnings, the terminal and the verbose switches
//
// A cora::Error becomes the class of its identifier in cora.errors with the record's fields as
// attributes; a warning becomes the CORAWarning subclass of its kind, an info or a result a call
// of cora._terminal, which logs it. The tables of identifiers come from errors.def and
// warnings.def, so cora.errors has no second copy of them. The library's stdout is Python's
// sys.stdout, so that a table printed during training shows in a notebook too.
//
// See also: bindings/bindings.h, bindings.cpp, cora/errors.py, cora/_terminal.py

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       01-October-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/message.h"
#include "cora/global/terminal.h"
#include "cora/global/verbose.h"
#include "global/python/bindings/bindings.h"

#include <exception>
#include <iostream>
#include <memory>
#include <optional>
#include <pyerrors.h>
#include <pylifecycle.h>
#include <string>
#include <string_view>
#include <vector>

using namespace cora;
using namespace cora::python;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The fields of a record as attributes of a Python object.
void aux_attributes(const py::object &target, const Message &m) {
    target.attr("kind") = kind_name(m.kind);
    target.attr("id") = m.id;
    target.attr("call") = m.call;
    target.attr("inner_call") = m.inner_call;
    target.attr("text") = m.text;
    target.attr("help") = m.help.empty() ? py::object(py::none()) : py::tuple(py::cast(m.help));
    target.attr("description") = id_description(m.kind, m.id);
}

/// Raises the cora::Error in flight as the Python class of its identifier, with its record.
// NOLINTNEXTLINE(performance-unnecessary-value-param): pybind11 takes a function pointer
void aux_translate_error(std::exception_ptr p) {
    try {
        if (p) {
            std::rethrow_exception(p);
        }
    } catch (const Error &e) {
        const py::object cls =
            py::module_::import("cora.errors").attr("BY_NAME")[Error::name(e.id())];
        const py::object error = cls(e.message());
        aux_attributes(error, e.record());
        py::module_::import("cora._terminal").attr("_noted")(error);
        PyErr_SetObject(cls.ptr(), error.ptr());
    }
}

/// Hands a warning of CORA to Python's warnings module as the CORAWarning subclass of its kind,
/// with the record's fields as attributes.
void aux_warn(const Message &warning) {
    if (!Py_IsInitialized()) {
        return;
    }
    py::gil_scoped_acquire gil;
    const py::object category =
        py::module_::import("cora.errors").attr("WARNINGS_BY_ID")[py::str(warning.id)];
    const py::object instance = category(warning.line());
    aux_attributes(instance, warning);
    py::module_::import("warnings").attr("warn")(instance, py::none(), 2);
}

/// Hands an info or a result to cora._terminal, which logs it under the name of its call.
void aux_info(const Message &message, Output kind) {
    if (!Py_IsInitialized()) {
        return;
    }
    py::gil_scoped_acquire gil;
    py::module_::import("cora._terminal")
        .attr("_log")(kind_name(message.kind), message.id, message.call, message.inner_call,
                      message.text, output_name(kind), message.time_s);
}

/// The style of a Python stream: whether it is a terminal, and its encoding.
terminal::Style aux_style(const char *name) {
    if (!Py_IsInitialized()) {
        return terminal::detect(false, "");
    }
    py::gil_scoped_acquire gil;
    const py::object stream = py::module_::import("sys").attr(name);
    if (stream.is_none()) {
        return terminal::detect(false, "");
    }
    const bool tty = py::hasattr(stream, "isatty") && stream.attr("isatty")().cast<bool>();
    const py::object encoding = py::getattr(stream, "encoding", py::none());
    // a stream of text without an encoding (io.StringIO) holds any character; the locale, and on
    // Windows the console's code page, say nothing about it
    return terminal::detect(tty, encoding.is_none() ? "utf-8" : encoding.cast<std::string>());
}

/// Writes text on a Python stream.
void aux_write(const char *name, std::string_view text) {
    if (!Py_IsInitialized()) {
        (std::string_view(name) == "stderr" ? std::cerr : std::cout) << text << std::flush;
        return;
    }
    py::gil_scoped_acquire gil;
    const py::object stream = py::module_::import("sys").attr(name);
    if (!stream.is_none()) {
        stream.attr("write")(py::str(text.data(), text.size()));
        stream.attr("flush")();
    }
}

/// The kind of verbose output of a name: "info", "table", "progress", "result" or "banner".
Output aux_output(const std::string &name) {
    for (const Output k :
         {Output::info, Output::table, Output::progress, Output::result, Output::banner}) {
        if (name == output_name(k)) {
            return k;
        }
    }
    CORA_FAIL(Error::wrong_value, "unknown kind of output '" + name +
                                      "'; use \"info\", \"table\", \"progress\", \"result\" or "
                                      "\"banner\"");
}

/// The record of the fields Python gives.
Message aux_record(const std::string &kind, const std::string &id, const std::string &call,
                   const std::string &inner_call, const std::string &text,
                   const std::vector<std::string> &help, std::optional<double> time_s = {}) {
    const MessageKind k = kind == "error"     ? MessageKind::error
                          : kind == "warning" ? MessageKind::warning
                          : kind == "result"  ? MessageKind::result
                                              : MessageKind::info;
    return {k, id, call, inner_call, text, help, time_s};
}

/// The rows (name, identifier, meaning) of a table of identifiers.
template <class Table>
py::list aux_table() {
    py::list rows;
    for (int i = 0; i < Table::count; ++i) {
        const auto id = static_cast<typename Table::Id>(i);
        rows.append(py::make_tuple(Table::name(id), Table::identifier(id), Table::meaning(id)));
    }
    return rows;
}

/// A VerboseScope that Python enters and leaves (`with cora.verbose(False):`).
struct PyVerboseScope {
    std::string function;
    std::optional<std::string> kind;
    bool on;
    std::unique_ptr<VerboseScope> scope;
};

/// Enters the scope of its switch.
void aux_enter(PyVerboseScope &s) {
    s.scope = s.kind ? std::make_unique<VerboseScope>(s.function, aux_output(*s.kind), s.on)
                     : std::make_unique<VerboseScope>(s.function, s.on);
}

/// The Python function `_warn`: a warning of the kind `name` handed to the hook.
void aux_warn_by_name(const std::string &name, const std::string &message) {
    for (int i = 0; i < Warning::count; ++i) {
        if (name == Warning::name(Warning::Id(i))) {
            warn(Warning::Id(i), message);
            return;
        }
    }
    CORA_FAIL(Error::wrong_value, "unknown warning '" + name + "'");
}

/// The Python function `_format`: the block of a message in the style of sys.stdout or sys.stderr
/// (as Python replaced them), or its JSON line.
std::string aux_format(const std::string &kind, const std::string &id, const std::string &call,
                       const std::string &inner_call, const std::string &text,
                       const std::vector<std::string> &help, const std::string &stream,
                       std::optional<double> time_s) {
    const Message record = aux_record(kind, id, call, inner_call, text, help, time_s);
    return output_format() == OutputFormat::json
               ? record.json() + "\n"
               : terminal::render(record, aux_style(stream == "out" ? "stdout" : "stderr"),
                                  Language::python);
}

/// The Python function `_json`: the record of a message as one JSON object.
std::string aux_json(const std::string &kind, const std::string &id, const std::string &call,
                     const std::string &inner_call, const std::string &text,
                     const std::vector<std::string> &help) {
    return aux_record(kind, id, call, inner_call, text, help).json();
}

/// The Python function `_error_block`: the block of an uncaught error on sys.stderr, its class
/// muted after the header, the lines of its traceback muted under its text; its JSON line with
/// set_output("json").
std::string aux_error_block(const std::string &id, const std::string &call,
                            const std::string &inner_call, const std::string &text,
                            const std::vector<std::string> &help, const std::string &class_name,
                            const std::vector<std::string> &trace) {
    const Message record = aux_record("error", id, call, inner_call, text, help);
    if (output_format() == OutputFormat::json) {
        return record.json() + "\n";
    }
    const terminal::Style style = aux_style("stderr");
    std::string out = terminal::render(record, style, Language::python, trace);
    out.insert(out.find('\n'), "  " + terminal::paint(class_name, terminal::Role::muted, style));
    return out;
}

/// The Python function `_help_call`: the call of help in Python.
std::string aux_help_call(const std::vector<std::string> &help) {
    return terminal::help_call(help, Language::python);
}

/// The Python function `output_format`: "text" or "json".
std::string aux_output_format() { return output_format() == OutputFormat::json ? "json" : "text"; }

/// The Python function `_set_verbose`: a function ("" for all) and a kind (none for all).
void aux_set_verbose(const std::string &function, const std::optional<std::string> &kind, bool on) {
    if (kind) {
        set_verbose(function, aux_output(*kind), on);
    } else {
        set_verbose(function, on);
    }
}

/// The Python function `_verbose`.
bool aux_verbose(const std::string &kind, const std::string &function) {
    return verbose(aux_output(kind), function);
}

/// The Python function `_print_info`.
void aux_print_info(const std::string &topic, const std::string &text, const std::string &kind,
                    std::optional<double> time_s) {
    print_info(topic, text, std::nullopt, aux_output(kind), time_s);
}

/// The Python function `_print_result`.
void aux_print_result(const std::string &verdict, const std::string &text,
                      std::optional<double> time_s) {
    print_result(verdict == "verified"    ? ResultVerdict::verified
                 : verdict == "falsified" ? ResultVerdict::falsified
                                          : ResultVerdict::unknown,
                 text, std::nullopt, time_s);
}

/// A scope of `_VerboseScope`, not yet entered.
PyVerboseScope aux_scope(const std::string &function, const std::optional<std::string> &kind,
                         bool on) {
    return PyVerboseScope{function, kind, on, nullptr};
}

/// Leaves the scope: the switch before.
void aux_leave(PyVerboseScope &s, const py::args & /*exception*/) { s.scope.reset(); }

/// The writer of Python's stdout.
void aux_write_stdout(std::string_view text) { aux_write("stdout", text); }

/// The style of Python's stdout.
terminal::Style aux_style_stdout() { return aux_style("stdout"); }

/// The writer of Python's stderr (the progress line, errors).
void aux_write_stderr(std::string_view text) { aux_write("stderr", text); }

/// The style of Python's stderr.
terminal::Style aux_style_stderr() { return aux_style("stderr"); }

} // namespace


// ===========================================  MAIN  =========================================== //

/// cora::Error becomes the class of its identifier in cora.errors (a ValueError, ...).
void bind_errors(py::module_ &m) {
    // Exceptions ----------------------------------------------------------------------------------

    py::register_exception_translator(&aux_translate_error);
    m.def("_error_table", &aux_table<Error>, "The rows of errors.def: (name, identifier, meaning)");


    // Warnings ------------------------------------------------------------------------------------

    set_warning_handler(&aux_warn);
    m.def("_warning_table", &aux_table<Warning>,
          "The rows of warnings.def: (name, identifier, meaning)");
    m.def("_warn", &aux_warn_by_name, py::arg("name"), py::arg("message"),
          "Hands a warning to the hook (for the tests of it)");


    // The terminal --------------------------------------------------------------------------------

    terminal::set_writer(terminal::Stream::out, &aux_write_stdout, &aux_style_stdout);
    terminal::set_writer(terminal::Stream::err, &aux_write_stderr, &aux_style_stderr);
    m.def("_format", &aux_format, py::arg("kind"), py::arg("id"), py::arg("call"),
          py::arg("inner_call"), py::arg("text"), py::arg("help"), py::arg("stream"),
          py::arg("time_s") = py::none(),
          "The block of a message for sys.stdout or sys.stderr, or its JSON line");
    m.def("_json", &aux_json, py::arg("kind"), py::arg("id"), py::arg("call"),
          py::arg("inner_call"), py::arg("text"), py::arg("help"),
          "The record of a message as one JSON object");
    m.def("_error_block", &aux_error_block, py::arg("id"), py::arg("call"), py::arg("inner_call"),
          py::arg("text"), py::arg("help"), py::arg("class_name"), py::arg("trace"),
          "The block of an uncaught error on sys.stderr with its traceback, or its JSON line");
    m.def("_help_call", &aux_help_call, py::arg("help"),
          "The call of help of a message's help arguments, in Python");
    m.def("set_output", py::overload_cast<const std::string &>(&set_output), py::arg("format"),
          docs::set_output_string);
    m.def("output_format", &aux_output_format, docs::output_format);


    // Verbose output ------------------------------------------------------------------------------

    set_info_handler(&aux_info);
    m.def("_set_verbose", &aux_set_verbose, py::arg("function"), py::arg("kind"), py::arg("on"),
          "Switches verbose output of a function (\"\" for all) and a kind (None for all)");
    m.def("reset_verbose", &reset_verbose, docs::reset_verbose);
    m.def("_verbose", &aux_verbose, py::arg("kind"), py::arg("function") = "",
          "Whether the verbose output of a kind and function is shown");
    m.def("_print_info", &aux_print_info, py::arg("topic"), py::arg("text"),
          py::arg("kind") = "info", py::arg("time_s") = py::none(),
          "Prints an info, if its kind is shown; time_s: a duration its text states");
    m.def("_print_result", &aux_print_result, py::arg("verdict"), py::arg("text"),
          py::arg("time_s") = py::none(),
          "Prints a result, if results are shown; time_s: a duration its text states");
    m.def("format_duration", &format_duration, py::arg("seconds"), docs::format_duration);
    py::class_<PyVerboseScope>(m, "_VerboseScope",
                               "A switch of verbose output for a with block (cora.verbose)")
        .def(py::init(&aux_scope), py::arg("function"), py::arg("kind"), py::arg("on"))
        .def("__enter__", &aux_enter, "Switches the output")
        .def("__exit__", &aux_leave, "Restores the switch before");
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
