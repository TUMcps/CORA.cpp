// bind_help - the Python binding of help, choices and the registration of algorithms
//
// The texts are those of C++ (help.h) with Python's call forms; cora/_help.py wraps them into the
// objects cora.help and cora.choices. An algorithm written in Python is stored in the registry of
// the algorithms (register_algorithm.h) like one of C++, with its function as its script, so that
// the systems, choices and help find it by its name.
//
// See also: bindings/bindings.h, cora/global/help.h, cora/_help.py, cora/dynamics/extend.py

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       09-December-2026
// Last update:   21-December-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/register_algorithm.h"
#include "cora/global/error.h"
#include "cora/global/help.h"
#include "cora/global/message.h"
#include "cora/global/options.h"
#include "cora/global/registry.h"
#include "cora/global/terminal.h"
#include "global/help_text.h"
#include "global/python/bindings/bindings.h"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::python;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The options of an entry as Python dicts: name, type, default, allowed, description.
py::list aux_options(const Choice &c) {
    py::list out;
    for (const OptionInfo &o : c.options) {
        py::dict d;
        d["name"] = o.name;
        d["type"] = o.type;
        d["default"] = o.default_value;
        d["allowed"] = o.requirement;
        d["description"] = o.doc;
        out.append(d);
    }
    return out;
}

/// The function of Python kept alive by the registry; released with the GIL held.
std::shared_ptr<const void> aux_script(const py::object &function) {
    return {new py::object(function), [](const void *p) {
                py::gil_scoped_acquire gil;
                delete static_cast<const py::object *>(p);
            }};
}

/// An algorithm of Python stored in the registry for system.operation.
void aux_register(const std::string &system, const std::string &operation, const std::string &name,
                  const py::object &function, const std::string &description,
                  const std::vector<std::vector<std::string>> &options, const std::string &source,
                  bool replace) {
    // 1. its options as the tables show them: name, type, default, description
    MethodDoc doc{description, {}, source, "Python", "", ""};
    for (const auto &o : options) {
        OptionInfo info;
        info.name = o.at(0);
        info.type = o.at(1);
        info.default_value = o.at(2);
        info.doc = o.at(3);
        doc.options.push_back(info);
    }
    // 2. the entry with its function, under the owner of system.operation
    dynamics::AlgorithmEntry entry;
    entry.script = aux_script(function);
    dynamics::algorithm_registry().add(algorithm_owner(system, operation), name, std::move(entry),
                                       doc, replace);
}

/// Choice `text` for Python.
auto aux_choice_text(const Choice &c, std::size_t width) {
    return choice_text(c, Language::python, width);
}

/// Choice `_repr_html_` for Python.
auto aux_choice_repr_html(const Choice &c) {
    return "<pre>" + choice_text(c, Language::python, 100) + "</pre>";
}

/// Choices `names` for Python.
auto aux_choices_names(const Choices &c) {
    std::vector<std::string> out;
    for (const Choice &e : c) {
        out.push_back(e.name);
    }
    return out;
}

/// Choices `__contains__` for Python.
auto aux_choices_contains(const Choices &c, const std::string &name) {
    return std::any_of(c.begin(), c.end(), [&](const Choice &e) { return e.name == name; });
}

/// The Python function `_help_text`.
auto aux_help_text(const std::string &name, const std::string &argument, const std::string &entry,
                   std::size_t width, bool styled) {
    const cora::detail::HelpStyleScope scope(styled ? terminal::style(terminal::Stream::out)
                                                    : terminal::Style{0, true, false});
    return help_text(name, argument, entry, Language::python, width);
}

/// The Python function `_help_json`: the page as JSON text, its calls in "python" or "cpp".
auto aux_help_json(const std::string &name, const std::string &argument, const std::string &entry,
                   const std::string &language) {
    if (language != "python" && language != "cpp") {
        CORA_FAIL(Error::wrong_value,
                  "language is \"python\" or \"cpp\", not \"" + language + "\"");
    }
    const Language chosen = language == "cpp" ? Language::cpp : Language::python;
    return help_json(name, argument, entry, chosen).dump();
}

/// The Python function `_proofs_json`: the result of proofs as JSON text.
auto aux_proofs_json(const std::string &status, const std::string &cls,
                     const std::string &guarantee) {
    return proofs(status, cls, guarantee).dump();
}

/// The Python function `_choices`.
auto aux_choices(const std::string &name, const std::string &argument) {
    return cora::detail::choices_for(name, argument, "cora.choices");
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_help(py::module_ &m) {
    // Choice --------------------------------------------------------------------------------------

    py::class_<Choice>(m, "Choice", docs::Choice)
        .def_readonly("name", &Choice::name, docs::Choice_name)
        .def_readonly("description", &Choice::description, docs::Choice_description)
        .def_property_readonly("options", &aux_options, docs::Choice_options)
        .def_readonly("source", &Choice::source, docs::Choice_source)
        .def_readonly("is_default", &Choice::is_default, docs::Choice_is_default)
        .def_readonly("function", &Choice::function, docs::Choice_function)
        .def_readonly("argument", &Choice::argument, docs::Choice_argument)
        .def("text", &aux_choice_text, py::arg("width") = 0, "The entry in detail")
        .def("__str__", [](const Choice &c) { return choice_text(c, Language::python); })
        .def("__repr__", [](const Choice &c) { return choice_text(c, Language::python); })
        .def("_repr_html_", &aux_choice_repr_html);


    // Choices -------------------------------------------------------------------------------------

    py::class_<Choices>(m, "Choices", docs::Choices)
        .def_property_readonly("function", &Choices::function, docs::Choices_function)
        .def_property_readonly("argument", &Choices::argument, docs::Choices_argument)
        .def_property_readonly("entries", &Choices::entries, docs::Choices_entries)
        .def("names", &aux_choices_names, "The names of the entries")
        .def("__len__", &Choices::size)
        .def(
            "__iter__", [](const Choices &c) { return py::make_iterator(c.begin(), c.end()); },
            py::keep_alive<0, 1>())
        .def("__getitem__", &Choices::at, py::arg("name"), py::return_value_policy::copy)
        .def("__contains__", &aux_choices_contains)
        .def(
            "text",
            [](const Choices &c, std::size_t width) { return c.text(Language::python, width); },
            py::arg("width") = 0, docs::Choices_text)
        .def("__str__", [](const Choices &c) { return c.text(Language::python); })
        .def("__repr__", [](const Choices &c) { return c.text(Language::python); })
        .def("_repr_html_", [](const Choices &c) { return c.html(Language::python); });


    // Functions -----------------------------------------------------------------------------------

    m.def("_help_text", &aux_help_text, py::arg("name") = "", py::arg("argument") = "",
          py::arg("entry") = "", py::arg("width") = 0, py::arg("styled") = false,
          "The page of cora.help with Python's calls; in the looks of sys.stdout if styled");
    m.def("_help_json", &aux_help_json, py::arg("name") = "", py::arg("argument") = "",
          py::arg("entry") = "", py::arg("language") = "python",
          "The page of cora.help_json as JSON text");
    m.def("_proofs_json", &aux_proofs_json, py::arg("status") = "", py::arg("cls") = "",
          py::arg("guarantee") = "", "The result of cora.proofs as JSON text");
    m.def("_choices", &aux_choices, py::arg("name"), py::arg("argument") = "",
          "The table of cora.choices");
    m.def("_help_names", &help_names, "Every name that cora.help takes");
    m.def("_register_algorithm", &aux_register, py::arg("system"), py::arg("operation"),
          py::arg("name"), py::arg("function"), py::arg("description"), py::arg("options"),
          py::arg("source"), py::arg("replace"), "Stores an algorithm of Python in the registry");
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
