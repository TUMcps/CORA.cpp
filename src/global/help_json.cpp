// help_json - the help of a name as data: what help prints, as a JSON value
//
// The same names, tables and entries as help (help.cpp), from the same records: the parts of a
// function's documentation block (scripts/gen_docs.cpp writes them as JSON beside the block), its
// overloads, the choices of its arguments read from the registries at the time of the call, the
// guarantee of its result (the Guarantee: line of its block), its proof status (proof_of.h) and,
// for an operation of Tensor, its gradient (ops.def). The calls are written in the language asked
// for. Every value has the member "kind": "overview", "topic", "module", "class", "several",
// "function", "choices", "group" or "choice"; "help" is the call of help that shows the same page.
//
// Syntax:
//           j = help_json();
//           j = help_json(name);
//           j = help_json(name, argument);
//           j = help_json(name, argument, entry);
//           j = help_json(name, argument, entry, language);
//
// Inputs:
//           name - any string: a class, function, method, namespace or topic; optional, default ""
//                  (the overview)
//           argument - any string: an argument with choices or a group; optional, default ""
//           entry - any string: one entry of that table; optional, default ""
//           language - the language of the calls; optional, default Language::cpp
//
// Outputs:
//           j - the page as data (its text: j.dump(2) in C++, json.dumps(j) in Python)
//
// See also: cora/global/help.h, help.cpp, choices.cpp, cora/global/json.h

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       14-December-2026
// Last update:   21-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB's help prints the comments of the files as text.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/help.h"
#include "cora/global/json.h"
#include "cora/global/message.h"
#include "cora/global/options.h"
#include "cora/global/registry.h"
#include "cora/global/tensor/tensor.h"
#include "global/doc_index.h"
#include "global/help_text.h"
#include "global/proof_of.h"

#include <cstddef>
#include <cstring>
#include <set>
#include <string>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The parts -------------------------------------------------------------------------------------

/// "cpp" or "python".
std::string aux_language(Language language) {
    return language == Language::python ? "python" : "cpp";
}

/// The strings as a JSON array.
Json aux_strings(const std::vector<std::string> &items) {
    Json out = Json::array();
    for (const std::string &item : items) {
        out.push(item);
    }
    return out;
}

/// A name and its summary.
Json aux_named(const std::string &name, const std::string &summary) {
    return Json::object().set("name", name).set("summary", summary);
}

/// One entry of a table: its name, description, options and the call that chooses it.
Json aux_choice(const Choice &c, Language language) {
    Json options = Json::array();
    for (const OptionInfo &o : c.options) {
        const std::string value = detail::option_default(o, language);
        options.push(Json::object()
                         .set("name", o.name)
                         .set("type", detail::option_type(o.type, language))
                         .set("default", value == "required" ? Json() : Json(value))
                         .set("required", value == "required")
                         .set("allowed", o.requirement)
                         .set("description", o.doc));
    }
    Json out = Json::object()
                   .set("name", c.name)
                   .set("description", c.description)
                   .set("default", c.is_default)
                   .set("built_in", c.built_in)
                   .set("source", c.source)
                   .set("language", c.language)
                   .set("options", options);
    // an entry of a group is a member; one of an argument is chosen by a call
    if (!c.function.empty() && !c.argument.empty() && c.function.find('.') != std::string::npos) {
        out.set("call", detail::choice_call(c, language));
    }
    // an algorithm has its own proof: one proven one does not make the others proven
    if (c.argument == "alg") {
        out.set("proof", detail::algorithm_proof(c.function, c.name, c.built_in));
    }
    return out;
}

/// The entries of a table.
Json aux_entries(const Choices &table, Language language) {
    Json out = Json::array();
    for (const Choice &c : table) {
        if (table.group()) {
            out.push(Json::object()
                         .set("name", c.name)
                         .set("summary", c.description)
                         .set("inherited_from", c.source));
        } else {
            out.push(aux_choice(c, language));
        }
    }
    return out;
}

/// A call of Syntax, or a value of an input, in the language.
std::string aux_call(const std::string &line, Language language) {
    return language == Language::python ? detail::python_syntax(line) : line;
}

/// The values and fields of the entries of Inputs or Outputs, their calls in the language.
Json aux_in_language(const Json &entries, Language language) {
    Json out = entries;
    for (Json &entry : out.items) {
        for (auto &[key, value] : entry.members) {
            if (key == "values") {
                for (Json &v : value.items) {
                    v.set("value", aux_call(v.at("value").text, language));
                }
            } else if (key == "fields") {
                value = aux_in_language(value, language);
            }
        }
    }
    return out;
}

/// The gradient of an operation of Tensor (ops.def), null for another name.
Json aux_gradient(const std::string &parent, const std::string &member) {
    if (parent != "Tensor") {
        return {};
    }
    for (const OpInfo &op : tensor_ops()) {
        if (member == op.name) {
            switch (op.gradient) {
            case Gradient::differentiable:
                return "differentiable";
            case Gradient::piecewise:
                return "piecewise";
            case Gradient::not_differentiable:
                return "not_differentiable";
            }
        }
    }
    return {};
}


// The overview ------------------------------------------------------------------------------------

/// The names and summaries of a list of the overview.
Json aux_listed(const std::vector<std::string> &names) {
    Json out = Json::array();
    for (const std::string &n : names) {
        const std::vector<const detail::DocRecord *> found = detail::records_of(n);
        out.push(aux_named(n, found.empty() ? "" : detail::first_sentence(found.front()->comment)));
    }
    return out;
}

/// One section of the overview: its title, its module and group, the names it lists.
Json aux_section(const std::string &title, const std::string &module, const std::string &group,
                 const std::vector<std::string> &names) {
    return Json::object()
        .set("title", title)
        .set("module", module)
        .set("group", group)
        .set("names", aux_listed(names));
}

/// The overview: help's sections (classes, algorithms, settings) and what can be registered.
Json aux_overview() {
    Json sections = Json::array();
    sections.push(aux_section("Sets", "sets", "", detail::overview_classes("sets", "")));
    for (const char *group : {"continuous", "discrete time", "hybrid", "controlled"}) {
        sections.push(aux_section("Dynamics", "dynamics", group,
                                  detail::overview_classes("dynamics", group)));
    }
    sections.push(aux_section("Algorithms", "dynamics.alg", "", detail::overview_algorithms()));
    sections.push(aux_section("Neural networks", "nn", "", detail::overview_classes("nn", "")));
    sections.push(aux_section("Specifications", "specification", "",
                              detail::overview_classes("specification", "")));
    sections.push(aux_section("Settings", "cora", "", detail::overview_settings()));
    // what can be registered, for which functions
    Json listed = Json::array();
    for (const RegistryBase *registry : registries()) {
        std::set<std::string> functions;
        for (const Owner &owner : registry->owners()) {
            functions.insert(owner.name());
        }
        listed.push(Json::object()
                        .set("argument", registry->argument())
                        .set("what", registry->doc().what)
                        .set("functions", aux_strings({functions.begin(), functions.end()})));
    }
    return Json::object()
        .set("kind", "overview")
        .set("version", detail::version_text())
        .set("sections", sections)
        .set("registries", listed)
        .set("proof", Json::object()
                          .set("definition", detail::proof_definition())
                          .set("coralean_commit", detail::proof_commit()));
}

/// The topic "register": each registry, how to register an entry in the language.
Json aux_topic(const std::string &name, Language language) {
    if (const std::string text = detail::topic_text(name); !text.empty()) {
        return Json::object().set("kind", "topic").set("name", name).set("text", text);
    }
    detail::load_registries();
    Json listed = Json::array();
    for (const RegistryBase *registry : registries()) {
        std::set<std::string> functions;
        for (const Owner &owner : registry->owners()) {
            functions.insert(owner.name());
        }
        const RegistryDoc &doc = registry->doc();
        listed.push(Json::object()
                        .set("argument", registry->argument())
                        .set("what", doc.what)
                        .set("functions", aux_strings({functions.begin(), functions.end()}))
                        .set("how", language == Language::python ? doc.python : doc.cpp));
    }
    return Json::object().set("kind", "topic").set("name", name).set("registries", listed);
}


// Names -------------------------------------------------------------------------------------------

/// The groups of a class or module, each a list of names and summaries.
Json aux_groups(const detail::Resolved &what) {
    Json groups = Json::object();
    for (const std::string &group : detail::groups_of(what)) {
        Json entries = Json::array();
        for (const Choice &c : detail::group_entries(what, group)) {
            entries.push(Json::object()
                             .set("name", c.name)
                             .set("summary", c.description)
                             .set("inherited_from", c.source));
        }
        groups.set(group, entries);
    }
    return groups;
}

/// The parts of a record's block (or its comment), the calls in the language.
Json aux_parts(const detail::DocRecord &r, Language language) {
    Json parts = r.json[0] != '\0' ? Json::parse(r.json) : Json::object();
    if (parts.find("summary") == nullptr) {
        parts.set("summary", detail::first_sentence(r.comment));
        parts.set("description", std::string(r.comment));
    }
    if (const Json *syntax = parts.find("syntax"); syntax != nullptr) {
        Json calls = Json::array();
        for (const Json &line : syntax->items) {
            calls.push(aux_call(line.text, language));
        }
        parts.set("syntax", calls);
    }
    for (const char *key : {"inputs", "outputs"}) {
        if (const Json *entries = parts.find(key); entries != nullptr) {
            parts.set(key, aux_in_language(*entries, language));
        }
    }
    return parts;
}

/// The members of `from` set on `to`, in their order, with the examples of the language only.
void aux_merge(Json &to, const Json &from, Language language) {
    for (const auto &[key, value] : from.members) {
        if (key == "examples_cpp" || key == "examples_python") {
            if (key == "examples_" + aux_language(language)) {
                to.set("examples", value);
            }
        } else {
            to.set(key, value);
        }
    }
    if (to.find("examples") == nullptr) {
        to.set("examples", Json::array());
    }
}

/// A class: its comment, the block of its constructor file, its groups.
Json aux_class(const detail::Resolved &what, Language language) {
    const detail::DocRecord *r = detail::class_record(what.name);
    Json out = Json::object()
                   .set("kind", "class")
                   .set("name", what.name)
                   .set("module", r->module)
                   .set("group", r->group);
    std::vector<std::string> bases;
    for (std::string rest = r->bases; !rest.empty();) {
        const std::size_t comma = rest.find(',');
        bases.push_back(rest.substr(0, comma));
        rest = comma == std::string::npos ? "" : rest.substr(comma + 1);
        rest.erase(0, rest.find_first_not_of(' '));
    }
    out.set("bases", aux_strings(bases));
    aux_merge(out, aux_parts(*r, language), language);
    out.set("description", std::string(r->comment));
    return out.set("groups", aux_groups(what));
}

/// A function: the parts of its block, its overloads, the choices of its arguments.
Json aux_function(const std::string &name, Language language) {
    const std::vector<const detail::DocRecord *> records = detail::records_of(name);
    const detail::DocRecord *main = records.front();
    for (const detail::DocRecord *r : records) {
        main = main->block[0] == '\0' && r->block[0] != '\0' ? r : main;
    }
    Json out = Json::object()
                   .set("kind", "function")
                   .set("name", name)
                   .set("member_of", main->parent)
                   .set("record", main->kind)
                   .set("module", main->module);
    aux_merge(out, aux_parts(*main, language), language);
    // the overloads, each with its parameter types and comment
    Json overloads = Json::array();
    for (const detail::DocRecord *r : records) {
        overloads.push(
            Json::object().set("signature", r->signature).set("comment", std::string(r->comment)));
    }
    out.set("overloads", overloads);
    // the guarantee of the block, the gradient of ops.def
    if (out.find("guarantee") == nullptr) {
        out.set("guarantee", Json());
    }
    const std::size_t dot = name.rfind('.');
    out.set("differentiable", dot == std::string::npos
                                  ? Json()
                                  : aux_gradient(name.substr(0, dot), name.substr(dot + 1)));
    // whether it is proven, per row and per algorithm
    out.set("proof", detail::proof_of(name, true));
    // the choices of its arguments, read now
    Json choices = Json::object();
    for (const auto &[registry, owner] : detail::registries_of(name)) {
        choices.set(registry->argument(),
                    aux_entries(detail::choices_for(name, registry->argument(),
                                                    detail::help_name(language)),
                                language));
    }
    return out.set("choices", choices);
}


// The pages ---------------------------------------------------------------------------------------

/// The page of a resolved name.
Json aux_page(const detail::Resolved &what, Language language) {
    if (what.kind == "topic") {
        return aux_topic(what.name, language);
    }
    if (what.kind == "module") {
        return Json::object()
            .set("kind", "module")
            .set("name", what.name)
            .set("groups", aux_groups(what));
    }
    if (what.kind == "class") {
        return aux_class(what, language);
    }
    if (what.kind == "several") {
        return Json::object()
            .set("kind", "several")
            .set("name", what.name)
            .set("candidates", aux_strings(what.candidates));
    }
    if (what.kind != "function") {
        CORA_FAIL(Error::report_to_dev,
                  "help_json has no page for a name of kind '" + what.kind + "'");
    }
    return aux_function(what.name, language);
}

/// The page of a table of choices, or of one entry of it; the function's name into canonical.
Json aux_table_page(const std::string &name, const std::string &argument, const std::string &entry,
                    Language language, std::string &canonical) {
    const Choices table = detail::choices_for(name, argument, detail::help_name(language));
    canonical = table.function();
    if (!entry.empty()) {
        return aux_choice(table.at(entry), language)
            .set("kind", "choice")
            .set("function", table.function())
            .set("argument", table.argument());
    }
    return Json::object()
        .set("kind", table.group() ? "group" : "choices")
        .set("name", table.function())
        .set("argument", table.argument())
        .set("entries", aux_entries(table, language));
}

/// The page of a name, and how it was spelled if not as given; its resolved name into canonical.
Json aux_name_page(const std::string &name, Language language, std::string &canonical) {
    const detail::Resolved what = detail::resolve(name, detail::help_name(language));
    canonical = what.name;
    Json page = aux_page(what, language);
    if (!what.spelled.empty()) {
        page.set("spelled", what.spelled);
    }
    return page;
}

/// The quoted arguments of the call of help that shows the same page.
std::string aux_help_args(const std::string &name, const std::string &argument,
                          const std::string &entry) {
    std::string args = name.empty() ? "" : "\"" + name + "\"";
    for (const std::string *part : {&argument, &entry}) {
        args += part->empty() ? "" : ", \"" + *part + "\"";
    }
    return args;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Json help_json(const std::string &name, const std::string &argument, const std::string &entry,
               Language language) {
    // 1. the page: the overview, a table or one entry, or what the name is
    std::string canonical = name;
    Json page = name.empty()       ? aux_overview()
                : argument.empty() ? aux_name_page(name, language, canonical)
                                   : aux_table_page(name, argument, entry, language, canonical);
    // 2. the language and the call of help that shows the page
    page.set("language", aux_language(language));
    page.set("help", detail::help_call(language, aux_help_args(canonical, argument, entry)));
    // 3. result
    return page;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
