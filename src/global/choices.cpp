// choices - the entries of an argument with choices, or of a group of a class or namespace
//
// The choices of an argument are read from the registries at the time of the call, so a method
// registered later is listed (registry.h). A table has a header line, the rows (Name, Description,
// Options, Registered in; a group: Name and Description, an inherited member marked with its class)
// and a last line with the call that shows one entry. One entry in detail is its name and
// description, where it was registered, the table of its options (Option, Type, Default, Allowed,
// Description) and how a call writes it in the language asked from. An option whose default its own
// limits refuse is required.
//
// Syntax:
//           list = choices(name);
//           list = choices(name, argument);
//           text = list.text(language, width);
//           entry = list.at(entry_name);
//           text = choice_text(entry, language, width);
//
// Inputs:
//           name - any string: a function, class or namespace, "LinearSys.reach"
//           argument - any string: an argument with choices or a group; optional, default "" (the
//                      one argument with choices of the function)
//           entry_name - the name of one entry
//           language - the language of the call forms
//           width - the columns of the text, 0 for the terminal's
//
// Outputs:
//           list - the entries
//           text - the table, or the entry in detail
//           entry - one entry
//
// See also: cora/global/help.h, help.cpp, help_text.h

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA lists the admissible values of an option only in its documentation.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/help.h"
#include "cora/global/message.h"
#include "cora/global/options.h"
#include "cora/global/registry.h"
#include "global/doc_index.h"
#include "global/help_text.h"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The options -------------------------------------------------------------------------------------

/// The type of an option as the language spells it (the registry holds Python's spelling).
std::string aux_type(const std::string &type, Language language) {
    if (language == Language::python) {
        return type;
    }
    static const std::map<std::string, std::string> cpp = {
        {"float", "double"},
        {"str", "std::string"},
        {"list[float]", "std::vector<double>"},
        {"list[int]", "std::vector<int>"},
        {"list[str]", "std::vector<std::string>"}};
    const auto found = cpp.find(type);
    return found != cpp.end() ? found->second : type;
}

/// Whether the default of an option is refused by its own limits: the option is required.
bool aux_required(const OptionInfo &o) {
    char *end = nullptr;
    const double value = std::strtod(o.default_value.c_str(), &end);
    const bool number = !o.default_value.empty() && end != nullptr && *end == '\0';
    return number &&
           !option::violation_of_number(o.limits, value, o.type == "int", o.default_value).empty();
}

/// The default of an option as the language writes it; "required" if it must be given.
std::string aux_default(const OptionInfo &o, Language language) {
    if (aux_required(o)) {
        return "required";
    }
    if (language == Language::python && (o.default_value == "true" || o.default_value == "false")) {
        return o.default_value == "true" ? "True" : "False";
    }
    return o.default_value.empty() ? "-" : o.default_value;
}

/// The names of the options, separated by commas.
std::string aux_option_names(const Choice &c) {
    std::string out;
    for (const OptionInfo &o : c.options) {
        out += (out.empty() ? "" : ", ") + o.name;
    }
    return out;
}


// The tables --------------------------------------------------------------------------------------

/// The rows of a table: an argument has four columns, a group two.
std::pair<std::vector<std::string>, std::vector<std::vector<std::string>>>
aux_rows(const Choices &list) {
    std::vector<std::vector<std::string>> rows;
    for (const Choice &c : list) {
        const std::string name = c.name + (c.is_default ? " (default)" : "");
        if (list.group()) {
            rows.push_back({name, c.description + (c.source.empty() ? "" : " (" + c.source + ")")});
        } else {
            rows.push_back({name, c.description, aux_option_names(c), c.source});
        }
    }
    if (list.group()) {
        return {{"Name", "Description"}, rows};
    }
    return {{"Name", "Description", "Options", "Registered in"}, rows};
}

/// The header line of a table: "LinearSys.reach: alg", or with the counts of a class's methods.
std::string aux_title(const Choices &list) {
    std::string title = list.function() + ": " + list.argument();
    if (!list.group() || list.argument() == "classes" || list.argument() == "functions") {
        return title;
    }
    // the own members, then those of each base
    std::size_t own = 0;
    std::vector<std::pair<std::string, std::size_t>> inherited;
    for (const Choice &c : list) {
        if (c.source.empty()) {
            ++own;
            continue;
        }
        auto it = std::find_if(inherited.begin(), inherited.end(),
                               [&](const auto &p) { return p.first == c.source; });
        if (it == inherited.end()) {
            inherited.emplace_back(c.source, 1);
        } else {
            ++it->second;
        }
    }
    title += " (" + std::to_string(own) + " own";
    for (const auto &[base, count] : inherited) {
        title += ", " + std::to_string(count) + " inherited from " + base;
    }
    return title + ")";
}

/// The line under a table: the call that shows one entry.
std::string aux_last_line(const Choices &list, Language language) {
    if (list.group()) {
        const bool module = list.argument() == "classes" || list.argument() == "functions";
        const std::string target = module ? "<name>" : list.function() + ".<name>";
        return detail::help_call(language, "\"" + target + "\"") + " for one of them.";
    }
    return detail::help_call(language, detail::function_argument(list.function()) + ", \"" +
                                           list.argument() + "\", \"<name>\"") +
           " for one of them.";
}

/// The call that chooses an entry, in the language asked from.
std::string aux_calls(const Choice &c, Language language) {
    // the operation, and the required options with a placeholder
    const std::size_t dot = c.function.rfind('.');
    const bool member = dot != std::string::npos;
    const std::string op = member ? c.function.substr(dot + 1) : c.function;
    std::string required_py, required_cpp;
    for (const OptionInfo &o : c.options) {
        if (aux_required(o)) {
            required_py += ", " + o.name + "=...";
            required_cpp += std::string(required_cpp.empty() ? "" : ", ") + "." + o.name + " = ...";
        }
    }
    if (language == Language::python) {
        const std::string who = member ? "sys." + op : "cora." + op;
        if (!member) {
            return {who + "(\"" + c.name + "\")"};
        }
        return {who + "(..., " + c.argument + "=\"" + c.name + "\"" + required_py + ")"};
    }
    if (!member) {
        return {"cora::" + op + "(\"" + c.name + "\");"};
    }
    if (c.call.empty()) {
        return {"(written in " + c.language + ": from C++ it is chosen by its name)"};
    }
    return {"sys." + op + "(..., " + c.call + "{" + required_cpp + "});"};
}


// The lookup --------------------------------------------------------------------------------------

/// The registry of a function and argument, with its owner; raises if there is none.
std::pair<const RegistryBase *, Owner>
aux_registry(const std::string &function, const std::string &argument, const std::string &who) {
    const auto found = detail::registries_of(function);
    std::vector<std::string> arguments;
    for (const auto &[registry, owner] : found) {
        if (argument.empty() ? found.size() == 1 : registry->argument() == argument) {
            return {registry, owner};
        }
        arguments.push_back(registry->argument());
    }
    detail::refuse_name(who, argument, "argument with choices of " + function, arguments);
}


/// The names of the entries.
std::vector<std::string> aux_names(const std::vector<Choice> &entries) {
    std::vector<std::string> out;
    out.reserve(entries.size());
    for (const Choice &c : entries) {
        out.push_back(c.name);
    }
    return out;
}

/// The table of the options of an entry; "" if it has none.
std::string aux_options_table(const Choice &choice, Language language, std::size_t width) {
    std::vector<std::vector<std::string>> rows;
    rows.reserve(choice.options.size());
    for (const OptionInfo &o : choice.options) {
        rows.push_back({o.name, aux_type(o.type, language), aux_default(o, language),
                        o.requirement.empty() ? "-" : o.requirement, o.doc});
    }
    if (rows.empty()) {
        return "";
    }
    return "\n" + detail::table(choice.name + ": options",
                                {"Option", "Type", "Default", "Allowed", "Description"}, rows,
                                width);
}

/// A group of a class or module; an unknown group raises with the closest one.
Choices aux_group(const detail::Resolved &what, const std::string &group, const std::string &who) {
    const std::vector<std::string> groups = detail::groups_of(what);
    if (std::find(groups.begin(), groups.end(), group) == groups.end()) {
        detail::refuse_name(who, group, "group of " + what.name, groups);
    }
    return Choices(what.name, group, detail::group_entries(what, group), true);
}

/// The name with "::" written as ".".
std::string aux_dotted(std::string name) {
    for (std::size_t at = name.find("::"); at != std::string::npos; at = name.find("::")) {
        name.replace(at, 2, ".");
    }
    return name;
}

} // namespace


// ===========================================  MAIN  =========================================== //


// The table ---------------------------------------------------------------------------------------

Choices::Choices(std::string function, std::string argument, std::vector<Choice> entries,
                 bool group)
    : function_(std::move(function)), argument_(std::move(argument)), entries_(std::move(entries)),
      group_(group) {}

const Choice &Choices::at(const std::string &name) const {
    // 1. the entry of the name
    const auto found = std::find_if(entries_.begin(), entries_.end(),
                                    [&](const Choice &c) { return c.name == name; });
    // 2. result: the entry, if it is there
    if (found != entries_.end()) {
        return *found;
    }
    // 3. else the closest one
    detail::refuse_name("cora.choices", name, "entry of " + function_ + ": " + argument_,
                        aux_names(entries_));
}

std::string Choices::text(Language language, std::size_t width) const {
    // 1. the header, the rows wrapped to the width, the line on how to see one
    const auto [header, rows] = aux_rows(*this);
    const std::size_t columns = detail::text_width(width);
    // 2. result
    return detail::table(aux_title(*this), header, rows, columns, aux_last_line(*this, language));
}

std::string Choices::html(Language language) const {
    // 1. the header line, the table, the line on how to see one
    const auto [header, rows] = aux_rows(*this);
    // 2. result
    return "<p><b>" + aux_title(*this) + "</b></p>\n" + detail::html_table(header, rows) + "<p>" +
           aux_last_line(*this, language) + "</p>\n";
}

std::string choice_text(const Choice &choice, Language language, std::size_t width) {
    // 1. the name and description, and where it was registered
    std::string out =
        choice.name + (choice.description.empty() ? "" : " - " + choice.description) +
        (choice.built_in ? "\n(built in)\n" : "\nregistered in " + choice.source + "\n");
    // 2. its options
    out += aux_options_table(choice, language, detail::text_width(width));
    // 3. result: and how a call chooses it
    return out + "\n" + aux_calls(choice, language) + "\n";
}


// The lookup --------------------------------------------------------------------------------------

Choices choices(const std::string &name, const std::string &argument) {
    // 1. the table, the errors naming cora::choices
    return detail::choices_for(name, argument, "cora::choices");
}

namespace detail {
// Entry parts -------------------------------------------------------------------------------------

std::string option_type(const std::string &type, Language language) {
    // 1. result: the registry's spelling, C++'s where it differs
    return aux_type(type, language);
}

std::string option_default(const OptionInfo &option, Language language) {
    // 1. result: "required", or the default as the language writes it
    return aux_default(option, language);
}

std::string choice_call(const Choice &choice, Language language) {
    // 1. result: the call that chooses the entry
    return aux_calls(choice, language);
}

Choices choices_for(const std::string &name, const std::string &argument, const std::string &who) {
    // 1. the name in the forms help takes
    const Resolved what = resolve(name, who);
    // 2. spelled as the library spells it: only help takes those of MATLAB, C++ and another case
    if (!what.spelled.empty() && who != "cora::help" && who != "cora.help") {
        CORA_FAIL(Error::wrong_value, who + ": \"" + name + "\" is spelled " + what.name +
                                          " here; cora.help takes the other spellings");
    }
    // 3. a function with an argument with choices: the entries of its registry
    if (what.kind == "function" && !registries_of(what.name).empty()) {
        const auto [registry, owner] = aux_registry(what.name, argument, who);
        return Choices(what.name, registry->argument(), registry->list(owner), false);
    }
    // 4. a class or module: a group
    if (what.kind == "class" || what.kind == "module") {
        return aux_group(what, argument, who);
    }
    // 5. anything else has no choices
    CORA_FAIL(Error::wrong_value, who + ": " + what.name + " has no argument with choices");
}

} // namespace detail

std::vector<Choices> all_choices() {
    // 1. the registries, made if they are not yet
    detail::load_registries();
    std::vector<Choices> out;
    // 2. every owner of every registry, one table each
    for (const RegistryBase *registry : registries()) {
        for (const Owner &owner : registry->owners()) {
            out.emplace_back(owner.name(), registry->argument(), registry->list(owner), false);
        }
    }
    // 3. result
    return out;
}

std::string first_sentence_of(const std::string &qualified) {
    // 1. the first record of the name, written with dots
    const std::vector<const detail::DocRecord *> found = detail::records_of(aux_dotted(qualified));
    // 2. result: its first sentence, "" if it has none
    return found.empty() ? "" : detail::first_sentence(found.front()->comment);
}

std::vector<std::string> help_names() {
    // 1. every class, method and free function, each name once
    std::vector<std::string> out;
    // 2. in the order of the records
    for (std::size_t k = 0; k < detail::doc_record_count; ++k) {
        const detail::DocRecord &r = detail::doc_records[k];
        const bool named = std::strcmp(r.kind, "property") != 0 &&
                           std::strcmp(r.kind, "operator") != 0 &&
                           std::strcmp(r.kind, "constructor") != 0;
        if (named && (out.empty() || out.back() != r.name)) {
            out.emplace_back(r.name);
        }
    }
    // 3. result
    return out;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
