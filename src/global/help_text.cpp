// help_text - what the pages of help and the tables of choices share: records, names, tables
//
// The records are sorted by name (strcmp order), so the records of a name are found by binary
// search. A name given to help is read with "::" as "."; leading parts that are "cora" or a module
// are dropped until the rest is known. A bare name that is no class, function or module is looked
// for among the methods: one class that has it is taken, several are listed. The groups of a class
// hold its own members and those inherited from its bases (the nearest first, a name once). A table
// is wrapped to the width: each column takes its widest cell, and while the row is too wide the
// widest column gives up width, down to 12 characters.
//
// See also: help_text.h, cora/global/help.h

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB's help reads the comments of the files.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/help_text.h"

#include "cora/dynamics/algorithms/register_algorithm.h"
#include "cora/global/error.h"
#include "cora/global/help.h"
#include "cora/global/message.h"
#include "cora/global/options.h"
#include "cora/global/registry.h"
#include "cora/global/tensor/backend_registry.h"
#include "cora/global/version.h"
#include "global/doc_index.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace cora::detail {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The space between two columns of a table.
constexpr std::size_t kGap = 3;

/// The parts of a text between the separators.
std::vector<std::string> aux_parts_by(const std::string &text, char separator) {
    std::vector<std::string> out;
    std::size_t at = 0;
    for (std::size_t sep = text.find(separator); sep != std::string::npos;
         sep = text.find(separator, at)) {
        out.push_back(text.substr(at, sep - at));
        at = sep + 1;
    }
    out.push_back(text.substr(at));
    return out;
}

/// The parts of a name between its dots.
std::vector<std::string> aux_parts(const std::string &name) { return aux_parts_by(name, '.'); }

/// The parts joined by dots, from the k-th on.
std::string aux_join(const std::vector<std::string> &parts, std::size_t from) {
    std::string out;
    for (std::size_t k = from; k < parts.size(); ++k) {
        out += (out.empty() ? "" : ".") + parts[k];
    }
    return out;
}

/// The name with "::" (C++) and "/" (MATLAB) as "." and without spaces at its ends.
std::string aux_dotted(std::string name) {
    for (std::size_t at = name.find("::"); at != std::string::npos; at = name.find("::")) {
        name.replace(at, 2, ".");
    }
    std::replace(name.begin(), name.end(), '/', '.');
    const std::size_t first = name.find_first_not_of(' ');
    const std::size_t last = name.find_last_not_of(' ');
    return first == std::string::npos ? "" : name.substr(first, last - first + 1);
}

/// Whether a part is "cora" or a part of a module, which a name may lead with.
bool aux_namespace_part(const std::string &part) {
    static const std::set<std::string> parts = {"cora", "sets",          "dynamics", "alg",   "nn",
                                                "rl",   "specification", "plotting", "tensor"};
    return parts.count(part) != 0;
}

/// What a name is, if help knows it as it is written.
std::string aux_kind_of(const std::string &name) {
    const std::vector<std::string> mods = modules();
    if (std::find(mods.begin(), mods.end(), name) != mods.end()) {
        return "module";
    }
    if (class_record(name) != nullptr) {
        return "class";
    }
    return records_of(name).empty() ? "" : "function";
}

/// Every class and method that has `member` as its last part.
std::vector<std::string> aux_having(const std::string &member) {
    std::vector<std::string> out;
    for (std::size_t k = 0; k < doc_record_count; ++k) {
        const DocRecord &r = doc_records[k];
        const std::string name = r.name;
        const bool match =
            std::strcmp(r.kind, "method") == 0 && name.size() > member.size() &&
            name.compare(name.size() - member.size() - 1, std::string::npos, "." + member) == 0;
        if (match && (out.empty() || out.back() != name)) {
            out.push_back(name);
        }
    }
    return out;
}

/// The names of a list separated by commas.
std::vector<std::string> aux_list(const std::string &text) {
    std::vector<std::string> out;
    for (const std::string &part : aux_parts_by(text, ',')) {
        if (!part.empty()) {
            out.push_back(part);
        }
    }
    return out;
}

/// An entry of a group: a name, its description, the class it is inherited from ("" if own).
Choice aux_entry(const std::string &name, const std::string &description, const std::string &from,
                 const std::string &owner, const std::string &group) {
    Choice c;
    c.name = name;
    c.description = description;
    c.source = from;
    c.function = owner;
    c.argument = group;
    return c;
}

/// The member name of a record: its name after the class and the dot.
std::string aux_member(const DocRecord &r) {
    return std::string(r.name).substr(std::strlen(r.parent) + 1);
}

/// The members of a class and of its bases, each with the base it comes from ("" for its own):
/// the nearest class first; a member that a nearer class declares hides the others of its name,
/// and constructors are not inherited.
std::vector<std::pair<const DocRecord *, std::string>>
aux_members_with_bases(const std::string &cls) {
    // the class and its bases, the nearest first
    std::vector<std::string> lineage{cls};
    for (std::size_t at = 0; at < lineage.size(); ++at) {
        const DocRecord *record = class_record(lineage[at]);
        for (const std::string &base :
             record ? aux_list(record->bases) : std::vector<std::string>{}) {
            if (std::find(lineage.begin(), lineage.end(), base) == lineage.end()) {
                lineage.push_back(base);
            }
        }
    }
    // the members, level by level
    std::vector<std::pair<const DocRecord *, std::string>> out;
    std::set<std::string> seen;
    for (std::size_t at = 0; at < lineage.size(); ++at) {
        std::set<std::string> level;
        for (const DocRecord *r : members_of(lineage[at])) {
            const std::string key = std::string(r->kind) + " " + aux_member(*r);
            const bool hidden =
                seen.count(key) != 0 || (at > 0 && std::strcmp(r->kind, "constructor") == 0);
            if (!hidden) {
                level.insert(key);
                out.emplace_back(r, at == 0 ? "" : lineage[at]);
            }
        }
        seen.insert(level.begin(), level.end());
    }
    return out;
}


/// The records of the name from the first one on, in header order.
std::vector<const DocRecord *> aux_run_of(const std::string &name, const DocRecord *first) {
    std::vector<const DocRecord *> out;
    for (const DocRecord *r = first; r != doc_records + doc_record_count && name == r->name; ++r) {
        out.push_back(r);
    }
    return out;
}

/// The kind and name of a topic, the name, or its rest without leading namespaces; empty if none.
std::pair<std::string, std::string> aux_known_rest(const std::vector<std::string> &parts) {
    if (parts.size() == 1 && parts[0] == "register") {
        return {"topic", parts[0]};
    }
    for (std::size_t from = 0; from < parts.size(); ++from) {
        const std::string rest = aux_join(parts, from);
        const std::string kind = aux_kind_of(rest);
        if (!kind.empty()) {
            return {kind, rest};
        }
        if (!aux_namespace_part(parts[from])) {
            break;
        }
    }
    return {"", ""};
}

/// Whether `name` ends with `canonical` as it is spelled.
bool aux_contains_case(const std::string &name, const std::string &canonical) {
    return name.size() >= canonical.size() &&
           name.compare(name.size() - canonical.size(), canonical.size(), canonical) == 0;
}

/// The name in lower case.
std::string aux_lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

/// The parts with the first one after the namespaces spelled as the one class whose name it is
/// in any case ("zonotope" as "Zonotope"); as they are if no class or several match.
std::vector<std::string> aux_class_case(std::vector<std::string> parts) {
    // the first part that is no namespace
    std::size_t at = 0;
    while (at + 1 < parts.size() && aux_namespace_part(parts[at])) {
        ++at;
    }
    // the classes of that name in any case
    std::set<std::string> found;
    for (std::size_t k = 0; k < doc_record_count; ++k) {
        const DocRecord &r = doc_records[k];
        if (std::strcmp(r.kind, "class") == 0 && aux_lower(r.name) == aux_lower(parts[at])) {
            found.insert(r.name);
        }
    }
    if (found.size() == 1) {
        parts[at] = *found.begin();
    }
    return parts;
}

/// aux_known_rest of the parts as written, else with the class in the case of the library.
std::pair<std::string, std::string> aux_known_any_case(const std::vector<std::string> &parts) {
    const std::pair<std::string, std::string> found = aux_known_rest(parts);
    return found.first.empty() ? aux_known_rest(aux_class_case(parts)) : found;
}

/// Whether `raw` spells the name `canonical` another way: with "::" or "/", or in another case.
bool aux_other_spelling(const std::string &raw, const std::string &dotted,
                        const std::string &canonical) {
    return raw.find("::") != std::string::npos || raw.find('/') != std::string::npos ||
           !aux_contains_case(dotted, canonical);
}

/// Every name the closest of which an unknown one is told: the topics, modules and names.
std::vector<std::string> aux_all_names() {
    std::vector<std::string> known = topics();
    for (const std::vector<std::string> &more : {modules(), help_names()}) {
        known.insert(known.end(), more.begin(), more.end());
    }
    return known;
}

/// The classes or free functions of a module, a name once.
std::vector<Choice> aux_module_entries(const Resolved &what, const std::string &group) {
    std::vector<Choice> out;
    const char *kind = group == "classes" ? "class" : "function";
    for (std::size_t k = 0; k < doc_record_count; ++k) {
        const DocRecord &r = doc_records[k];
        const bool fits = what.name == r.module && std::strcmp(r.kind, kind) == 0;
        if (fits && (out.empty() || out.back().name != r.name)) {
            out.push_back(aux_entry(r.name, first_sentence(r.comment), "", what.name, group));
        }
    }
    return out;
}

/// The members of a class of one kind, its own and inherited: a name once for methods and
/// properties, each overload of an operator or constructor.
std::vector<Choice> aux_class_entries(const Resolved &what, const std::string &group) {
    const std::string kind = group == "constructors" ? "constructor"
                             : group == "methods"    ? "method"
                             : group == "properties" ? "property"
                                                     : "operator";
    std::vector<Choice> out;
    std::set<std::string> shown;
    for (const auto &[r, from] : aux_members_with_bases(what.name)) {
        const bool overloads = kind == "constructor" || kind == "operator";
        const std::string name = overloads ? aux_member(*r) + r->signature : aux_member(*r);
        if (kind == r->kind && shown.insert(name).second) {
            out.push_back(aux_entry(name, first_sentence(r->comment), from, what.name, group));
        }
    }
    return out;
}

/// The widths of the columns: each its widest cell, then the widest gives up width while the row
/// is wider than `width`, down to 12.
std::vector<std::size_t> aux_widths(const std::vector<std::vector<std::string>> &all,
                                    std::size_t width) {
    std::vector<std::size_t> widths(all.front().size(), 0);
    for (const auto &row : all) {
        for (std::size_t c = 0; c < row.size(); ++c) {
            widths[c] = std::max(widths[c], row[c].size());
        }
    }
    std::size_t total = kGap * (widths.size() - 1);
    for (const std::size_t w : widths) {
        total += w;
    }
    for (auto widest = std::max_element(widths.begin(), widths.end());
         total > width && *widest > 12; widest = std::max_element(widths.begin(), widths.end())) {
        --*widest;
        --total;
    }
    return widths;
}

/// One row of a table: each cell wrapped in its column, the lines side by side.
std::string aux_row(const std::vector<std::string> &row, const std::vector<std::size_t> &widths) {
    std::vector<std::vector<std::string>> cells;
    std::size_t height = 1;
    for (std::size_t c = 0; c < row.size(); ++c) {
        cells.push_back(wrap(row[c], widths[c]));
        height = std::max(height, cells.back().size());
    }
    std::string out;
    for (std::size_t line = 0; line < height; ++line) {
        std::string text;
        for (std::size_t c = 0; c < row.size(); ++c) {
            const std::string cell = line < cells[c].size() ? cells[c][line] : "";
            text +=
                cell + std::string(c + 1 < row.size() ? widths[c] - cell.size() + kGap : 0, ' ');
        }
        out += text.substr(0, text.find_last_not_of(' ') + 1) + "\n";
    }
    return out;
}

/// A text with <, > and & escaped for HTML.
std::string aux_escape(const std::string &text) {
    std::string out;
    for (const char c : text) {
        out += c == '<' ? "&lt;" : c == '>' ? "&gt;" : c == '&' ? "&amp;" : std::string(1, c);
    }
    return out;
}

/// One row of an HTML table, its cells of the tag (th or td).
std::string aux_html_row(const std::vector<std::string> &row, const std::string &tag) {
    std::string out = "<tr>";
    for (const std::string &cell : row) {
        out += "<" + tag + " style=\"text-align:left\">" + aux_escape(cell) + "</" + tag + ">";
    }
    return out + "</tr>\n";
}

/// The names joined by commas.
std::string aux_joined(const std::vector<std::string> &names) {
    std::string out;
    for (const std::string &n : names) {
        out += (out.empty() ? "" : ", ") + n;
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //


// The records -------------------------------------------------------------------------------------

bool has_page(const std::string &name) {
    // 1. result: a class or a function with records
    return !name.empty() && (class_record(name) != nullptr || !records_of(name).empty());
}

std::vector<const DocRecord *> records_of(const std::string &name) {
    // 1. the first record of the name, by binary search
    const DocRecord *first = std::lower_bound(doc_records, doc_records + doc_record_count, name,
                                              [](const DocRecord &r, const std::string &n) {
                                                  return std::strcmp(r.name, n.c_str()) < 0;
                                              });
    // 2. result: the records of the name, in header order
    return aux_run_of(name, first);
}

std::vector<const DocRecord *> members_of(const std::string &parent) {
    // 1. the records whose class is `parent`
    std::vector<const DocRecord *> out;
    // 2. each record of the class, in order
    for (std::size_t k = 0; k < doc_record_count; ++k) {
        if (parent == doc_records[k].parent) {
            out.push_back(&doc_records[k]);
        }
    }
    // 3. result
    return out;
}

const DocRecord *class_record(const std::string &name) {
    // 1. the record of the name that is a class
    const std::vector<const DocRecord *> found = records_of(name);
    const auto it = std::find_if(found.begin(), found.end(), [](const DocRecord *r) {
        return std::strcmp(r->kind, "class") == 0;
    });
    // 2. result: none if the name is no class
    return it == found.end() ? nullptr : *it;
}

std::vector<std::string> modules() {
    // 1. the modules of the records, each once
    std::set<std::string> found;
    // 2. each module once
    for (std::size_t k = 0; k < doc_record_count; ++k) {
        found.insert(doc_records[k].module);
    }
    // 3. result
    return {found.begin(), found.end()};
}

std::string first_sentence(const std::string &text) {
    // 1. up to the first ". " or the end of the first paragraph
    const std::size_t paragraph = std::min(text.find("\n\n"), text.size());
    const std::size_t stop = text.find(". ");
    // 2. result
    return text.substr(0, stop < paragraph ? stop + 1 : paragraph);
}


// The names ---------------------------------------------------------------------------------------

std::vector<std::string> topics() {
    // 1. the pages that are no name of the library
    return {"register"};
}

Resolved resolve(const std::string &raw, const std::string &who) {
    // 1. a topic, the name, or the name without its leading namespaces, in any case of a class
    const std::string name = aux_dotted(raw);
    const std::vector<std::string> parts = aux_parts(name);
    const auto [kind, rest] = aux_known_any_case(parts);
    // 2. a known name is what it is; spelled another way (MATLAB, C++, a case), it says so
    if (!kind.empty()) {
        return {kind, rest, {}, aux_other_spelling(raw, name, rest) ? raw : ""};
    }
    // 3. a bare method name: one class that has it, or the list
    const std::vector<std::string> having =
        parts.size() == 1 ? aux_having(name) : std::vector<std::string>{};
    // 4. one class that has it, or several
    if (!having.empty()) {
        return having.size() == 1 ? Resolved{"function", having.front(), {}, ""}
                                  : Resolved{"several", name, having, ""};
    }
    // 5. else the closest topic, module or name
    refuse_name(who, raw, "name of the library", aux_all_names());
}


// The tables --------------------------------------------------------------------------------------

std::vector<std::string> groups_of(const Resolved &what) {
    // 1. a module has classes and functions, a class its members
    if (what.kind == "module") {
        return {"classes", "functions"};
    }
    // 2. result
    return {"constructors", "methods", "properties", "operators"};
}

std::vector<Choice> group_entries(const Resolved &what, const std::string &group) {
    // 1. a module: its classes or free functions; a class: its members of the group
    return what.kind == "module" ? aux_module_entries(what, group) : aux_class_entries(what, group);
}

std::vector<std::pair<const RegistryBase *, Owner>> registries_of(const std::string &name) {
    // 1. the registries, made if they are not yet
    load_registries();
    std::vector<std::pair<const RegistryBase *, Owner>> out;
    // 2. every one with an owner of this name
    for (const RegistryBase *registry : registries()) {
        for (const Owner &owner : registry->owners()) {
            if (owner.name() == name) {
                out.emplace_back(registry, owner);
            }
        }
    }
    // 3. result
    return out;
}

void load_registries() {
    // 1. the algorithms and the backends, the registries the library makes
    (void)dynamics::algorithm_registry();
    (void)backends();
}


// The text ----------------------------------------------------------------------------------------

std::size_t text_width(std::size_t width) {
    // 1. the width asked for
    if (width > 0) {
        return width;
    }
    // 2. else the terminal's, as the shell says it, else 100
    const char *columns = std::getenv("COLUMNS"); // NOLINT(concurrency-mt-unsafe): read once
    const long given = columns != nullptr ? std::strtol(columns, nullptr, 10) : 0;
    return given >= 40 ? static_cast<std::size_t>(given) : 100;
}

std::vector<std::string> wrap(const std::string &text, std::size_t width) {
    // 1. word by word: a word that does not fit starts a new line
    std::vector<std::string> lines{""};
    // 2. each word on the line, or on a new one
    for (const std::string &word : aux_parts_by(text, ' ')) {
        if (!lines.back().empty() && lines.back().size() + 1 + word.size() > width) {
            lines.emplace_back();
        }
        lines.back() += (lines.back().empty() ? "" : " ") + word;
    }
    // 3. result
    return lines;
}

std::string table(const std::vector<std::string> &header,
                  const std::vector<std::vector<std::string>> &rows, std::size_t width) {
    // 1. the header row and the rows, the columns fitted to the width
    std::vector<std::vector<std::string>> all{header};
    all.insert(all.end(), rows.begin(), rows.end());
    const std::vector<std::size_t> widths = aux_widths(all, width);
    // 2. each row with its cells wrapped in their columns
    std::string out;
    // 3. each row, its cells side by side
    for (const auto &row : all) {
        out += aux_row(row, widths);
    }
    // 4. result
    return out;
}

std::string html_table(const std::vector<std::string> &header,
                       const std::vector<std::vector<std::string>> &rows) {
    // 1. the header row
    std::string out = "<table>\n" + aux_html_row(header, "th");
    // 2. the rows
    for (const auto &row : rows) {
        out += aux_html_row(row, "td");
    }
    // 3. result
    return out + "</table>\n";
}


// The calls and errors ----------------------------------------------------------------------------

std::string help_name(Language language) {
    // 1. the function as the language writes it
    return language == Language::python ? "cora.help" : "cora::help";
}

std::string help_call(Language language, const std::string &args) {
    // 1. cora.help(...) or cora::help(...)
    return help_name(language) + "(" + args + ")";
}

std::string function_argument(Language language, const std::string &function) {
    // 1. the object in Python (cora.backend for a free function), the string in C++
    const bool member = function.find('.') != std::string::npos;
    // 2. Python: the object
    if (language == Language::python) {
        return member ? function : "cora." + function;
    }
    // 3. result: C++, the string
    return "\"" + function + "\"";
}

void refuse_name(const std::string &who, const std::string &name, const std::string &what,
                 const std::vector<std::string> &known) {
    // 1. the closest name, in double quotes: " (did you mean 'x'?)" becomes "; did you mean "x"?"
    std::string hint = did_you_mean(name, known);
    hint = hint.empty() ? "" : "; " + hint.substr(2, hint.size() - 3);
    std::replace(hint.begin(), hint.end(), '\'', '"');
    // 2. the list, unless it is long
    const std::string tail = known.size() <= 30 ? ". Use one of: " + aux_joined(known) : "";
    // 3. the error
    CORA_FAIL(Error::wrong_value, who + ": \"" + name + "\" is no " + what + hint + tail);
}

std::string version_text() {
    // 1. vYEAR.MAJOR.MINOR
    return version();
}

} // namespace cora::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
