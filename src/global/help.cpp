// help - the pages of help: the overview, a topic, a namespace, a class, a function, a table
//
// help() is the overview: the classes of each namespace by name (dynamics split into continuous,
// discrete time, hybrid, controlled and the algorithms), the settings, what can be registered, and
// a few calls to go on. help("register") explains every registry: what it holds, for which
// functions, how Python and C++ register an entry, and how to list and replace them. A namespace
// lists its classes with their constructors; a class shows its description and its groups; a
// function shows the documentation block of its file as written (Python drops the ";" that ends a
// line of its Syntax) or, without a file, the comments of its overloads, then the tables of its
// arguments with choices. A bare method name of several classes lists them. Every text fits the
// width; the calls are those of the language asked from.
//
// Syntax:
//           help();
//           help(name);
//           help(name, argument);
//           help(name, argument, entry);
//           text = help_text(name, argument, entry, language, width);
//
// Inputs:
//           name - any string: a class, function, method, namespace or topic; optional, default ""
//                  (the overview)
//           argument - any string: an argument with choices or a group; optional, default ""
//           entry - any string: one entry of that table; optional, default ""
//           language - the language of the call forms
//           width - the columns of the text, 0 for the terminal's
//
// Outputs:
//           text - the page
//
// See also: cora/global/help.h, choices.cpp, help_text.h

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       09-December-2026
// Last update:   21-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB's help reads the comments of the files.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/help.h"
#include "cora/global/error.h"
#include "cora/global/json.h"
#include "cora/global/message.h"
#include "cora/global/registry.h"
#include "cora/global/terminal.h"
#include "global/doc_index.h"
#include "global/help_text.h"
#include "global/proof_of.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The overview ------------------------------------------------------------------------------------

/// The names joined by commas and wrapped, each line indented by two spaces.
std::string aux_names_block(const std::vector<std::string> &names, std::size_t width) {
    std::string joined;
    for (const std::string &n : names) {
        joined += (joined.empty() ? "" : ", ") + n;
    }
    std::string out;
    for (const std::string &line : detail::wrap(joined, width - 2)) {
        out += "  " + line + "\n";
    }
    return out;
}

/// Whether a class has a documented constructor.
bool aux_has_constructor(const std::string &cls) {
    for (const detail::DocRecord *r : detail::members_of(cls)) {
        if (std::strcmp(r->kind, "constructor") == 0) {
            return true;
        }
    }
    return false;
}

/// The public classes of a module, of a group of dynamics if given: those the package binds, not
/// nested in another class.
std::vector<std::string> aux_classes(const std::string &module, const std::string &group) {
    std::vector<std::string> out;
    for (std::size_t k = 0; k < detail::doc_record_count; ++k) {
        const detail::DocRecord &r = detail::doc_records[k];
        const bool fits = module == r.module && std::strcmp(r.kind, "class") == 0 && r.bound &&
                          (group.empty() || group == r.group) &&
                          std::strchr(r.name, '.') == nullptr;
        // of dynamics, the systems: the classes one constructs, not the results of operations
        const bool system = module != "dynamics" || aux_has_constructor(r.name);
        if (fits && system && (out.empty() || out.back() != r.name)) {
            out.emplace_back(r.name);
        }
    }
    return out;
}

/// The settings: the free functions that the package binds from the headers of the settings,
/// threads, tolerances, version, backends (tensor.h; not its table of operations) and the linear
/// program check (linprog.h).
std::vector<std::string> aux_settings() {
    static const std::set<std::string> headers = {"settings", "threads", "tolerance",
                                                  "version",  "tensor",  "linprog"};
    std::vector<std::string> out;
    for (std::size_t k = 0; k < detail::doc_record_count; ++k) {
        const detail::DocRecord &r = detail::doc_records[k];
        const bool fits = std::strcmp(r.kind, "function") == 0 &&
                          std::strcmp(r.module, "cora") == 0 && r.bound &&
                          headers.count(r.group) != 0 && std::strcmp(r.name, "tensor_ops") != 0;
        if (fits && (out.empty() || out.back() != r.name)) {
            out.emplace_back(r.name);
        }
    }
    return out;
}

/// The algorithms: the structs of the built-in entries of the registry of the algorithms.
std::vector<std::string> aux_algorithms() {
    std::set<std::string> found;
    for (const RegistryBase *registry : registries()) {
        for (const Owner &owner : registry->owners()) {
            for (const Choice &c :
                 registry->argument() == "alg" ? registry->list(owner) : std::vector<Choice>{}) {
                const std::size_t colon = c.call.rfind("::");
                if (c.built_in && !c.call.empty()) {
                    found.insert(colon == std::string::npos ? c.call : c.call.substr(colon + 2));
                }
            }
        }
    }
    return {found.begin(), found.end()};
}

/// Whether the registry is the table of an operation's methods (cora/global/methods.h).
bool aux_is_method_table(const RegistryBase &registry) { return registry.noun() == "method"; }

/// The overview: the namespaces by name, the settings, what can be registered, how to go on.
std::string aux_overview(Language language, std::size_t width) {
    const bool py = language == Language::python;
    const std::string ns = py ? "cora." : "cora::";
    std::string out = "CORA++ " + detail::version_text() + ": what there is\n\n";
    // the namespaces, dynamics by its groups
    out += "Sets (" + ns + "sets)\n" + aux_names_block(aux_classes("sets", ""), width);
    out += "\nDynamics (" + ns + "dynamics)\n";
    for (const char *group : {"continuous", "discrete time", "hybrid", "controlled"}) {
        out += " " + std::string(group) + ":\n" +
               aux_names_block(aux_classes("dynamics", group), width);
    }
    detail::load_registries();
    out += " algorithms (" + ns + (py ? "dynamics.alg" : "dynamics::alg") + "):\n" +
           aux_names_block(aux_algorithms(), width);
    out += "\nNeural networks (" + ns + "nn)\n" + aux_names_block(aux_classes("nn", ""), width);
    out += "\nSpecifications (" + ns + "specification)\n" +
           aux_names_block(aux_classes("specification", ""), width);
    out += "\nSettings (" + ns.substr(0, ns.size() - (py ? 1 : 2)) + ")\n" +
           aux_names_block(aux_settings(), width);
    // what can be registered
    out +=
        "\nCan be registered (own methods; " + detail::help_call(language, "\"register\"") + ")\n";
    std::size_t tables = 0;
    for (const RegistryBase *registry : registries()) {
        std::set<std::string> functions;
        for (const Owner &owner : registry->owners()) {
            functions.insert(owner.name());
        }
        if (aux_is_method_table(*registry)) {
            tables += functions.size();
            continue;
        }
        const std::string line = registry->argument() + ": " + registry->doc().what + " (" +
                                 std::to_string(functions.size()) +
                                 (functions.size() == 1 ? " function)" : " functions)");
        out += aux_names_block({line}, width);
    }
    out += aux_names_block({"method: a method of an operation, as Zonotope.reduce (" +
                            std::to_string(tables) + " functions)"},
                           width);
    // what "proven" means, once, and how to list the proofs
    out += "\nProofs (CORALean " + detail::proof_commit().substr(0, 9) + "; " +
           (py ? "cora.proofs" : "cora::proofs") + "(\"proven\"))\n";
    for (const std::string &line : detail::wrap(detail::proof_definition(), width - 2)) {
        out += "  " + line + "\n";
    }
    // how to go on
    out += "\nNext:\n";
    for (const std::string &args : {std::string("\"Zonotope\""), std::string("\"sets\""),
                                    detail::function_argument("LinearSys.reach"),
                                    detail::function_argument("LinearSys.reach") + ", \"alg\""}) {
        out += "  " + detail::help_call(language, args) + "\n";
    }
    return out;
}


// The topic and the namespaces --------------------------------------------------------------------

/// The part of the page "register" on the methods of operations: one example, then a line for each
/// operation, whose own page has its example.
std::string aux_method_tables_block(Language language, std::size_t width) {
    const bool py = language == Language::python;
    std::map<std::string, std::string> lines;
    std::string example;
    for (const RegistryBase *registry : registries()) {
        for (const Owner &owner :
             aux_is_method_table(*registry) ? registry->owners() : std::vector<Owner>{}) {
            const std::string argument =
                registry->argument() == "method" ? "" : " (" + registry->argument() + ")";
            lines[owner.name() + argument] = registry->doc().what;
            if (owner.name() == "Zonotope.reduce") {
                example = py ? registry->doc().python : registry->doc().cpp;
            }
        }
    }
    // the example, the operations by name, and where to go on
    std::string out =
        "method: a method of an operation, chosen by its name\n\n" + example + "\n\n  for:\n";
    for (const auto &[operation, what] : lines) {
        for (const std::string &part : detail::wrap(operation + ": " + what, width - 4)) {
            out += "    " + part + "\n";
        }
    }
    return out + "\n  an example for each: " + detail::help_call(language, "\"Zonotope.unite\"") +
           "\n  replace one: register it again with " + (py ? "replace=True" : "replace = true") +
           "; a built-in one is never replaced\n";
}

/// The page "register": every registry, how to register, list and replace an entry.
std::string aux_register_page(Language language, std::size_t width) {
    detail::load_registries();
    const bool py = language == Language::python;
    std::string out = "Own methods: what can be registered\n\n";
    for (const std::string &line : detail::wrap(
             "Registering gives an own method a name, so that it is chosen by its name and "
             "listed by choices and help. It is only for names: an own algorithm runs "
             "without it, passed as it is.",
             width)) {
        out += line + "\n";
    }
    out += "\n" + aux_method_tables_block(language, width);
    for (const RegistryBase *registry : registries()) {
        if (aux_is_method_table(*registry)) {
            continue;
        }
        // what it holds, and for which functions
        std::set<std::string> functions;
        for (const Owner &owner : registry->owners()) {
            functions.insert(owner.name());
        }
        std::vector<std::string> names(functions.begin(), functions.end());
        const std::string example =
            functions.count("LinearSys.reach") != 0 ? "LinearSys.reach" : names.front();
        const RegistryDoc &doc = registry->doc();
        out += "\n" + registry->argument() + ": " + doc.what + "\n  for:\n" +
               aux_names_block(names, width);
        // how to register one, list them and replace one
        out += "\n" + (py ? doc.python : doc.cpp) +
               "\n\n  list them:   " + (py ? "cora.choices(" : "cora::choices(") +
               detail::function_argument(example) + ", \"" + registry->argument() +
               "\")\n  replace one: register it again with " +
               (py ? "replace=True" : "replace = true") + "; a built-in one is never replaced\n";
    }
    // the extensions that need no name
    return out + "\nwithout a name:\n" +
           (py ? "  a set class: derive from cora.sets.ContSet, cora.sets.register_binary for "
                 "pairs "
                 "(docs/adding_a_set.md)\n"
                 "  a solver of linear programs: with cora.linprog_solver(solve): "
                 "(docs/linear_programs.md)\n"
                 "  the reduction inside reach: with cora.reduction(method): "
                 "(docs/own_methods.md)\n"
                 "  a strategy of the network verifier: cora.register(NeuralNetwork.verify, "
                 "name, option)\n"
                 "  (docs/nn_verification.md)\n"
               : "  a set class: derive from cora::sets::ContSet, register_binary for pairs\n"
                 "  a solver of linear programs: LinProgSolverScope (docs/linear_programs.md)\n"
                 "  the reduction inside reach: ReductionScope (docs/own_methods.md)\n"
                 "  a strategy of the network verifier: cora::nn::register_attack and the like\n");
}

/// A namespace: each public class with its description and those of its constructors.
std::string aux_module_page(const detail::Resolved &what, Language language, std::size_t width) {
    std::string out = what.name + ": classes\n";
    for (const std::string &cls : aux_classes(what.name, "")) {
        out += "\n";
        for (const std::string &line : detail::wrap(
                 cls + " - " + detail::first_sentence(detail::class_record(cls)->comment), width)) {
            out += line + "\n";
        }
        for (const Choice &k : detail::group_entries({"class", cls, {}, ""}, "constructors")) {
            for (const std::string &line : detail::wrap(k.name + ": " + k.description, width - 4)) {
                out += "    " + line + "\n";
            }
        }
    }
    return out + "\n" + detail::help_call(language, "\"<class>\"") +
           " for the full page of a class.\n";
}


// The classes and functions -----------------------------------------------------------------------

/// A class: its description, then each group that has members.
std::string aux_class_page(const detail::Resolved &what, Language language, std::size_t width) {
    std::string out;
    for (const std::string &line :
         detail::wrap(what.name + " - " + detail::class_record(what.name)->comment, width)) {
        out += line + "\n";
    }
    for (const std::string &group : detail::groups_of(what)) {
        const Choices table = detail::choices_for(what.name, group, detail::help_name(language));
        if (table.size() > 0) {
            out += "\n" + table.text(language, width);
        }
    }
    return out;
}

/// A function: the block of its file, or the comments of its overloads; then the tables of its
/// arguments with choices.
std::string aux_function_page(const std::string &name, Language language, std::size_t width) {
    std::string out;
    const detail::DocRecord *with_block = nullptr;
    const std::vector<const detail::DocRecord *> records = detail::records_of(name);
    for (const detail::DocRecord *r : records) {
        with_block = with_block == nullptr && r->block[0] != '\0' ? r : with_block;
    }
    if (with_block != nullptr) {
        out += detail::styled_block(with_block->block, with_block->marks, language) + "\n";
    } else {
        out += detail::help_paint(name, terminal::Role::code) + "\n";
        for (const detail::DocRecord *r : records) {
            out += "\n" +
                   detail::help_paint(name + std::string(r->signature), terminal::Role::code) +
                   "\n";
            for (const std::string &line : detail::wrap(r->comment, width - 4)) {
                out += "    " + line + "\n";
            }
        }
    }
    // whether it is proven, in one line (wrapped)
    out += "\n";
    for (const std::string &line :
         detail::wrap(detail::proof_line(detail::proof_of(name, false)), width)) {
        out += line + "\n";
    }
    for (const auto &[registry, owner] : detail::registries_of(name)) {
        out += "\n" + detail::choices_for(name, registry->argument(), detail::help_name(language))
                          .text(language, width);
        if (aux_is_method_table(*registry)) {
            out += "\nAn own method (" + detail::help_call(language, "\"register\"") + "):\n\n" +
                   (language == Language::python ? registry->doc().python : registry->doc().cpp) +
                   "\n";
        }
    }
    return out;
}

/// A bare method name that several classes have: the list.
std::string aux_several_page(const detail::Resolved &what, Language language) {
    std::string out = "\"" + what.name + "\" is a method of several classes:\n";
    for (const std::string &c : what.candidates) {
        out += "  " + c + "\n";
    }
    return out + "Use one of them, e.g. " +
           detail::help_call(language, "\"" + what.candidates.front() + "\"") + ".\n";
}

/// "(MATLAB: zonotope/reduce; CORA++: Zonotope.reduce)\n" for a name spelled another way, else "".
std::string aux_spelling_line(const detail::Resolved &what) {
    if (what.spelled.empty() || (what.kind != "class" && what.kind != "function")) {
        return "";
    }
    // a CORA name as it was asked for, else the class in MATLAB's case
    if (what.spelled.find("::") == std::string::npos &&
        detail::library_spelling(what.spelled) != what.spelled) {
        return "(MATLAB: " + what.spelled + "; CORA++: " + what.name + ")\n";
    }
    std::string matlab = what.name;
    std::replace(matlab.begin(), matlab.end(), '.', '/');
    matlab[0] = static_cast<char>(std::tolower(static_cast<unsigned char>(matlab[0])));
    return "(MATLAB: " + matlab + "; CORA++: " + what.name + ")\n";
}

/// The page of a resolved name: a topic, namespace, class, bare method name or function.
std::string aux_page_of(const detail::Resolved &what, Language language, std::size_t width) {
    if (what.kind == "topic") {
        const std::string text = detail::topic_text(what.name);
        return text.empty() ? aux_register_page(language, width) : text;
    }
    if (what.kind == "module") {
        return aux_module_page(what, language, width);
    }
    if (what.kind == "class") {
        return aux_class_page(what, language, width);
    }
    if (what.kind == "several") {
        return aux_several_page(what, language);
    }
    if (what.kind == "function") {
        return aux_function_page(what.name, language, width);
    }
    CORA_FAIL(Error::wrong_value,
              detail::help_name(language) + ": \"" + what.name + "\" has no page");
}

/// The page, under the line that names the other spellings if the name was spelled another way.
std::string aux_page(const detail::Resolved &what, Language language, std::size_t width) {
    return aux_spelling_line(what) + aux_page_of(what, language, width);
}


// The tables --------------------------------------------------------------------------------------

/// A table of an argument or group, or one entry of it.
std::string aux_table_page(const std::string &name, const std::string &argument,
                           const std::string &entry, Language language, std::size_t width) {
    const Choices table = detail::choices_for(name, argument, detail::help_name(language));
    std::string out =
        entry.empty() ? table.text(language, width) : choice_text(table.at(entry), language, width);
    // the proofs of the algorithms: of all with the operation's line, or of the one entry
    if (table.argument() == "alg" && !table.group()) {
        const Json proof = entry.empty() ? detail::proof_of(table.function(), false)
                                         : detail::algorithm_proof(table.function(), entry,
                                                                   table.at(entry).built_in);
        for (const std::string &line : detail::wrap(detail::proof_line(proof), width)) {
            out += line + "\n";
        }
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

namespace detail {

std::vector<std::string> overview_classes(const std::string &module, const std::string &group) {
    // 1. result: the classes that the overview lists for the module and group
    return aux_classes(module, group);
}

std::vector<std::string> overview_settings() {
    // 1. result: the free functions of the settings that the overview lists
    return aux_settings();
}

std::vector<std::string> overview_algorithms() {
    // 1. result: the built-in algorithms that the overview lists
    detail::load_registries();
    return aux_algorithms();
}

} // namespace detail

std::string help_text(const std::string &name, const std::string &argument,
                      const std::string &entry, Language language, std::size_t width) {
    // 1. the width of the page; without a name, the overview
    const std::size_t columns = detail::text_width(width);
    // 2. without a name: the overview
    if (name.empty()) {
        return aux_overview(language, columns);
    }
    // 3. a table, or one entry of it
    if (!argument.empty()) {
        return aux_table_page(name, argument, entry, language, columns);
    }
    // 4. result: the page of what the name is (an unknown name raises in resolve)
    return aux_page(detail::resolve(name, detail::help_name(language)), language, columns);
}

void help(const std::string &name, const std::string &argument, const std::string &entry) {
    // 1. the page with the C++ calls, in the looks the terminal shows
    const detail::HelpStyleScope scope(terminal::style(terminal::Stream::out));
    const std::string text = help_text(name, argument, entry, Language::cpp);
    // 2. printed
    terminal::write(terminal::Stream::out, text);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
