// help_text - what the pages of help and the tables of choices share: records, names, tables
//
// The records of a name or of a class, the lookup of a name in the forms help accepts (namespaces
// dropped, a bare method name), the groups of a class or namespace, the registries of a function,
// the width of the terminal, wrapped text and tables with a header row, and the calls of help in
// the language asked from.
//
// See also: cora/global/help.h, src/global/help.cpp, src/global/choices.cpp

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB's help reads the comments of the files.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/help.h"
#include "cora/global/registry.h"
#include "cora/global/terminal.h"
#include "global/doc_index.h"

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace cora::detail {
// The records -------------------------------------------------------------------------------------

/// The records of a name, its overloads in header order; empty if it has none.
std::vector<const DocRecord *> records_of(const std::string &name);

/// The records whose class is `parent`.
std::vector<const DocRecord *> members_of(const std::string &parent);

/// The record of a class, null if the name is none.
const DocRecord *class_record(const std::string &name);

/// Whether help has a page of the name as it is written ("LinearSys.reach", "Zonotope").
bool has_page(const std::string &name);

/// The name of help's page of a call name of a message: the name itself, the operator of a word
/// ("Zonotope.mtimes" is "Zonotope.operator*"), a free function ("ContSet.plus" is "plus"), a
/// base's member, else the class of a member without a page; "" if help has none.
std::string documented_name(const std::string &call);

/// The classes that the overview of help lists for a module, and a group of dynamics if given.
std::vector<std::string> overview_classes(const std::string &module, const std::string &group);

/// The free functions of the settings that the overview of help lists.
std::vector<std::string> overview_settings();

/// The built-in algorithms that the overview of help lists (the structs of `alg`).
std::vector<std::string> overview_algorithms();

/// The modules that help knows: "sets", "dynamics", "dynamics.alg", ...
std::vector<std::string> modules();

/// The first sentence of a text.
std::string first_sentence(const std::string &text);


// The names ---------------------------------------------------------------------------------------

/// What a name given to help is.
struct Resolved {
    /// "topic", "module", "class", "function" (a method or a free function) or "several".
    std::string kind;
    /// The name in the dot form; for "several", the bare name.
    std::string name;
    /// For "several": the qualified names that have it.
    std::vector<std::string> candidates;
    /// The name as it was asked for, if it was spelled another way (zonotope/reduce,
    /// Zonotope::reduce); "" if it was the canonical one.
    std::string spelled;
};

/// The name in the forms help takes ("cora::sets::Zonotope", "cora.sets.Zonotope", "reduce",
/// "zonotope/reduce"); an unknown one raises with the closest name. `who` names the caller.
Resolved resolve(const std::string &raw, const std::string &who);

/// The name in CORA++ of a name written as in MATLAB's CORA ("params.R0", "simulateRandom"); any
/// other name as it is.
std::string library_spelling(const std::string &cora);

/// The text of a topic that is only text, "onnx"; "" for "register".
std::string topic_text(const std::string &topic);

/// The topics of help: "register", "onnx".
std::vector<std::string> topics();


// The tables --------------------------------------------------------------------------------------

/// The groups of a class (methods, constructors, properties, operators) or of a module (classes,
/// functions), in this order.
std::vector<std::string> groups_of(const Resolved &what);

/// The entries of a group.
std::vector<Choice> group_entries(const Resolved &what, const std::string &group);

/// The table of choices (help.h), its errors naming `who` ("cora.help", "cora::choices").
Choices choices_for(const std::string &name, const std::string &argument, const std::string &who);

/// The type of an option as the language spells it ("float" is double in C++).
std::string option_type(const std::string &type, Language language);

/// The default of an option as the language writes it; "required" if it must be given.
std::string option_default(const OptionInfo &option, Language language);

/// The call that chooses an entry of a table, in the language.
std::string choice_call(const Choice &choice, Language language);

/// The name of help in a language, "cora.help" or "cora::help", as its errors begin.
std::string help_name(Language language);

/// The registries that have an owner of the name, each with that owner.
std::vector<std::pair<const RegistryBase *, Owner>> registries_of(const std::string &name);

/// The registries of the library, made if they are not yet (the algorithms, the backends).
void load_registries();


/// The width of the text: `width` if it is not 0, else the terminal's ($COLUMNS, else 100).
std::size_t text_width(std::size_t width);

/// The text cut into lines of at most `width` characters at spaces.
std::vector<std::string> wrap(const std::string &text, std::size_t width);

/// A CORA table (table.h) of a title, a header row and the rows, the text columns wrapped to fit
/// `width`, the widest first; closed by `summary`, else a rule.
std::string table(const std::string &title, const std::vector<std::string> &header,
                  const std::vector<std::vector<std::string>> &rows, std::size_t width,
                  const std::string &summary = "");

/// The same table in HTML.
std::string html_table(const std::vector<std::string> &header,
                       const std::vector<std::vector<std::string>> &rows);

/// The call of help in the language: cora.help(...) or cora::help(...); `args` as written.
std::string help_call(Language language, const std::string &args);

/// The name of a function as an argument of help, the string "LinearSys.reach" in both languages,
/// so that a printed call of help runs as it is pasted.
std::string function_argument(const std::string &function);

/// The error of a name that is not among `known`: `who: "name" is no <what>; did you mean "x"?`
/// and the list.
[[noreturn]] void refuse_name(const std::string &who, const std::string &name,
                              const std::string &what, const std::vector<std::string> &known);

/// The version of the library, "v2027.0.0.dev1".
std::string version_text();

/// The style of the pages of help written on this thread while it lives (help_style.cpp); plain
/// with Unicode outside of one.
class HelpStyleScope {
  public:
    /// Writes the pages in `style` until the scope ends.
    explicit HelpStyleScope(const terminal::Style &style);
    /// The style before.
    ~HelpStyleScope();
    /// A scope is not copied.
    HelpStyleScope(const HelpStyleScope &) = delete;
    /// A scope is not assigned.
    HelpStyleScope &operator=(const HelpStyleScope &) = delete;

  private:
    terminal::Style previous_;
};

/// The style of the page being written.
const terminal::Style &help_style();

/// The text in a look of the page's style: Role::code, Role::bold or Role::muted.
std::string help_paint(const std::string &text, terminal::Role role);

/// A line of Syntax in Python: `Zonotope Z(c, G);` is `Z = Zonotope(c, G)`.
std::string python_syntax(const std::string &line);

/// A documentation block in the looks of its marks (DocRecord::marks), its calls of Syntax in
/// the language.
std::string styled_block(const std::string &block, const std::string &marks, Language language);

} // namespace cora::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
