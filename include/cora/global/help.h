// help - what the library has, and what can be chosen for an argument, read at run time
//
// choices returns, help prints; both read the same tables. choices("LinearSys.reach", "alg") lists
// the methods registered for an argument at the time of the call (registry.h) with their
// descriptions, options and sources; choices("Zonotope", "methods") a group of a class (methods,
// constructors, properties, operators) or namespace (classes, functions). help() prints an
// overview, help("register") the page on one's own methods, help("Zonotope") a class,
// help("Zonotope.reduce") the documentation block of the function's file and the choices of its
// arguments, help(name, argument) one table, help(name, argument, entry) one entry. help_json
// returns the same page as data (help_json.cpp), for programs and AI assistants. Names are
// written with dots; namespaces ("cora::sets::Zonotope") are accepted and ignored, and an unknown
// name raises Error::wrong_value with the closest one. The texts are the comments of the headers
// and the blocks of the source files, compiled into the library (scripts/gen_docs.cpp, in the
// build).
//
// Syntax:
//           help();
//           help(name);
//           help(name, argument);
//           help(name, argument, entry);
//           text = help_text(name, argument, entry, language, width);
//           page = help_json(name, argument, entry, language);
//           result = proofs(status, cls, guarantee);
//           list = choices(name, argument);
//           list = choices(name);
//           entry = list.at(entry_name);
//           std::cout << list << entry;
//           sentence = first_sentence_of(qualified);
//           names = help_names();
//
// Inputs:
//           name - a class, function, method, namespace or topic, "LinearSys.reach"
//           argument - an argument with choices ("alg") or a group ("methods"); optional
//           entry - one entry of that table; optional
//           language - the language of the call forms:
//             Language::cpp (default)     C++
//             Language::python            Python
//           width - the columns of the text; optional, default: 0, the terminal's
//           qualified - a name of the headers, "Standard" or "Zonotope::reduce"
//
// Outputs:
//           text - what help prints
//           page - the same page as JSON: kind, name, summary, syntax, inputs, outputs, guarantee,
//             proof, choices, examples, the CORA counterpart, ...
//           result - the operations by their proof status (proofs.cpp)
//           list - the entries of the table
//           entry - one of them
//           sentence - the first sentence of the comment of the declaration, "" if there is none
//           names - every name that help takes, in the dot form
//
// See also: registry.h, dynamics/dynamics/algorithms/register_algorithm.h

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       09-December-2026
// Last update:   21-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB's help reads the comments of the files.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/message.h"
#include "cora/global/registry.h"

#include <cstddef>
#include <ostream>
#include <string>
#include <vector>

namespace cora {

/// The entries of one table: the choices of an argument, or a group of a class or namespace.
class Choices {
  public:
    /// The table `argument` of `function`; `group` says whether it is a group of the help.
    Choices(std::string function, std::string argument, std::vector<Choice> entries, bool group);

    /// The function or class, "LinearSys.reach".
    const std::string &function() const { return function_; }

    /// The argument ("alg") or the group ("methods").
    const std::string &argument() const { return argument_; }

    /// Whether the table is a group of a class or namespace, not the choices of an argument.
    bool group() const { return group_; }

    /// The entries, in the order of registration.
    const std::vector<Choice> &entries() const { return entries_; }

    /// The number of entries.
    std::size_t size() const { return entries_.size(); }

    /// The first entry.
    std::vector<Choice>::const_iterator begin() const { return entries_.begin(); }

    /// After the last entry.
    std::vector<Choice>::const_iterator end() const { return entries_.end(); }

    /// The entry of a name; an unknown one raises Error::wrong_value with the closest name.
    const Choice &at(const std::string &name) const;

    /// The table as text: a header, the rows wrapped to `width` columns, a line on how to see one.
    std::string text(Language language = Language::cpp, std::size_t width = 0) const;

    /// The table as an HTML table, for notebooks.
    std::string html(Language language = Language::cpp) const;

  private:
    /// The function or class.
    std::string function_;
    /// The argument or group.
    std::string argument_;
    /// The entries.
    std::vector<Choice> entries_;
    /// Whether it is a group.
    bool group_;
};

/// Prints the table, with the C++ call forms.
std::ostream &operator<<(std::ostream &out, const Choices &choices);

/// Prints one entry in detail, with the C++ call forms.
std::ostream &operator<<(std::ostream &out, const Choice &choice);

/// One entry in detail: its description, where it was registered, its options and how to call it.
std::string choice_text(const Choice &choice, Language language = Language::cpp,
                        std::size_t width = 0);

/// The entries of the argument `argument` of a function, or of a group of a class or namespace;
/// without an argument, the one argument of a function that has only one.
Choices choices(const std::string &name, const std::string &argument = "");

/// Every argument with choices of every function, one table each.
std::vector<Choices> all_choices();

/// What help prints (see the description of the file).
std::string help_text(const std::string &name = "", const std::string &argument = "",
                      const std::string &entry = "", Language language = Language::cpp,
                      std::size_t width = 0);

/// The page of help as data (see help_json.cpp): its parts, the choices of its arguments, the
/// guarantee of its result and the call of help that shows it, its calls in `language`.
Json help_json(const std::string &name = "", const std::string &argument = "",
               const std::string &entry = "", Language language = Language::cpp);

/// The operations of help by their proof status ("proven", "conditional", "unproven", "none"), of
/// one class or all, with one guarantee ("outer", "exact", "inner") or any (see proofs.cpp).
Json proofs(const std::string &status = "", const std::string &cls = "",
            const std::string &guarantee = "");

/// Prints help_text with the C++ call forms, to fit the terminal.
void help(const std::string &name = "", const std::string &argument = "",
          const std::string &entry = "");

/// The first sentence of the comment of a declaration ("Standard", "Zonotope::reduce"); "" if
/// there is none.
std::string first_sentence_of(const std::string &qualified);

/// Every name that help takes, in the dot form: classes, Class.method and free functions.
std::vector<std::string> help_names();

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
