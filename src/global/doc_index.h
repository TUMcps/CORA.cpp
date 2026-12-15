// doc_index - the records of help: every documented declaration of the headers, with its texts
//
// scripts/gen_docs.cpp writes the records into doc_records.cpp of the build directory, sorted by
// name and then in the order of the headers (the overloads of a name stay together). A record is a
// class, a constructor, a method, a property (a public data member), an operator or a free
// function; the comment is the one of its declaration, the block the documentation block of its
// source file as written ("" if it has no file of its own); the header and the lines that declare
// it and the source files that implement it serve the MCP tool source.
//
// See also: scripts/gen_docs.cpp, cora/global/help.h, src/global/help_text.cpp

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   15-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB's help reads the comments of the files.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <cstddef>

namespace cora::detail {

/// One documented declaration of the headers.
struct DocRecord {
    /// The name in the dot form: "Zonotope", "Zonotope.reduce", "plot".
    const char *name;
    /// The class it belongs to, "Zonotope"; "" for a class or a free function.
    const char *parent;
    /// "class", "constructor", "method", "property", "operator" or "function".
    const char *kind;
    /// The module: "sets", "dynamics", "dynamics.alg", "nn", "specification", "cora", ...
    const char *module;
    /// The group of a class of dynamics in the overview ("continuous", "discrete time", ...).
    const char *group;
    /// The base classes of a class, separated by commas.
    const char *bases;
    /// The comment of the declaration.
    const char *comment;
    /// The documentation block of the source file, as written; "" if there is none.
    const char *block;
    /// The looks of the block's parts, one line per line of it: "k10-40,b0-7,d22-60", code, bold
    /// and muted spans (written by scripts/gen_docs.cpp from the layout of the docstrings).
    const char *marks;
    /// The parameter types of a function, "(Zonotope, int)"; "" for a class or property.
    const char *signature;
    /// The parts of the block as JSON (summary, description, syntax, inputs, outputs, guarantee,
    /// see_also, references, cora, cora_only, coralean, examples_cpp, examples_python), written by
    /// scripts/gen_docs.cpp; "" for an overload whose first record has them.
    const char *json;
    /// The header that declares it, below include/: "cora/sets/zonotope/zonotope.h".
    const char *header;
    /// The source files that implement it, from the repository, one per line:
    /// "src/sets/zonotope/reduce.cpp"; "" for a class, a property or one defined in its header.
    const char *sources;
    /// The first line of its declaration in the header, its comment included.
    int first;
    /// The last line of its declaration, the body of an inline function included.
    int last;
    /// Whether the Python package binds it: the public names that the overview lists.
    bool bound;
};

/// The records, sorted by name.
extern const DocRecord doc_records[];

/// The number of records.
extern const std::size_t doc_record_count;

} // namespace cora::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
