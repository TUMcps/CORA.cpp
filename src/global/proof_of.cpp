// proof_of - which operations are proven, from the certificates compiled into the library
//
// The table proof_table.def (scripts/coverage/coverage.py writes it) is read into maps at the first
// call. The rows of an operation are those of its source file of the same name, the rows of its
// name in its other source files, and those of its built-in algorithms. Its variants are those
// algorithms and the values of its arguments `method` and `type`, each with a status of its own. A
// row without a certificate test has the status "none", a row that certificates-decisions.json
// excludes is "unproven" with that reason. A private helper of CORA without a test does not weaken
// the other rows of an operation; it does count for an algorithm, whose body it often is.
//
// Syntax:
//           proof = proof_of(function, full);
//           proof = algorithm_proof(function, name, built_in);
//           line = proof_line(proof);
//
// Inputs:
//           function - any string: a name of the help, "LinearSys.reach"
//           full - whether each row lists its oracle operations
//           name - any string: a registered algorithm of the function
//           built_in - whether the library registered it
//           proof - a value of proof_of or algorithm_proof
//
// Outputs:
//           proof - {status, reason, theorems, coralean_commit, rows, variants}
//           line - "Proof: ..."
//
// See also: proof_of.h, proofs.cpp, scripts/coverage/proof_table.py

// Authors:       Claude Sonnet 5.6
// Written:       21-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no proofs.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/proof_of.h"
#include "cora/global/json.h"
#include "global/doc_index.h"
#include "global/help_text.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace cora::detail {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The table ---------------------------------------------------------------------------------------

/// The statuses, the weakest first.
enum class Proof { unproven, conditional, none, proven };

/// Their names.
const char *const proof_names[] = {"unproven", "conditional", "none", "proven"};

/// An oracle operation: its status, the reason or condition, its theorems.
struct Operation {
    /// Its status.
    Proof status = Proof::none;
    /// Why it is not proven, or that there is nothing to prove.
    std::string reason;
    /// The CORALean theorems.
    std::vector<std::string> theorems;
};

/// A row of the coverage table: why it is excluded, its oracle operations.
struct Row {
    /// Why the row is not certified whatever its operations say, else empty.
    std::string excluded;
    /// The names of its operations.
    std::vector<std::string> operations;
    /// The argument values that its certifying tests pass.
    std::vector<std::string> values;
};

/// The tables of proof_table.def.
struct Table {
    /// The CORALean commit.
    std::string commit;
    /// The oracle operations by name.
    std::map<std::string, Operation> operations;
    /// The rows with a certificate test by key.
    std::map<std::string, Row> rows;
    /// The rows that the tags of a file name.
    std::map<std::string, std::vector<std::string>> files;
    /// The rows of the built-in algorithms by function and name.
    std::map<std::pair<std::string, std::string>, std::vector<std::string>> algorithms;
};

/// The pieces of a text between the separators, the empty ones dropped.
std::vector<std::string> aux_pieces(const std::string &text, char separator) {
    std::vector<std::string> out;
    std::istringstream in(text);
    for (std::string piece; std::getline(in, piece, separator);) {
        if (!piece.empty()) {
            out.push_back(piece);
        }
    }
    return out;
}

/// The table, read at the first call.
const Table &aux_table() {
    static const Table table = [] {
        Table t;
        const Proof proven = Proof::proven, conditional = Proof::conditional,
                    unproven = Proof::unproven;
#define PROOF_COMMIT(hash) t.commit = hash;
#define PROOF_OP(name, status, reason, theorems)                                                   \
    t.operations[name] = {status, reason, aux_pieces(theorems, ';')};
#define PROOF_ROW(key, excluded, operations, values)                                               \
    t.rows[key] = {excluded, aux_pieces(operations, ' '), aux_pieces(values, ' ')};
#define PROOF_FILE(file, rows) t.files[file] = aux_pieces(rows, ' ');
#define PROOF_ALGORITHM(function, name, rows)                                                      \
    t.algorithms[{function, name}] = aux_pieces(rows, ' ');
#include "global/proof_table.def"
#undef PROOF_COMMIT
#undef PROOF_OP
#undef PROOF_ROW
#undef PROOF_FILE
#undef PROOF_ALGORITHM
        return t;
    }();
    return table;
}


// The values --------------------------------------------------------------------------------------

/// The name of a status.
std::string aux_name(Proof status) { return proof_names[static_cast<int>(status)]; }

/// The status of a name.
Proof aux_value(const std::string &name) {
    for (const Proof status : {Proof::unproven, Proof::conditional, Proof::none}) {
        if (name == aux_name(status)) {
            return status;
        }
    }
    return Proof::proven;
}

/// The strings as a JSON array.
Json aux_array(const std::set<std::string> &items) {
    Json out = Json::array();
    for (const std::string &item : items) {
        out.push(item);
    }
    return out;
}

/// null for an empty reason.
Json aux_reason(const std::string &reason) { return reason.empty() ? Json() : Json(reason); }

/// A row judged: its status, reason, theorems and, if asked, its operations.
struct Judged {
    /// Its key.
    std::string key;
    /// The weakest status of its operations.
    Proof status = Proof::none;
    /// The reason of the first operation of that status.
    std::string reason;
    /// The theorems of its proven operations.
    std::set<std::string> theorems;
    /// Its oracle operations as data.
    Json operations = Json::array();
};

/// The row of a key, judged by its operations.
Judged aux_row(const std::string &key) {
    const Table &table = aux_table();
    Judged out;
    out.key = key;
    const auto row = table.rows.find(key);
    if (row == table.rows.end()) {
        out.reason = "no bit-exact test against CORALean";
        return out;
    }
    out.status = Proof::proven;
    bool computes = false;
    std::string nothing;
    // the weakest operation decides; one with nothing to prove says so
    for (const std::string &name : row->second.operations) {
        const Operation &op = table.operations.at(name);
        const bool trivial = op.status == Proof::proven && !op.reason.empty();
        computes = computes || !trivial;
        nothing = trivial && nothing.empty() ? name + ": " + op.reason : nothing;
        if (op.status < out.status) {
            out.status = op.status;
            out.reason = name + ": " + op.reason;
        }
        out.theorems.insert(op.theorems.begin(), op.theorems.end());
        out.operations.push(
            Json::object()
                .set("operation", name)
                .set("status", aux_name(op.status))
                .set("reason", aux_reason(op.reason))
                .set("theorems", aux_array({op.theorems.begin(), op.theorems.end()})));
    }
    // a row that the decisions exclude is unproven whatever its operations say
    if (!row->second.excluded.empty()) {
        out.status = Proof::unproven;
        out.reason = row->second.excluded;
    } else if (out.status == Proof::proven && !computes) {
        out.reason = nothing;
    }
    return out;
}

/// Whether a row is a private function of CORA without a certificate test of its own: a part of
/// the operation that the tests of its other rows run through.
bool aux_helper(const Judged &row) {
    return row.status == Proof::none && row.key.find("/priv_") != std::string::npos;
}

/// The status, reason, theorems and commit of some rows together, and the rows themselves; with
/// `helpers` false, the private helpers without a test do not weaken the status of the others.
Json aux_together(const std::vector<Judged> &rows, bool full, bool helpers) {
    Proof status = Proof::proven;
    std::size_t proven = 0, counted = 0;
    for (const Judged &row : rows) {
        if (helpers || !aux_helper(row)) {
            status = std::min(status, row.status);
            proven += row.status == Proof::proven ? 1 : 0;
            ++counted;
        }
    }
    status = counted == 0 ? Proof::none : status;
    std::string reason = rows.empty() ? "no certificate: no CORA row of this operation" : "";
    std::set<std::string> theorems;
    Json listed = Json::array();
    for (const Judged &row : rows) {
        // the reason: how many rows are proven and why the first of the weakest is not
        if (reason.empty() && row.status == status && status != Proof::proven &&
            (helpers || !aux_helper(row))) {
            reason = std::to_string(proven) + " of " + std::to_string(counted) + " rows proven; " +
                     row.key + ": " + row.reason;
        } else if (reason.empty() && status == Proof::proven && counted == 1) {
            reason = row.reason;
        }
        if (row.status == Proof::proven) {
            theorems.insert(row.theorems.begin(), row.theorems.end());
        }
        Json entry = Json::object().set("row", row.key).set("status", aux_name(row.status));
        if (full) {
            entry.set("reason", aux_reason(row.reason)).set("operations", row.operations);
        }
        listed.push(entry);
    }
    return Json::object()
        .set("status", aux_name(status))
        .set("reason", aux_reason(reason))
        .set("theorems", aux_array(theorems))
        .set("coralean_commit", aux_table().commit)
        .set("rows", listed);
}

/// The judged rows of the keys, in their order.
std::vector<Judged> aux_rows(const std::set<std::string> &keys) {
    std::vector<Judged> out;
    out.reserve(keys.size());
    for (const std::string &key : keys) {
        out.push_back(aux_row(key));
    }
    return out;
}

/// A name without underscores, in lower case: "num_neurons" and "numNeurons" are one.
std::string aux_plain(const std::string &name) {
    std::string out;
    for (const char c : name) {
        if (c != '_') {
            out += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
    }
    return out;
}

/// The keys of the rows that are the operation's: all rows of a source file named like it
/// (reduce.cpp of Zonotope.reduce), and of another source the rows named like it. A file that
/// holds more than the operation would lend the certificate of its row to accessors and helpers.
std::set<std::string> aux_keys_of(const std::string &function) {
    const Table &table = aux_table();
    const std::string member = function.substr(function.rfind('.') + 1);
    const std::string own = "/" + member + ".cpp";
    std::set<std::string> keys;
    for (const DocRecord *r : records_of(function)) {
        for (const std::string &file : aux_pieces(r->sources, '\n')) {
            const bool named = file.size() > own.size() &&
                               file.compare(file.size() - own.size(), own.size(), own) == 0;
            const auto found = table.files.find(file);
            if (found == table.files.end()) {
                continue;
            }
            for (const std::string &key : found->second) {
                if (named || aux_plain(key.substr(key.rfind('/') + 1)) == aux_plain(member)) {
                    keys.insert(key);
                }
            }
        }
    }
    return keys;
}


// Variants ----------------------------------------------------------------------------------------

/// A value of an argument `method` or `type`, and whether it is its default.
struct Value {
    /// "method" or "type".
    std::string argument;
    /// The value, "pca".
    std::string name;
    /// Whether the argument has it when a call gives none.
    bool standard;
};

/// The values of the arguments `method` and `type` of an operation: the variants that one name
/// stands for.
std::vector<Value> aux_values(const std::string &function) {
    static const std::set<std::string> variant_arguments = {"method", "type"};
    std::vector<Value> out;
    for (const DocRecord *r : records_of(function)) {
        const Json parts = r->json[0] != '\0' ? Json::parse(r->json) : Json::object();
        const Json *inputs = parts.find("inputs");
        for (const Json &input : inputs == nullptr ? std::vector<Json>{} : inputs->items) {
            const std::string argument = input["name"].text;
            const Json *values = input.find("values");
            if (variant_arguments.count(argument) == 0 || values == nullptr) {
                continue;
            }
            for (const Json &v : values->items) {
                const Json *standard = v.find("default");
                out.push_back(
                    {argument, v["value"].text, standard != nullptr && standard->boolean});
            }
        }
    }
    return out;
}

/// The status of one value: that of the rows named after the operation and the value
/// (priv_reducePCA), else proven if a certifying test of a row of the operation passes it, else
/// none; the default has the status of the operation's rows.
Proof aux_variant(const std::string &function, const Value &value,
                  const std::set<std::string> &keys, Proof rows) {
    const Table &table = aux_table();
    const std::string member = function.substr(function.rfind('.') + 1);
    const std::string own = aux_plain("priv" + member + value.name);
    const std::string folder = keys.begin()->substr(0, keys.begin()->rfind('/') + 1);
    std::set<std::string> named;
    for (const auto &[key, row] : table.rows) {
        if (key.rfind(folder, 0) == 0 && aux_plain(key.substr(folder.size())) == own) {
            named.insert(key);
        }
    }
    if (!named.empty()) {
        Proof status = Proof::proven;
        for (const Judged &row : aux_rows(named)) {
            status = std::min(status, row.status);
        }
        return status;
    }
    if (value.standard) {
        return rows;
    }
    // a norm is written Norm::two in the tests, Tensor.Norm.two in the values
    const std::string literal =
        value.name.rfind("Tensor.", 0) == 0 ? value.name.substr(7) : value.name;
    for (const std::string &key : keys) {
        const auto row = table.rows.find(key);
        if (row != table.rows.end() && aux_row(key).status == Proof::proven &&
            std::count(row->second.values.begin(), row->second.values.end(), literal) != 0) {
            return Proof::proven;
        }
    }
    return Proof::none;
}


// The operation -----------------------------------------------------------------------------------

/// The rows of a built-in algorithm of an operation; none for one registered outside the library.
std::set<std::string> aux_algorithm_keys(const std::string &function, const std::string &name,
                                         bool built_in) {
    const auto found = aux_table().algorithms.find({function, name});
    std::set<std::string> keys;
    if (built_in && found != aux_table().algorithms.end()) {
        keys.insert(found->second.begin(), found->second.end());
    }
    return keys;
}

/// The proof of an algorithm from its rows, with the reason an own algorithm has none.
Json aux_algorithm(const std::set<std::string> &keys, bool built_in) {
    Json out = aux_together(aux_rows(keys), false, true);
    if (!built_in) {
        out.set("reason", "no certificate: registered outside the library");
    }
    return out;
}

/// The names of the built-in algorithms of an operation; their rows are added to `keys`.
std::vector<std::string> aux_algorithms_of(const std::string &function,
                                           std::set<std::string> &keys) {
    std::vector<std::string> names;
    for (const auto &[id, rows] : aux_table().algorithms) {
        if (id.first == function) {
            names.push_back(id.second);
            keys.insert(rows.begin(), rows.end());
        }
    }
    return names;
}

/// Lists the algorithms and argument values of an operation on its proof `out`, each with its
/// status; a variant weaker than the rows weakens the operation and gives the reason.
void aux_add_variants(Json &out, const std::string &function,
                      const std::vector<std::string> &algorithms,
                      const std::set<std::string> &keys) {
    Json listed = Json::array();
    const Proof rows = aux_value(out["status"].text);
    Proof weakest = Proof::proven;
    std::string open;
    const auto add = [&](const std::string &argument, const std::string &name, Proof status) {
        listed.push(Json::object()
                        .set("argument", argument)
                        .set("name", name)
                        .set("status", aux_name(status)));
        if (status < weakest) {
            weakest = status;
            open = argument + " " + name + " is " + aux_name(status);
        }
    };
    // the algorithms of alg, then the values of method and type of an operation that has rows
    for (const std::string &name : algorithms) {
        const std::set<std::string> own = aux_algorithm_keys(function, name, true);
        add("alg", name, aux_value(aux_together(aux_rows(own), false, true)["status"].text));
    }
    for (const Value &value : keys.empty() ? std::vector<Value>{} : aux_values(function)) {
        add(value.argument, value.name, aux_variant(function, value, keys, rows));
    }
    if (!listed.items.empty() && weakest < rows) {
        out.set("status", aux_name(weakest)).set("reason", open);
    }
    out.set("variants", listed);
}


// The line ----------------------------------------------------------------------------------------

/// The first part of the line: the status, and for a mix how many rows are proven.
std::string aux_line_status(const Json &proof) {
    std::size_t proven = 0, counted = 0;
    for (const Json &row : proof["rows"].items) {
        const bool helper = aux_value(row["status"].text) == Proof::none &&
                            row["row"].text.find("/priv_") != std::string::npos;
        proven += aux_value(row["status"].text) == Proof::proven ? 1 : 0;
        counted += helper ? 0 : 1;
    }
    std::string out = "Proof: " + proof["status"].text;
    if (proof["status"].text != "proven" && counted > 0) {
        out += ", " + std::to_string(proven) + " of " + std::to_string(counted) + " rows proven";
    }
    return out;
}

/// The second part of the line: the algorithms and argument values, grouped by their status.
std::string aux_line_variants(const Json &proof) {
    std::map<std::string, std::string> groups;
    const Json *variants = proof.find("variants");
    for (const Json &v : variants == nullptr ? std::vector<Json>{} : variants->items) {
        std::string &group = groups[v["argument"].text + " " + v["status"].text];
        group += (group.empty() ? "" : ", ") + v["name"].text;
    }
    std::string out;
    for (const auto &[group, names] : groups) {
        out += "; " + group + ": " + names;
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

const std::string &proof_definition() {
    // 1. result: the one statement of what the statuses mean
    static const std::string text =
        "proven: every CORALean definition behind the rows of the operation has a soundness "
        "theorem, and CORA++ matches it bit for bit in the certificate tests, at rounding to "
        "nearest, in double precision. It covers the calls those tests make (set classes, "
        "methods, options), not every option, and it does not say that the "
        "floating-point results of CORA++ include rounding errors. conditional: a theorem assumes "
        "a hypothesis that no proof discharges. unproven: a definition has no theorem, or none "
        "covers the path. none: no certificate (a row, a private helper of CORA apart, has no "
        "bit-exact test against CORALean).";
    return text;
}

const std::string &proof_commit() {
    // 1. result: the commit of the certificates
    return aux_table().commit;
}

Json algorithm_proof(const std::string &function, const std::string &name, bool built_in) {
    // 1. result: its rows together, or why an own algorithm has none
    return aux_algorithm(aux_algorithm_keys(function, name, built_in), built_in);
}

Json proof_of(const std::string &function, bool full) {
    // 1. the rows of the files and of the built-in algorithms
    std::set<std::string> keys = aux_keys_of(function);
    const std::vector<std::string> algorithms = aux_algorithms_of(function, keys);
    // 2. the rows together
    Json out = aux_together(aux_rows(keys), full, false);
    // 3. result: each algorithm and argument value on its own
    aux_add_variants(out, function, algorithms, keys);
    return out;
}

std::string proof_line(const Json &proof) {
    // 1. result: the status, then the variants
    return aux_line_status(proof) + aux_line_variants(proof);
}

} // namespace cora::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
