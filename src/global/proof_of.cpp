// proof_of - which operations are proven, from the certificates compiled into the library
//
// The table proof_table.def (scripts/coverage/coverage.py writes it) is read into maps at the first
// call. The rows of an operation are those of its source file of the same name, the rows of its
// name in its other source files, and those of its built-in algorithms. Its variants are those
// algorithms and the values of its arguments `method` and `type` (of the docstring or of a
// registry), each with a status of its own (a
// value is proven only as the default, by its own rows, by an operation named after it or by a
// decision), and the limits of the proven operations behind it. A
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
//           proof - {status, reason, theorems, limits, coralean_commit, rows, variants}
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
#include "cora/global/registry.h"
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

/// The limit of a theorem about exact arithmetic (EXCEPT_ROUNDING of proof_table.py).
const char *const except_rounding = "except for rounding errors";

/// An oracle operation: its status, the reason or condition, its theorems.
struct Operation {
    /// Its status.
    Proof status = Proof::none;
    /// Why it is not proven, or that there is nothing to prove.
    std::string reason;
    /// The CORALean theorems.
    std::vector<std::string> theorems;
    /// What a proven one is restricted to, else empty.
    std::string limits;
};

/// A row of the coverage table: why it is excluded, its oracle operations.
struct Row {
    /// Why the row is not certified whatever its operations say, else empty.
    std::string excluded;
    /// The names of its operations.
    std::vector<std::string> operations;
    /// What a certified row is restricted to, else empty.
    std::string limits;
};

/// An arm of an operation that a decision names: its status and reason.
struct Arm {
    /// Its status.
    Proof status = Proof::none;
    /// Why it is not proven.
    std::string reason;
};

/// The tables of proof_table.def.
struct Table {
    /// The CORALean commit.
    std::string commit;
    /// The oracle operations by name.
    std::map<std::string, Operation> operations;
    /// The rows with a certificate test by key.
    std::map<std::string, Row> rows;
    /// The arms that a decision names, by operation and value.
    std::map<std::pair<std::string, std::string>, Arm> arms;
    /// The values that the certificate tests of an operation of help run in place of its default.
    std::map<std::string, std::vector<std::string>> runs;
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


// The constant arrays -----------------------------------------------------------------------------

// one inclusion of proof_table.def per array: statements that build the maps compile for an hour

/// The arguments of PROOF_OP.
struct OperationEntry {
    const char *name;     ///< the oracle operation
    Proof status;         ///< its status
    const char *reason;   ///< why it is not proven
    const char *theorems; ///< separated by ';'
    const char *limits;   ///< what a proven one is restricted to
};

/// The arguments of PROOF_ROW.
struct RowEntry {
    const char *key;        ///< the row
    const char *excluded;   ///< why it is not certified
    const char *operations; ///< its oracle operations
    const char *limits;     ///< what a certified one is restricted to
};

/// The arguments of PROOF_FILE, PROOF_ALGORITHM and PROOF_RUNS, up to three strings.
struct TextEntry {
    const char *first;  ///< the row, file or function
    const char *second; ///< why excluded, the rows or the algorithm
    const char *third;  ///< the operations or rows, else empty
};

/// The arguments of PROOF_VARIANT.
struct ArmEntry {
    const char *operation; ///< the oracle operation
    const char *value;     ///< the value that selects the arm
    Proof status;          ///< its status
    const char *reason;    ///< why it is not proven
};

#define PROOF_COMMIT(hash) constexpr const char *table_commit = hash;
#include "global/proof_table.def"

/// The oracle operations.
constexpr OperationEntry operation_entries[] = {
#define PROOF_OP(name, status, reason, theorems, limits)                                           \
    {name, Proof::status, reason, theorems, limits},
#include "global/proof_table.def"
};

/// The rows with a certificate test.
constexpr RowEntry row_entries[] = {
#define PROOF_ROW(key, excluded, operations, limits) {key, excluded, operations, limits},
#include "global/proof_table.def"
};

/// The arms that a decision names.
constexpr ArmEntry arm_entries[] = {
#define PROOF_VARIANT(operation, value, status, reason) {operation, value, Proof::status, reason},
#include "global/proof_table.def"
};

/// The operations whose certificate tests do not run the default.
constexpr TextEntry run_entries[] = {
#define PROOF_RUNS(function, values) {function, values, ""},
#include "global/proof_table.def"
};

/// The files with tagged rows.
constexpr TextEntry file_entries[] = {
#define PROOF_FILE(file, rows) {file, rows, ""},
#include "global/proof_table.def"
};

/// The built-in algorithms.
constexpr TextEntry algorithm_entries[] = {
#define PROOF_ALGORITHM(function, name, rows) {function, name, rows},
#include "global/proof_table.def"
};

/// The table, its maps filled from the arrays at the first call.
const Table &aux_table() {
    static const Table table = [] {
        Table t;
        t.commit = table_commit;
        for (const OperationEntry &e : operation_entries) {
            t.operations[e.name] = {e.status, e.reason, aux_pieces(e.theorems, ';'), e.limits};
        }
        for (const RowEntry &e : row_entries) {
            t.rows[e.key] = {e.excluded, aux_pieces(e.operations, ' '), e.limits};
        }
        for (const ArmEntry &e : arm_entries) {
            t.arms[{e.operation, e.value}] = {e.status, e.reason};
        }
        for (const TextEntry &e : run_entries) {
            t.runs[e.first] = aux_pieces(e.second, ' ');
        }
        for (const TextEntry &e : file_entries) {
            t.files[e.first] = aux_pieces(e.second, ' ');
        }
        for (const TextEntry &e : algorithm_entries) {
            t.algorithms[{e.first, e.second}] = aux_pieces(e.third, ' ');
        }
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
    /// What its proven operations are restricted to.
    std::set<std::string> limits;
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
        if (!op.limits.empty()) {
            out.limits.insert(op.limits);
        }
        out.operations.push(
            Json::object()
                .set("operation", name)
                .set("status", aux_name(op.status))
                .set("reason", aux_reason(op.reason))
                .set("theorems", aux_array({op.theorems.begin(), op.theorems.end()}))
                .set("limits", aux_reason(op.limits)));
    }
    // the classes or cases that the row's own tests cover, if not all
    if (!row->second.limits.empty()) {
        out.limits.insert(row->second.limits);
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
    std::set<std::string> theorems, limits;
    Json listed = Json::array();
    for (const Judged &row : rows) {
        limits.insert(row.limits.begin(), row.limits.end());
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
        .set("limits", aux_array(limits))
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

/// The values of the arguments `method` and `type` of an operation, the variants that one name
/// stands for: those its docstring lists, and those of the library in a registry.
std::vector<Value> aux_values(const std::string &function) {
    static const std::set<std::string> variant_arguments = {"method", "type"};
    std::vector<Value> out;
    for (const auto &[registry, owner] : registries_of(function)) {
        for (const Choice &c : registry->list(owner)) {
            if (c.built_in && variant_arguments.count(registry->argument()) != 0) {
                out.push_back({registry->argument(), c.name, c.is_default});
            }
        }
    }
    // the docstring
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
                // a value of the registry is there already
                if (std::any_of(out.begin(), out.end(), [&](const Value &have) {
                        return have.argument == argument && have.name == v["value"].text;
                    })) {
                    continue;
                }
                out.push_back(
                    {argument, v["value"].text, standard != nullptr && standard->boolean});
            }
        }
    }
    return out;
}

/// The status of one value of an argument, why it is not proven and what it is restricted to.
struct Variant {
    /// Its status.
    Proof status = Proof::none;
    /// Why it is not proven.
    std::string reason;
    /// What it is restricted to.
    std::set<std::string> limits;
};

/// The rows of a set taken together as a variant: the weakest status, its reason, all limits.
Variant aux_variant_of(const std::set<std::string> &keys) {
    if (keys.empty()) {
        return {Proof::none, "no certificate: no CORA row", {}};
    }
    Variant out{Proof::proven, "", {}};
    for (const Judged &row : aux_rows(keys)) {
        if (row.status < out.status) {
            out.status = row.status;
            out.reason = row.key + ": " + row.reason;
        }
        out.limits.insert(row.limits.begin(), row.limits.end());
    }
    return out;
}

/// The rows named after the operation and the value, priv_reducePCA of reduce and "pca".
std::set<std::string> aux_own_rows(const std::string &member, const std::string &value,
                                   const std::set<std::string> &keys) {
    const std::string own = aux_plain("priv" + member + value);
    const std::string folder = keys.begin()->substr(0, keys.begin()->rfind('/') + 1);
    std::set<std::string> named;
    for (const auto &[key, row] : aux_table().rows) {
        if (key.rfind(folder, 0) == 0 && aux_plain(key.substr(folder.size())) == own) {
            named.insert(key);
        }
    }
    return named;
}

/// The oracle operations of the rows.
std::set<std::string> aux_operations_of(const std::set<std::string> &keys) {
    std::set<std::string> out;
    for (const std::string &key : keys) {
        if (const auto row = aux_table().rows.find(key); row != aux_table().rows.end()) {
            out.insert(row->second.operations.begin(), row->second.operations.end());
        }
    }
    return out;
}

/// The status of one value: from a decision on the arm, its own rows (priv_reducePCA), an oracle
/// operation of its name (reducePca) or, if the certificate tests run it, the operation's rows;
/// else none.
Variant aux_variant(const std::string &function, const Value &value,
                    const std::set<std::string> &keys, Proof rows) {
    const Table &table = aux_table();
    const std::string member = function.substr(function.rfind('.') + 1);
    const std::set<std::string> named = aux_own_rows(member, value.name, keys);
    std::set<std::string> operations = aux_operations_of(keys);
    operations.merge(aux_operations_of(named));
    const auto runs = table.runs.find(function);
    const bool listed = runs != table.runs.end() &&
                        std::count(runs->second.begin(), runs->second.end(), value.name) != 0;
    // 1. a decision on the arm
    for (const std::string &op : operations) {
        if (const auto arm = table.arms.find({op, value.name}); arm != table.arms.end()) {
            return {arm->second.status, op + ": " + arm->second.reason, {}};
        }
    }
    // 2. its own certified rows
    if (!named.empty()) {
        return aux_variant_of(named);
    }
    // 3. an operation of the name
    for (const std::string &op : operations) {
        if (aux_plain(op.substr(op.find('.') + 1)) == aux_plain(member + value.name)) {
            const Operation &found = table.operations.at(op);
            const std::set<std::string> limits =
                found.limits.empty() ? std::set<std::string>{} : std::set{found.limits};
            return {found.status, found.status == Proof::proven ? "" : op + ": " + found.reason,
                    limits};
        }
    }
    // 4. the value the certificate tests run: the default, or those that a decision lists
    if (listed || (value.standard && runs == table.runs.end())) {
        Variant standard = aux_variant_of(keys);
        standard.status = rows;
        standard.reason = rows == Proof::proven ? "" : "as the operation's rows";
        return standard;
    }
    return {Proof::none, "not established which " + value.argument + " the test covers", {}};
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
    std::set<std::string> limits;
    for (const Json &limit : out["limits"].items) {
        limits.insert(limit.text);
    }
    // one entry of the list: it adds its limits and may weaken the operation
    const auto add = [&](const std::string &argument, const std::string &name,
                         const Variant &variant) {
        listed.push(Json::object()
                        .set("argument", argument)
                        .set("name", name)
                        .set("status", aux_name(variant.status))
                        .set("reason", aux_reason(variant.reason))
                        .set("limits", aux_array(variant.limits)));
        limits.insert(variant.limits.begin(), variant.limits.end());
        if (variant.status < weakest) {
            weakest = variant.status;
            open = argument + " " + name + " is " + aux_name(variant.status);
        }
    };
    // the algorithms of alg, then the values of method and type of an operation that has rows
    for (const std::string &name : algorithms) {
        add("alg", name, aux_variant_of(aux_algorithm_keys(function, name, true)));
    }
    for (const Value &value : keys.empty() ? std::vector<Value>{} : aux_values(function)) {
        add(value.argument, value.name, aux_variant(function, value, keys, rows));
    }
    out.set("limits", aux_array(limits));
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
    // a theorem about exact arithmetic: said beside the status, not among the limits
    for (const Json &limit : proof["limits"].items) {
        out += limit.text == except_rounding ? ", " + limit.text : "";
    }
    return out;
}

/// The second part of the line: the algorithms and argument values, grouped by their status, and
/// what the proof is restricted to.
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
    for (const Json &limit : proof["limits"].items) {
        out += limit.text == except_rounding ? "" : "; limits: " + limit.text;
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

const std::string &proof_definition() {
    // 1. result: the one statement of what the statuses mean
    static const std::string text =
        "proven: every CORALean definition behind the rows of the operation has a soundness "
        "theorem, and CORA++ matches it bit for bit in the certificate tests, on the backend "
        "lean, at rounding to nearest, in double precision. It covers the calls those tests make "
        "(set classes, methods, options), not every option, and it does not say that the "
        "floating-point results of CORA++ include rounding errors. proven, except for rounding "
        "errors: the algorithm is proven for exact arithmetic. conditional: a theorem assumes "
        "a hypothesis that no proof discharges. unproven: a definition has no theorem, or none "
        "covers the path. none: no certificate (a row, a private helper of CORA apart, has no "
        "bit-exact test against CORALean), or it is not established which method a test covers. "
        "limits: what a proven result is restricted to; outside them nothing is proven. The "
        "answers of "
        "linear programs are certified only while they are checked (linprog_check: by default on "
        "the backend lean), else they hold within the solver's tolerance.";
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
