// proofs - which operations are proven: the operations of the help by their proof status
//
// An operation is a method, operator or free function of the help. Its proof says whether it is
// proven, conditional, unproven or without a certificate (what these mean: the member definition of
// the result, also in help()), why, restricted to what (limits), by which CORALean theorems, and
// per row and per variant (an algorithm, a value of `method` or `type`), so that an operation with
// one proven variant does not pass as proven. A status filter matches the operation as a whole or
// one of its variants. The MCP tool search takes the same filter.
//
// Syntax:
//           result = proofs();
//           result = proofs(status);
//           result = proofs(status, cls);
//           result = proofs(status, cls, guarantee);
//
// Inputs:
//           status - the status of the operation or of one of its variants; optional, default "":
//             "" (default)    any
//             "proven"        proven sound in CORALean and matched bit for bit
//             "conditional"   a theorem assumes what no proof discharges
//             "unproven"      a definition has no theorem
//             "none"          no certificate
//           cls - any string: only the methods of this class, "Zonotope"; optional, default ""
//             (all classes)
//           guarantee - only operations whose docstring states this guarantee; optional:
//             "" (default)    any
//             "outer"         the result contains the true set
//             "exact"         the result is the true set
//             "inner"         the result lies in the true set
//
// Outputs:
//           result - {kind, definition, coralean_commit, count, counts, results}, each result
//             {name, class, guarantee, proof} with proof as in help_json without the operations of
//             the rows
//
// Example:
//           Json outer = proofs("proven", "Zonotope", "outer");
//
// See also: cora/global/help.h, proof_of.h, help_json

// Authors:       Claude Sonnet 5.6
// Written:       21-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has no proofs.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/help.h"
#include "cora/global/json.h"
#include "global/doc_index.h"
#include "global/help_text.h"
#include "global/proof_of.h"

#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises Error::wrong_value unless the value is "" or one of the allowed ones.
void aux_allowed(const std::string &what, const std::string &value,
                 std::initializer_list<const char *> allowed) {
    std::string listed;
    for (const char *a : allowed) {
        if (value.empty() || value == a) {
            return;
        }
        listed += (listed.empty() ? "\"" : ", \"") + std::string(a) + "\"";
    }
    CORA_FAIL(Error::wrong_value, what + " is one of " + listed + ", not \"" + value + "\"");
}

/// The record of an operation of the help; nullptr for a class, a property or a constructor.
const detail::DocRecord *aux_operation(const std::string &name) {
    for (const detail::DocRecord *r : detail::records_of(name)) {
        const std::string kind = r->kind;
        if (kind == "method" || kind == "function" || kind == "operator") {
            return r;
        }
    }
    return nullptr;
}

/// The guarantee of the block of an operation's file; null if it states none.
Json aux_guarantee(const std::string &name) {
    for (const detail::DocRecord *r : detail::records_of(name)) {
        if (r->json[0] != '\0') {
            const Json parts = Json::parse(r->json);
            if (const Json *found = parts.find("guarantee"); found != nullptr) {
                return *found;
            }
        }
    }
    return {};
}

/// Whether the operation or one of its variants has the status.
bool aux_has(const Json &proof, const std::string &status) {
    bool found = status.empty() || proof["status"].text == status;
    for (const Json &a : proof["variants"].items) {
        found = found || a["status"].text == status;
    }
    return found;
}

/// The operations of the help that pass the filters, each with its class, guarantee and proof.
Json aux_listed(const std::string &status, const std::string &cls, const std::string &guarantee) {
    Json results = Json::array();
    for (const std::string &name : help_names()) {
        const detail::DocRecord *r = aux_operation(name);
        if (r == nullptr || (!cls.empty() && cls != r->parent)) {
            continue;
        }
        const Json stated = aux_guarantee(name);
        const Json proof = detail::proof_of(name, false);
        if ((guarantee.empty() || stated.text == guarantee) && aux_has(proof, status)) {
            results.push(Json::object()
                             .set("name", name)
                             .set("class", r->parent[0] != '\0' ? Json(r->parent) : Json())
                             .set("guarantee", stated)
                             .set("proof", proof));
        }
    }
    return results;
}

/// How many of the operations have each status, as a whole.
Json aux_counts(const Json &results) {
    Json counts = Json::object();
    for (const char *s : {"proven", "conditional", "unproven", "none"}) {
        counts.set(s, 0);
    }
    for (const Json &r : results.items) {
        const std::string own = r["proof"]["status"].text;
        counts.set(own, counts[own].integer() + 1);
    }
    return counts;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Json proofs(const std::string &status, const std::string &cls, const std::string &guarantee) {
    // 1. the filters that exist
    aux_allowed("status", status, {"proven", "conditional", "unproven", "none"});
    aux_allowed("guarantee", guarantee, {"outer", "exact", "inner"});
    // 2. the operations of the help that pass them
    const Json results = aux_listed(status, cls, guarantee);
    // 3. result: with what the statuses mean and the counts
    return Json::object()
        .set("kind", "proofs")
        .set("definition", detail::proof_definition())
        .set("coralean_commit", detail::proof_commit())
        .set("count", static_cast<int64_t>(results.items.size()))
        .set("counts", aux_counts(results))
        .set("results", results);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
