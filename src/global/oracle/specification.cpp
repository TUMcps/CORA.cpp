// specification - the oracle's check of a specification on an interval or a zonotope (CORALean)
//
// See also: lean/request.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the client of the CORALean oracle; CORA has no counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/specification.h"
#include "cora/global/json.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"

#include "cora/global/oracle/capsule.h"
#include "cora/global/oracle/con_poly_zono.h"
#include "cora/global/oracle/request.h"

#include <vector>

namespace cora::lean {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// The specification's set: the polytope A x <= b, in the dtype of A.
Wire aux_polytope(const Tensor &A, const Tensor &b) {
    Json set = Json::object();
    set.set("A", A.to_json()).set("b", b.to_json());
    return Wire(set, A.dtype());
}

} // namespace


// ===========================================  MAIN  =========================================== //

// specification.check, one overload per class of the set
bool check_specification(const std::string &kind, const Tensor &A, const Tensor &b,
                         const Interval &I) {
    return ask("specification.check", {{"set", aux_polytope(A, b)}, {"kind", kind}, {"I", I}})
        .get<bool>("value");
}

bool check_specification(const std::string &kind, const Tensor &A, const Tensor &b,
                         const Zonotope &Z) {
    return ask("specification.check", {{"set", aux_polytope(A, b)}, {"kind", kind}, {"Z", Z}})
        .get<bool>("value");
}

// a capsule and a constrained polynomial zonotope
bool check_specification(const std::string &kind, const Tensor &A, const Tensor &b,
                         const Capsule &C) {
    return ask("specification.check", {{"set", aux_polytope(A, b)}, {"kind", kind}, {"C", C}})
        .get<bool>("value");
}

bool check_specification(const std::string &kind, const Tensor &A, const Tensor &b,
                         const ConPolyZono &S) {
    return ask("specification.check", {{"set", aux_polytope(A, b)}, {"kind", kind}, {"cPZ", S}})
        .get<bool>("value");
}

SpecificationLists specification_lists(const std::vector<std::string> &first,
                                       const std::vector<std::string> &second) {
    Json a = Json::array(), b = Json::array();
    for (const std::string &label : first) {
        a.push(Json(label));
    }
    for (const std::string &label : second) {
        b.push(Json(label));
    }
    const Reply r = ask("specification.lists", {{"first", Wire(a, "")}, {"second", Wire(b, "")}});
    return {r.get<std::vector<std::string>>("added"), r.get<bool>("isempty"),
            r.get<std::vector<std::string>>("nonLogic"), r.get<std::vector<std::string>>("logic")};
}

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
