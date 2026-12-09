// representsa - whether a polynomial zonotope is also a set of another type
//
// The set is judged after compact, except for "point", which looks at the set as it stands. The
// types that every polynomial zonotope is, the ones that none is, "origin", "point", "capsule" and
// "ellipsoid" are decided. "zonotope", "interval" and "parallelotope" are decided through the
// exponents: each factor must stand in one generator alone. "conZonotope", "polytope" and
// "zonoBundle" are answered for dimension 1 and for a set that is a zonotope; for any other set the
// test needs a vertex and cone computation that is not available (Error::not_supported). The
// converted set is not returned. A batch is not supported.
//
// Syntax:
//           res = pZ.representsa(type);
//           res = pZ.representsa(type, tol);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n, not a batch
//           type - the class to compare with:
//             "origin"         a point with center of norm <= tol, or an interval of norm <= tol
//             "point"          every generator entry is zero up to tol, as the set stands
//             "capsule"        dimension 1, or a point
//             "ellipsoid"      dimension 1, or a point
//             "zonotope"       dimension 1, or every factor in one generator alone
//             "interval"       such a zonotope that is an interval, or dimension 1
//             "parallelotope"  no dependent generators and a parallelotope, or dimension 1
//             "conZonotope"    dimension 1 or a zonotope, else Error::not_supported
//             "polytope"       dimension 1 or a zonotope, else Error::not_supported
//             "zonoBundle"     dimension 1 or a zonotope, else Error::not_supported
//             "conPolyZono"    always
//             "polyZonotope"   always
//             "emptySet"       never
//             "fullspace"      never
//             "halfspace"      never
//             "hyperplane"     never
//             "probZonotope"   never
//             "conHyperplane"  Error::not_supported
//             "levelSet"       Error::not_supported
//             "polygon"        Error::not_supported
//             "convexSet"      Error::not_supported
//             any other string is Error::wrong_value
//           tol - what counts as zero; optional, default: the repository tolerance
//             (docs/architecture.md)
//
// Outputs:
//           res - whether the set is exactly such a set
//
// See also: is_full_dim, compact

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/representsa_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The types that representsa knows.
const char *const kTypes[] = {
    "capsule",    "conPolyZono", "conHyperplane", "conZonotope", "ellipsoid",    "halfspace",
    "interval",   "levelSet",    "polygon",       "polytope",    "polyZonotope", "probZonotope",
    "zonoBundle", "zonotope",    "origin",        "point",       "hyperplane",   "parallelotope",
    "convexSet",  "emptySet",    "fullspace"};

/// Whether the set is a zonotope: the exponents have one factor per generator, none shared.
bool aux_is_zonotope(const PolyZonotope &P) {
    if (P.num_dependent() == 0) {
        return true;
    }
    if (P.exponents().size() != P.ids().size()) {
        return false;
    }
    std::vector<int> per_factor(P.ids().size(), 0);
    for (const std::vector<int> &col : P.exponents()) {
        int used = 0;
        for (std::size_t i = 0; i < col.size(); ++i) {
            if (col[i] != 0) {
                ++used;
                ++per_factor[i];
            }
        }
        if (used > 1) {
            return false;
        }
    }
    return std::all_of(per_factor.begin(), per_factor.end(), [](int k) { return k <= 1; });
}


// Checks ------------------------------------------------------------------------------------------

// Steps -------------------------------------------------------------------------------------------

/// Fails if the test of the set for the type is not ported (a set that is no zonotope).
void aux_require_ported(const PolyZonotope &P, const std::string &type) {
    if (!(P.dim() == 1 || aux_is_zonotope(P))) {
        CORA_FAIL(Error::not_supported, "representsa: the test of a polynomial zonotope for '" +
                                            type + "' (a vertex and cone test) is not available");
    }
}

/// Whether S represents the type, if its compact set P decides it; nothing for the other types.
std::optional<bool> aux_decide(const PolyZonotope &S, const PolyZonotope &P,
                               const std::string &type, double tol) {
    const int64_t n = P.dim();
    const bool point = P.num_dependent() == 0 && P.independent_generators().shape()[0] == 0;
    if (type == "origin") {
        return (point && P.center().abs().max().item() <= tol) || P.interval().norm().item() <= tol;
    }
    if (type == "point") {
        // the set as it is: every generator entry zero up to tol
        const auto zero = [&](const Tensor &g) {
            return g.shape()[0] == 0 || g.abs().max().item() <= tol;
        };
        return zero(S.generators()) && zero(S.independent_generators());
    }
    // the types decided by the shape of the compact set
    if (type == "capsule" || type == "ellipsoid") {
        return n == 1 || point;
    }
    if (type == "conPolyZono" || type == "polyZonotope") {
        return true;
    }
    if (type == "zonotope") {
        return n == 1 || aux_is_zonotope(P);
    }
    if (type == "interval") {
        return n == 1 || (aux_is_zonotope(P) && P.zonotope().representsa("interval", tol));
    }
    if (type == "parallelotope") {
        return n == 1 || (P.num_dependent() == 0 && P.zonotope().representsa(type, tol));
    }
    if (type == "conZonotope" || type == "polytope" || type == "zonoBundle") {
        // the vertex and cone test is not available
        aux_require_ported(P, type);
        return true;
    }
    return std::nullopt;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the type is one that the comparison does not support.
void aux_check_comparison(const std::string &type) {
    if (!(type != "conHyperplane" && type != "levelSet" && type != "polygon" &&
          type != "convexSet")) {
        CORA_FAIL(Error::not_supported,
                  "representsa: the comparison of a polynomial zonotope with '" + type +
                      "' is not supported");
    }
}

/// Raises if the type is unknown, the tolerance is negative, or the set is a batch.
void aux_check_inputs(const std::string &type, const Tol &tol, const Tensor &c) {
    if (!(std::find(std::begin(kTypes), std::end(kTypes), type) != std::end(kTypes))) {
        CORA_FAIL(Error::wrong_value,
                  "representsa: '" + type + "' is not a type of set that CORA knows");
    }
    check_tol(tol, c.dtype(), "representsa");
    if (!(c.ndim() == 1)) {
        CORA_FAIL(Error::not_supported,
                  std::string("representsa: it supports a single set, not a batch"));
    }
    aux_check_comparison(type);
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool PolyZonotope::representsa(const std::string &type, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(type, tol_arg, c_);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, c_.dtype());
    // 2. the compact set
    const PolyZonotope P = compact();
    // 3. the types decided by its shape
    const std::optional<bool> decided = aux_decide(*this, P, type, tol);
    // 4. the answer, if decided
    if (decided) {
        return *decided;
    }
    // 5. halfspace, probZonotope, hyperplane, emptySet, fullspace
    return false;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
