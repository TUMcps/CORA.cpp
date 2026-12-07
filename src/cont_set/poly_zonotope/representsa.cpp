// representsa - whether a polynomial zonotope is also a set of another type, as CORA's representsa_
//
// Judged on the compact set, except "point", which is CORALean's test on the set as it stands
// (every generator entry zero; "emptySet" is false, a polynomial zonotope is never empty).
// Decided here: the types that every polynomial zonotope is, the ones
// none is, "origin", "point", "capsule", "ellipsoid", and "zonotope", "interval" and
// "parallelotope" through the exponents (each factor in one generator). "conZonotope",
// "polytope" and "zonoBundle" are answered for dimension 1 and for a zonotope; any other set
// would need CORA's vertex and cone test (convhulln, linear programs) and is Error::not_supported.
// The converted set (CORA's second output) is not returned.
//
// Syntax:
//           res = P.representsa(type);
//           res = P.representsa(type, tol);
//
// Inputs:
//           type - CORA's name of a set type
//           tol - what counts as zero; default: the repository tolerance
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

/// The types of CORA's representsa.
const char *const kTypes[] = {
    "capsule",    "conPolyZono", "conHyperplane", "conZonotope", "ellipsoid",    "halfspace",
    "interval",   "levelSet",    "polygon",       "polytope",    "polyZonotope", "probZonotope",
    "zonoBundle", "zonotope",    "origin",        "point",       "hyperplane",   "parallelotope",
    "convexSet",  "emptySet",    "fullspace"};

/// CORA's aux_isZonotope: the merged exponents have one factor per generator, none shared.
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
                                            type + "' (CORA's vertex and cone test) is not ported");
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
        // CORALean's test on the set as it is: every generator entry zero up to tol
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
        // CORA's vertex and cone test is not ported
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

/// Raises if the type is unknown to CORA, the tolerance is negative, or the set is a batch.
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
