// representsa - whether a zonotope is also a set of another class
//
// The zonotope is judged without its zero generators: exactly zero ones, and with a tol those of
// norm up to the machine epsilon. The converted set is not returned: use the conversions. A matrix
// zonotope is judged as the zonotope of its stacked matrices. Not a batch.
// Data that is not finite is refused (Error::reach_set_explosion, priv_check_data).
//
// Syntax:
//           res = Z.representsa(type);
//           res = Z.representsa(type, tol);
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch
//           type - the class to compare with:
//             "origin"         no generators and center 0; a tol > 0: also a box of norm <= tol
//             "point"          no generators; a tol > 0: also a radius of norm <= tol
//             "interval"       every generator lies on one axis
//             "capsule"        dimension 1, or at most one generator
//             "parallelotope"  dimension 1, or n generators and full-dimensional
//             "conPolyZono"    always
//             "conZonotope"    always
//             "convexSet"      always
//             "levelSet"       always
//             "polyZonotope"   always
//             "polytope"       always
//             "zonoBundle"     always
//             "zonotope"       always
//             "emptySet"       never
//             "fullspace"      never
//             "halfspace"      never
//             "hyperplane"     never
//             "probZonotope"   never
//             "conHyperplane"  Error::not_supported
//             "ellipsoid"      Error::not_supported
//             "polygon"        Error::not_supported
//           tol - what counts as zero; optional, default 0: "origin" and "point" are exact
//
// Outputs:
//           res - whether the zonotope is exactly such a set
//
// See also: is_full_dim, rank, compact

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@zonotope/representsa_.m
// CORA: contSet/@contSet/representsa.m
// CORA: matrixSet/@matZonotope/representsa.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <optional>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The classes that representsa knows.
const char *const kTypes[] = {
    "capsule",    "conPolyZono", "conHyperplane", "conZonotope", "ellipsoid",    "halfspace",
    "interval",   "levelSet",    "polygon",       "polytope",    "polyZonotope", "probZonotope",
    "zonoBundle", "zonotope",    "origin",        "point",       "hyperplane",   "parallelotope",
    "convexSet",  "emptySet",    "fullspace"};

/// Whether the 0/1 mask holds everywhere.
bool aux_all(const Tensor &mask) { return mask.numel() == 0 || mask.min().item() != 0; }


// Checks ------------------------------------------------------------------------------------------

/// Raises if the type is unknown, the tolerance is negative, the set is a batch, or the
/// comparison with the type is not supported.
void aux_check_inputs(const std::string &type, const Tol &tol, const Tensor &c, int64_t elem_rank) {
    if (!(std::find(std::begin(kTypes), std::end(kTypes), type) != std::end(kTypes))) {
        CORA_FAIL(Error::wrong_value, "'" + type + "' is no class of sets");
    }
    check_tol(tol, c.dtype());
    if (elem_rank == 2) {
        if (!(c.ndim() == 2)) {
            CORA_FAIL(Error::not_supported, std::string("not supported for a batch of sets"));
        }
        return;
    }
    if (!(c.ndim() == 1)) {
        CORA_FAIL(Error::not_supported, std::string("it supports a single zonotope, not a batch"));
    }
    if (!(type != "conHyperplane" && type != "ellipsoid" && type != "polygon")) {
        CORA_FAIL(Error::not_supported,
                  "the comparison of a zonotope with '" + type + "' is not supported");
    }
}


// Steps -------------------------------------------------------------------------------------------

/// Whether the zonotope is the origin or a point, of the compacted zonotope Z (type "origin" or
/// "point").
bool aux_is_point(const Zonotope &Z, const std::string &type, double tol) {
    const int64_t gens = Z.nr_generators();
    const auto norm_of_radius = [&] {
        return Z.generators()
            .matrix_transpose()
            .abs_sum()
            .vector_norm(Tensor::Norm::two, -2, true)
            .item();
    };
    // at tol 0 no norm: the square of a tiny entry would underflow to 0
    if (type == "origin") {
        return (gens == 0 && aux_all(within_tol(Z.center().expand_dims(-1),
                                                Z.center().expand_dims(-1).zeros_like(), tol))) ||
               (tol > 0 && Z.interval().norm().item() <= tol);
    }
    return gens == 0 || (tol > 0 && norm_of_radius() <= tol);
}

/// Whether the zonotope is the set of the type, for the types its dimension and number of
/// generators decide: the sets that every zonotope is, and the ones that none is.
bool aux_decided_by_generators(const Zonotope &Z, const std::string &type, double tol) {
    const int64_t n = Z.dim(), gens = Z.nr_generators();
    if (type == "capsule") {
        return n == 1 || gens <= 1;
    }
    if (type == "interval") {
        return priv_is_box(Z, tol);
    }
    if (type == "parallelotope") {
        return n == 1 ||
               (gens == n && priv_zonotope_full_dim_tolerance(
                                 Z.generators(), resolve_tol(std::nullopt, Z.center().dtype())));
    }
    return type != "halfspace" && type != "probZonotope" && type != "hyperplane" &&
           type != "emptySet" && type != "fullspace";
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool Zonotope::representsa(const std::string &type, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(type, tol_arg, c_, elem_rank_);
    }

    // 1. the tolerance, of finite data only; a type holds exactly unless the caller says else
    const Tol given = tol_arg || current_tolerance() ? tol_arg : Tol(0.0);
    const double tol = priv_finite_tol(given, c_.dtype(), *this);
    // 2. a matrix zonotope as the zonotope of its stacked matrices
    if (elem_rank_ == 2) {
        return stacked().representsa(type, tol);
    }
    // 3. the zonotope is judged without its zero generators
    const Zonotope Z = compact("zeros", tol > 0 ? machine_eps(c_.dtype()) : 0.0);
    // 4. the special types first: the origin and a point
    if (type == "origin" || type == "point") {
        return aux_is_point(Z, type, tol);
    }
    // 5. the other types follow from the dimension and the generators
    return aux_decided_by_generators(Z, type, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
