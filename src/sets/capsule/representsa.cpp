// representsa - whether a capsule is a set of another class
//
// The answer follows from the shape of the capsule: no generator (a ball), no radius (a segment) or
// dimension 1. The empty capsule is only an empty set. The types conPolyZono, levelSet,
// polyZonotope and parallelotope are refused. A batch is refused.
//
// Syntax:
//           res = C.representsa(type);
//           res = C.representsa(type, tol);
//
// Inputs:
//           C - a capsule of dimension n, not a batch
//           type - the class to compare with:
//             "origin"         g = 0, r = 0 and c = 0
//             "point"          g = 0 and r = 0
//             "interval"       dimension 1, or r = 0 and g along one axis
//             "ellipsoid"      dimension 1, g = 0 (a ball), or r = 0 (a segment)
//             "conHyperplane"  dimension 1, or r = 0
//             "conZonotope"    dimension 1, or r = 0
//             "polytope"       dimension 1, or r = 0
//             "zonoBundle"     dimension 1, or r = 0
//             "zonotope"       dimension 1, or r = 0
//             "hyperplane"     dimension 1, g = 0 and r = 0 (a point)
//             "capsule"        always
//             "convexSet"      always
//             "conPolyZono", "levelSet", "polyZonotope", "parallelotope": refused
//             "emptySet", "fullspace", "halfspace", "polygon", "probZonotope": never
//           tol - how far the entries of g, r and c may be from 0; optional, default: the
//             repository tolerance (docs/architecture.md)
//
// Outputs:
//           res - whether the capsule is such a set
//
// See also: isequal, is_full_dim

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@capsule/representsa_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/capsule/capsule.h"
#include "sets/capsule/private/priv.h"
#include "sets/cont_set/private/priv_set_type.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Capsule::representsa are wrong.
void aux_check_inputs(const std::string &type, const Tol &tol_arg, const Tensor &cc) {
    if (!(priv_is_set_type(type))) {
        CORA_FAIL(Error::wrong_value, "'" + type + "' is no class of sets");
    }
    check_tol(tol_arg, cc.dtype());
    if (!(cc.ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("it supports a single capsule, not a batch"));
    }
    if (!(!priv_type_in(type, {"conPolyZono", "levelSet", "polyZonotope", "parallelotope"}))) {
        CORA_FAIL(Error::not_supported,
                  "the comparison of a capsule with '" + type + "' is not supported");
    }
}


// Steps -------------------------------------------------------------------------------------------

/// Whether the entries of x are all zero within the tolerance.
bool aux_zero(const Tensor &x, double tol) { return priv_all(within_tol(x, x.zeros_like(), tol)); }

/// Whether the generator lies on at most one axis: all but one of its entries are zero.
bool aux_on_one_axis(const Tensor &g, double tol, int64_t n) {
    const Tensor flat = within_tol(g, g.zeros_like(), tol);
    return flat.sum().item() >= static_cast<double>(n - 1);
}

/// Whether the capsule is the set of the type, for the types the shape of the capsule decides: one
/// dimension, no generator (a ball), no radius (a segment).
bool aux_decided_by_shape(const std::string &type, bool one_dim, bool ball, bool segment) {
    if (type == "ellipsoid") {
        return one_dim || ball || segment;
    }
    if (priv_type_in(type,
                     {"conHyperplane", "conZonotope", "polytope", "zonoBundle", "zonotope"})) {
        return one_dim || segment;
    }
    // in 1D a hyperplane is a point (CORA answers true for every capsule of R^1)
    if (type == "hyperplane") {
        return one_dim && ball && segment;
    }
    // the sets that every capsule is, and the ones that none is
    return type == "capsule" || type == "convexSet";
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool Capsule::representsa(const std::string &type, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(type, tol_arg, cc());
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, cc().dtype());
    // 2. the empty capsule is what representsa_emptyObject says
    if (is_empty()) {
        return !priv_type_in(type, {"origin", "point", "fullspace"});
    }
    // 3. shape: no generator (a ball), no radius (a segment)
    const bool ball = aux_zero(gc(), tol), segment = aux_zero(rc(), tol);
    // 4. a point is a ball without radius
    if (type == "origin" || type == "point") {
        return ball && segment && (type == "point" || aux_zero(cc(), tol));
    }
    // 5. an interval has no radius and its generator on one axis
    if (type == "interval") {
        return dim() == 1 || (segment && aux_on_one_axis(gc(), tol, dim()));
    }
    // 6. the other types follow from the shape
    return aux_decided_by_shape(type, dim() == 1, ball, segment);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
