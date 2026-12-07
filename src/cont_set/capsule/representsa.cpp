// representsa - whether a capsule is a set of another class, as CORA's capsule.representsa_
//
// Decides the types CORA answers without a conversion: a point or the origin up to tol, an
// interval, a zonotope or a polytope when the radius or the generator vanishes, and so on. The
// empty capsule follows representsa_emptyObject. Types that CORA refuses (conPolyZono, levelSet,
// ...) are refused.
//
// Syntax:
//           res = C.representsa(type);
//           res = C.representsa(type, tol);
//
// Inputs:
//           type - CORA's name of the class ("origin", "point", "zonotope", ...)
//           tol - relaxes the zero tests, default: the repository tolerance (docs/architecture.md)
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

#include "cont_set/capsule/private/priv.h"
#include "cont_set/cont_set/private/priv_set_type.h"
#include "cora/cont_set/capsule/capsule.h"
#include "cora/global/within_tol.h"
#include "global/format.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Capsule::representsa are wrong.
void aux_check_inputs(const std::string &type, const Tol &tol_arg, const Tensor &cc) {
    if (!(priv_is_set_type(type))) {
        CORA_FAIL(Error::wrong_value,
                  "representsa: '" + type + "' is not a type of set that CORA knows");
    }
    check_tol(tol_arg, cc.dtype(), "representsa");
    if (!(cc.ndim() == 2)) {
        CORA_FAIL(Error::not_supported,
                  std::string("representsa: it supports a single capsule, not a batch"));
    }
    if (!(!priv_type_in(type, {"conPolyZono", "levelSet", "polyZonotope", "parallelotope"}))) {
        CORA_FAIL(Error::not_supported,
                  "representsa: the comparison of a capsule with '" + type + "' is not supported");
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
    if (type == "hyperplane") {
        return one_dim;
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
    // 5. a box has no radius and its generator on one axis
    if (type == "interval") {
        return dim() == 1 || (segment && aux_on_one_axis(gc(), tol, dim()));
    }
    // 6. the other types follow from the shape
    return aux_decided_by_shape(type, dim() == 1, ball, segment);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
