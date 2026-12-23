// representsa - whether an interval is also a set of another type
//
// The answer is exact for the types whose interval shape is decided by the widths and the infinite
// bounds. A coordinate counts as flat if its half-width is within the tolerance of 0. An empty
// interval represents every type except "origin", "point", "parallelotope" and "fullspace". An
// interval matrix is decided as the interval of its entries stacked into a column. The converted
// set is not returned: use the conversions. For "capsule" and "ellipsoid" CORA differs:
// docs/cora-differences.md.
// Data that is not finite is refused (Error::reach_set_explosion, priv_check_data).
//
// Syntax:
//           res = I.representsa(type);
//           res = I.representsa(type, tol);
//
// Inputs:
//           I - an interval with bounds (batch..., elem...)
//           type - the set type to compare with; a string that is no set type is
//             Error::wrong_value:
//             "origin"                                    inf and sup are 0
//             "point"                                     every coordinate is flat
//             "capsule", "ellipsoid"                      dimension 1, a point, or at most one
//                                                         coordinate that is not flat
//             "conHyperplane"                             dimension 1, a point, or a flat one
//             "halfspace"                                 exactly one bound is finite
//             "hyperplane"                                exactly one coordinate is flat
//             "fullspace"                                 every bound is infinite
//             "emptySet", "probZonotope"                  never, for a nonempty interval
//             "conPolyZono", "conZonotope", "interval",   always, for a nonempty interval
//             "levelSet", "polyZonotope", "polytope",
//             "zonoBundle", "zonotope", "parallelotope",
//             "convexSet"
//             "polygon"                                   Error::not_supported
//           tol - the width that counts as zero; optional, default: the repository tolerance
//             (docs/architecture.md)
//
// Outputs:
//           res - whether the interval is such a set; for a batch, whether all members are
//
// See also: is_full_dim, is_bounded

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@interval/representsa_.m
// CORA: matrixSet/@intervalMatrix/representsa.m
// CORA: contSet/@contSet/representsa_emptyObject.m
// CORA: contSet/@contSet/representsa.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/interval/interval.h"

#include "sets/cont_set/private/priv_check_data.h"
#include "sets/cont_set/private/priv_set_type.h"
#include "sets/interval/private/priv_vec.h"

#include <limits>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The types that an empty interval does not represent.
bool aux_empty_is_not(const std::string &type) {
    return type == "origin" || type == "point" || type == "parallelotope" || type == "fullspace";
}

/// Whether the mask holds everywhere (for every member of a batch).
bool aux_all(const Tensor &mask) { return mask.numel() == 0 || mask.min().item() != 0; }

/// The number of entries of the mask that hold in each member of a batch.
Tensor aux_count(const Tensor &mask) { return mask.sum(-1); }

/// Whether the count of each member satisfies the comparison with the number s.
bool aux_count_is(const Tensor &mask, Tensor::Binary op, double s) {
    return aux_all(aux_count(mask).scalar_op(op, s));
}


// Steps -------------------------------------------------------------------------------------------

/// Whether the nonempty interval represents the type, by its widths and its infinite bounds.
bool aux_by_type(const Interval &box, const std::string &type, double tol) {
    const double kInf = std::numeric_limits<double>::infinity();
    const Tensor &inf = box.inf(), &sup = box.sup();
    const Tensor zero = inf.zeros_like();
    const Tensor flat = within_tol(box.half_width(), zero, tol); // the coordinates of width zero
    const Tensor sloped = flat.scalar_op(Tensor::Binary::equal, 0);
    const bool is_point = aux_all(flat), one_dim = box.dim() == 1;
    if (type == "origin") {
        return aux_all(within_tol(inf, zero, tol)) && aux_all(within_tol(sup, zero, tol));
    }
    if (type == "point") {
        return is_point;
    }
    if (type == "capsule" || type == "ellipsoid") {
        return one_dim || is_point || aux_count_is(sloped, Tensor::Binary::less_equal, 1);
    }
    if (type == "conHyperplane") {
        return one_dim || is_point || aux_count_is(flat, Tensor::Binary::greater_equal, 1);
    }
    if (type == "halfspace") {
        const Tensor infinite = inf.isinf().sum(-1) + sup.isinf().sum(-1);
        return aux_all(infinite.scalar_op(Tensor::Binary::equal, 2.0 * double(box.dim()) - 1));
    }
    if (type == "hyperplane") {
        return aux_count_is(flat, Tensor::Binary::equal, 1);
    }
    if (type == "fullspace") {
        return aux_all(inf.equal(inf.full_like(inf.shape(), -kInf))) &&
               aux_all(sup.equal(sup.full_like(sup.shape(), kInf)));
    }
    // the sets that every interval is, and the one that none is
    return type != "probZonotope" && type != "emptySet";
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::representsa are wrong.
void aux_check_inputs(const std::string &type, const Tol &tol_arg, const Tensor &inf) {
    if (!(priv_is_set_type(type))) {
        CORA_FAIL(Error::wrong_value, "'" + type + "' is not a type of set that CORA knows");
    }
    if (!(type != "polygon")) {
        CORA_FAIL(Error::not_supported, std::string("the type 'polygon' is not supported"));
    }
    check_tol(tol_arg, inf.dtype());
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool Interval::representsa(const std::string &type, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(type, tol_arg, inf_);
    }

    // 1. the tolerance, of finite data only
    const double tol = priv_finite_tol(tol_arg, inf_.dtype(), *this);

    // 2. an empty interval represents the types that every empty set does
    if (is_empty()) {
        return !aux_empty_is_not(type);
    }
    // 3. an interval matrix is the interval of its entries
    if (elem_rank_ == 2) {
        return priv_vec(*this).representsa(type, tol);
    }
    // 4. the type decided by widths and infinite bounds
    return aux_by_type(*this, type, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
