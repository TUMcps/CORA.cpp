// representsa - whether a box is also a set of another type, as CORA's interval.representsa_
//
// An interval matrix (rows and columns > 1) is decided on its entries stacked into a column, as
// CORA's intervalMatrix representsa (CORA's interval refuses it). The converted set (CORA's
// second output) is not returned: use the conversions. "polygon" is refused
// (Error::not_supported), CORA's switch has no case for it. "capsule" and "ellipsoid": at most
// one coordinate has a width (CORA counts the zero widths instead, and accepts every box with
// fewer than two flat coordinates).
//
// Syntax:
//           bool res = I.representsa(type);
//           bool res = I.representsa(type, tol);
//
// Inputs:
//           type - CORA's name of a set type ("origin", "point", "emptySet", "zonotope", ...)
//           tol - width that counts as zero (as within_tol); default: the repository tolerance
//
// Outputs:
//           res - whether the set is exactly such a set; for a batch whether all members are
//
// See also: is_full_dim, is_bounded

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@interval/representsa_.m
// CORA: matrixSet/@intervalMatrix/representsa.m
// CORA: contSet/@contSet/representsa_emptyObject.m
// CORA: contSet/@contSet/representsa.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/within_tol.h"

#include "cont_set/cont_set/private/priv_set_type.h"
#include "cont_set/interval/private/priv_vec.h"
#include "global/format.h"

#include <limits>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The types that an empty interval does not represent (CORA's representsa_emptyObject).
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

/// Whether the nonempty box represents the type, by its widths and its infinite bounds.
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
    // the sets that every box is, and the one that none is
    return type != "probZonotope" && type != "emptySet";
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::representsa are wrong.
void aux_check_inputs(const std::string &type, const Tol &tol_arg, const Tensor &inf) {
    if (!(priv_is_set_type(type))) {
        CORA_FAIL(Error::wrong_value,
                  "representsa: '" + type + "' is not a type of set that CORA knows");
    }
    if (!(type != "polygon")) {
        CORA_FAIL(Error::not_supported,
                  std::string("representsa: the type 'polygon' is not supported"));
    }
    check_tol(tol_arg, inf.dtype(), "representsa");
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool Interval::representsa(const std::string &type, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(type, tol_arg, inf_);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, inf_.dtype());

    // 2. an empty box represents the types that every empty set does
    if (is_empty()) {
        return !aux_empty_is_not(type);
    }
    // 3. an interval matrix is the box of its entries
    if (elem_rank_ == 2) {
        return priv_vec(*this).representsa(type, tol);
    }
    // 4. the type decided by widths and infinite bounds
    return aux_by_type(*this, type, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
