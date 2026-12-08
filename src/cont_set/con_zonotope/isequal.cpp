// isequal - whether a constrained zonotope equals a set
//
// Two empty sets are equal and an empty and a nonempty set are not. Two points are equal if they
// agree. Two sets are equal if their centers agree and the columns of [G; A] and of [A b] agree up
// to their order, else if each contains the vertex candidates of the other (points of the set that
// include its vertices). A zonotope or a box equals a set without constraints that is that
// zonotope. A different dimension is false. Not a batch.
//
// Syntax:
//           res = cz.isequal(S);
//           res = cz.isequal(S, tol);
//           res = cz.isequal(Z);
//           res = cz.isequal(Z, tol);
//           res = cz.isequal(I);
//           res = cz.isequal(I, tol);
//
// Inputs:
//           cz - constrained zonotope
//           S - constrained zonotope
//           Z - zonotope
//           I - box
//           tol - what counts as equal (as within_tol); default: the repository tolerance
//
// Outputs:
//           res - true if both sets are equal
//
// See also: contains, Zonotope::isequal

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@conZonotope/isequal.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_zonotope/private/priv.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Comparisons -------------------------------------------------------------------------------------

/// Whether the columns of M1 and M2 (r x k each) agree up to order: each column of M1 takes the
/// first unused column of M2 that equals it.
bool aux_same_columns(const Tensor &M1, const Tensor &M2, double tol) {
    if (M1.shape() != M2.shape()) {
        return false;
    }
    const int64_t rows = M1.shape()[0], cols = M1.shape()[1];
    const std::vector<double> a = M1.data(), b = M2.data();
    std::vector<bool> used(std::size_t(cols), false);
    for (int64_t i = 0; i < cols; ++i) {
        bool found = false;
        for (int64_t j = 0; j < cols && !found; ++j) {
            bool equal = !used[j];
            for (int64_t r = 0; equal && r < rows; ++r) {
                equal = within_tol(a[r * cols + i], b[r * cols + j], tol);
            }
            if (equal) {
                found = used[j] = true;
            }
        }
        if (!found) {
            return false;
        }
    }
    return true;
}

/// Whether all points of P (n, K) are in the set up to tol; the empty list is.
bool aux_holds(const ConZonotope &cz, const Tensor &P, double tol) {
    return P.shape().back() == 0 || cz.contains(P.matrix_transpose(), "exact", tol).all();
}

/// Whether two single nonempty sets of one dimension are equal.
bool aux_equal(const ConZonotope &cz, const ConZonotope &S, double tol) {
    const Interval box = cz.interval(), box_S = S.interval();
    const bool point = box.representsa("point", tol), point_S = box_S.representsa("point", tol);
    if (point || point_S) {
        return point && point_S && within_tol(box.inf(), box_S.inf(), tol).min().item() == 1.0;
    }
    if (within_tol(cz.c().expand_dims(-1), S.c().expand_dims(-1), tol).min().item() == 1.0 &&
        aux_same_columns(Tensor::concat({cz.generators().matrix_transpose(), cz.A()}, -2),
                         Tensor::concat({S.generators().matrix_transpose(), S.A()}, -2), tol) &&
        aux_same_columns(Tensor::concat({cz.A(), priv_b_column(cz)}, -1),
                         Tensor::concat({S.A(), priv_b_column(S)}, -1), tol)) {
        return true;
    }
    return aux_holds(S, priv_vertex_candidates(cz), tol) &&
           aux_holds(cz, priv_vertex_candidates(S), tol);
}


// The answer --------------------------------------------------------------------------------------

/// Raises if two sets are refused: a batch (a linear program per set).
void aux_check_inputs(const ConZonotope &cz, const ConZonotope &S) {
    if (cz.c().ndim() == 1 && S.c().ndim() == 1) {
        return;
    }
    CORA_FAIL(Error::not_supported, std::string("isequal: it supports single sets, not a batch"));
}

/// The answer for two checked sets: a different dimension is false, empty sets are equal only to
/// each other.
bool aux_isequal(const ConZonotope &cz, const ConZonotope &S, double tol) {
    if (S.dim() != cz.dim()) {
        return false;
    }
    const bool empty = priv_is_empty(priv_host_con_zonotope(cz)),
               empty_S = priv_is_empty(priv_host_con_zonotope(S));
    if (empty || empty_S) {
        return empty && empty_S;
    }
    return aux_equal(cz, S, tol);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::isequal are wrong.
void aux_check_inputs(const ConZonotope &self, const Tol &tol, const Tensor &c,
                      const ConZonotope &S) {
    check_tol(tol, c.dtype(), "isequal");
    aux_check_inputs(self, S);
}

/// Raises if the inputs of ConZonotope::isequal are wrong.
void aux_check_inputs(const Tol &tol, const Tensor &c, const Zonotope &Z) {
    check_tol(tol, c.dtype(), "isequal");
    if (!(c.ndim() == 1 && Z.center().ndim() == 1)) {
        CORA_FAIL(Error::not_supported,
                  std::string("isequal: it supports single sets, not a batch"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool ConZonotope::isequal(const ConZonotope &S, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol, c_, S);
    }

    // 1. tolerance
    const double tol_value = resolve_tol(tol, c_.dtype());

    // 2. compare
    return aux_isequal(*this, S, tol_value);
}

bool ConZonotope::isequal(const Zonotope &Z, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol, c_, Z);
    }

    // 1. tolerance
    const double tol_value = resolve_tol(tol, c_.dtype());

    // 2. a zonotope equals a set that has no constraints and is that zonotope
    return Z.dim() == dim() && !priv_is_empty(priv_host_con_zonotope(*this)) && A().numel() == 0 &&
           Zonotope(c_, G_).isequal(Z, tol_value);
}

bool ConZonotope::isequal(const Interval &I, Tol tol) const {
    // check inputs
    InputChecks checks;

    // 1. an empty box is equal to an empty set only
    if (I.is_empty()) {
        return priv_is_empty(priv_host_con_zonotope(*this));
    }
    // 2. as a zonotope
    return isequal(I.zonotope(), tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
