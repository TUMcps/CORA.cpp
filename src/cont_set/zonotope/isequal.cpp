// isequal - whether a zonotope equals a zonotope, a box or a point, up to a tolerance
//
// The centers agree as within_tol, and so do the generators after compact "all" (up to order and
// sign). A different dimension gives false. Not a batch.
//
// Syntax:
//           res = Z.isequal(S);
//           res = Z.isequal(S, tol);
//           res = Z.isequal(I);
//           res = Z.isequal(I, tol);
//           res = Z.isequal(p);
//           res = Z.isequal(p, tol);
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch
//           S - a zonotope
//           I - a box
//           p - a point (n)
//           tol - how far the entries may differ; default: the repository tolerance
//             (docs/architecture.md)
//
// Outputs:
//           res - whether the two sets are the same
//
// See also: compact, contains

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@zonotope/isequal.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/private/priv.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the columns of A and B (n x m each, row-major) agree up to order and sign: each column
/// of A takes the first unused column of B that equals it or its negative.
bool aux_same_columns(const std::vector<double> &A, const std::vector<double> &B, int64_t n,
                      int64_t m, double tol) {
    std::vector<bool> used(m, false);
    const auto agree = [&](int64_t i, int64_t j, double sign) {
        for (int64_t r = 0; r < n; ++r) {
            if (!within_tol(A[r * m + i], sign * B[r * m + j], tol)) {
                return false;
            }
        }
        return true;
    };
    for (int64_t i = 0; i < m; ++i) {
        bool found = false;
        for (int64_t j = 0; j < m && !found; ++j) {
            if (!used[j] && (agree(i, j, 1.0) || agree(i, j, -1.0))) {
                found = used[j] = true;
            }
        }
        if (!found) {
            return false;
        }
    }
    return true;
}

/// Whether the zonotopes are equal up to tol.
bool aux_isequal(const Zonotope &Z, const Zonotope &S, double tol) {
    const HostZonotope a = priv_host_zonotope(Z.compact("all", tol)),
                       b = priv_host_zonotope(S.compact("all", tol));
    for (int64_t i = 0; i < Z.dim(); ++i) {
        if (!within_tol(a.c[i], b.c[i], tol)) {
            return false;
        }
    }
    return a.m == b.m && aux_same_columns(a.G, b.G, a.n, a.m, tol);
}

/// Raises if the call is refused: a batch (the generators are compared one set at a time).
void aux_check_inputs(const Tensor &c, const Tensor &c2, const char *operation) {
    if (c.ndim() != 2 || c2.ndim() != 2) {
        CORA_FAIL(Error::not_supported, std::string(operation) + ": " +
                                            (std::string("it supports a single zonotope, not a "
                                                         "batch")));
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::isequal are wrong.
void aux_check_inputs(const Tol &tol_arg, const Tensor &c, const Zonotope &S) {
    check_tol(tol_arg, c.dtype(), "isequal");
    aux_check_inputs(c.expand_dims(-1), S.center().expand_dims(-1), "isequal");
}

/// Raises if the inputs of Zonotope::isequal are wrong.
void aux_check_inputs(const Tol &tol_arg, const Tensor &c, const Interval &I) {
    check_tol(tol_arg, c.dtype(), "isequal");
    aux_check_inputs(c.expand_dims(-1), I.inf().expand_dims(-1), "isequal");
}

/// Raises if the inputs of Zonotope::isequal are wrong.
void aux_check_inputs(const Tol &tol_arg, const Tensor &c, const Tensor &p) {
    check_tol(tol_arg, c.dtype(), "isequal");
    if (!(p.ndim() == 1)) {
        CORA_FAIL(Error::dimension_mismatch, std::string("isequal: a point must be a vector (n)"));
    }
    aux_check_inputs(c.expand_dims(-1), p.expand_dims(-1), "isequal");
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool Zonotope::isequal(const Zonotope &S, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol_arg, c_, S);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, c_.dtype());
    // 2. equal: the same dimension, and the same center and generators
    return S.dim() == dim() && aux_isequal(*this, S, tol);
}

bool Zonotope::isequal(const Interval &I, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol_arg, c_, I);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, c_.dtype());
    // 2. a box is the zonotope of its axes; the empty box is no zonotope
    return I.dim() == dim() && !I.is_empty() && aux_isequal(*this, I.zonotope(), tol);
}

bool Zonotope::isequal(const Tensor &p, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol_arg, c_, p);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, c_.dtype());
    // 2. a point is the zonotope without generators
    return p.shape()[0] == dim() && aux_isequal(*this, priv_zonotope_of_point(p), tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
