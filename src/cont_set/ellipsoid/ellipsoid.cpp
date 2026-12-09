// ellipsoid - the constructors of an ellipsoid, checked
//
//           E = {x | (x - q)' Q^+ (x - q) <= 1}
//
// The center q and the shape matrix Q, symmetric and positive semidefinite; Q singular is
// degenerate, Q = 0 a point. The center comes first, as in every set. tol is kept as the tolerance
// of the object, it relaxes the symmetry and rank decisions of its operations. The empty ellipsoid
// is Ellipsoid::empty(n), flagged in the mask.
//
// Syntax:
//           Ellipsoid E(Q);
//           Ellipsoid E(Q, tol);
//           Ellipsoid E(q, Q);
//           Ellipsoid E(q, Q, tol);
//           Ellipsoid E(I);
//           Ellipsoid E(Z);
//           Ellipsoid E(P);
//           Ellipsoid E(C);
//           Ellipsoid E(poly);
//           Ellipsoid E = Ellipsoid::empty(n);
//           Ellipsoid E = Ellipsoid::origin(n);
//
// Inputs:
//           q - center (batch..., n), finite; default 0
//           Q - shape matrix (batch..., n, n), finite, symmetric and positive semidefinite up to
//             tol
//           tol - bound of the asymmetry and of the negative eigenvalues of Q; optional, default:
//             the repository tolerance
//           I - an interval of dimension n, with a method: conversions.cpp
//           Z - a zonotope of dimension n, with a method: conversions.cpp
//           P - a bounded polytope of dimension n, with a method: conversions.cpp
//           C - a capsule of dimension n, with a method: conversions.cpp
//           poly - a polynomial zonotope of dimension n
//           n - the dimension
//
// Outputs:
//           E - the ellipsoid with center q and shape matrix Q; the one that contains I, Z or P, or
//             the one of C; the empty ellipsoid; the point ellipsoid {0}
//
// See also: empty, origin, conversions, Interval::ellipsoid, Zonotope::ellipsoid
//
// References:
//    [1] A. A. Kurzhanskiy, P. Varaiya. "Ellipsoidal toolbox (ET)", CDC 2006, pp. 1498-1503.
//    [2] V. Gassmann, M. Althoff. "Scalable zonotope-ellipsoid conversions using the Euclidean
//        zonotope norm", ACC 2020.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann, Matthias Althoff
// CORA: contSet/@ellipsoid/ellipsoid.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/cont_set/cont_set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "global/format.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The zero center (..., n) of a shape matrix (..., n, n); Q itself if it is no matrix.
Tensor aux_default_center(const Tensor &Q) {
    if (!Q.defined() || Q.ndim() < 2) {
        return Q;
    }
    const Shape shape(std::vector<int64_t>(Q.shape().begin(), Q.shape().end() - 1));
    return Q.zeros_like(shape);
}

/// Whether every entry of t is finite.
bool aux_finite(const Tensor &t) {
    if (t.numel() == 0) {
        return true;
    }
    return t.detach().isfinite().sum().item() == double(t.numel());
}

/// Why the data are no ellipsoid, if they are none.
void aux_check_inputs(const Tensor &q, const Tensor &Q, double tol) {
    const auto fail = [](const std::string &text) {
        CORA_FAIL(Error::wrong_input_in_constructor, "Ellipsoid: " + text);
    };
    if (Q.ndim() < 2) {
        return fail("the shape matrix must be a matrix (..., n, n)");
    }
    // the center is a vector (..., n): one axis fewer than Q, so swapped arguments fail here
    if (q.ndim() != Q.ndim() - 1) {
        return fail("the center must be a vector (..., n) and the shape matrix (..., n, n), "
                    "the center first; got the shapes " +
                    shape_text(q.shape()) + " and " + shape_text(Q.shape()));
    }
    const int64_t rows = Q.size(-2), cols = Q.size(-1);
    // the remaining checks are the shape and the finiteness checks
    if (!aux_finite(Q) || !aux_finite(q)) {
        return fail("the entries must be finite");
    }
    if (rows != cols) {
        return fail("The shape matrix needs to be a square matrix.");
    }
    if (q.size(-1) != rows) {
        return fail("Dimensions of the shape matrix and center are different.");
    }
    const std::vector<int64_t> q_batch(q.shape().begin(), q.shape().end() - 1),
        Q_batch(Q.shape().begin(), Q.shape().end() - 2);
    if (q_batch != Q_batch) {
        return fail("the shape matrix and the center must have one batch shape");
    }
    if (Q.numel() == 0) {
        return;
    }
    // symmetric up to tol and no eigenvalue below -tol
    const bool symmetric = within_tol(Q, Q.matrix_transpose(), tol).min().item() != 0.0;
    if (!symmetric || Q.eigh().first.min().item() < -tol) {
        return fail("The shape matrix needs to be positive semidefinite/symmetric.");
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the center or the shape matrix is no tensor, the tolerance is negative, or the matrix
/// is no shape matrix.
void aux_check_constructor(const Tensor &q, const Tensor &Q, const Tol &tol) {
    if (!(Q.defined() && q.defined())) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("Ellipsoid: the shape matrix and the center must be tensors"));
    }
    check_tol(tol, Q.dtype(), "Ellipsoid");
    aux_check_inputs(q, Q, resolve_tol(tol, Q.dtype()));
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Constructors ------------------------------------------------------------------------------------

Ellipsoid::Ellipsoid(Tensor q, Tensor Q, Tol tol)
    : ContSet(kClassId), Q_(std::move(Q)), q_(std::move(q)), tol_(0.0) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_constructor(q_, Q_, tol);
    }

    // 1. tolerance
    tol_ = resolve_tol(tol, Q_.dtype());
}

Ellipsoid::Ellipsoid(const Tensor &Q, Tol tol) : Ellipsoid(aux_default_center(Q), Q, tol) {}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
