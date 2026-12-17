// lmink_diff - ellipsoids for the Minkowski difference of two ellipsoids in given directions
//
// For each direction l (normalized), the ellipsoid that touches E1 - E2 in l, with the center
// q1 - q2 and the shape Q: "outer" (Q1^(1/2) - T Q2^(1/2))' (Q1^(1/2) - T Q2^(1/2)), T the
// orthogonal matrix that turns Q2^(1/2) l to the direction of Q1^(1/2) l; "inner"
// (1 - 1/p) Q1 + (1 - p) Q2 with p = sqrt(l' Q1 l) / sqrt(l' Q2 l). A bad direction (is_bad_dir) is
// Error::wrong_value. The intersection of the outer ellipsoids over all directions contains the
// difference, the first inner one lies in it.
//
// Syntax:
//           std::vector<Ellipsoid> E = E1.lmink_diff(E2, L);
//           std::vector<Ellipsoid> E = E1.lmink_diff(E2, L, method);
//
// Inputs:
//           E1 - ellipsoid of dimension n, single, not empty, Q positive definite
//           E2 - ellipsoid of dimension n, single, not empty
//           L - directions (k, n), one per row, none of them bad
//           method - which ellipsoids are returned (optional):
//             "outer" (default)   each contains the difference
//             "inner"             each lies in the difference
//
// Outputs:
//           E - the ellipsoid of every direction, in the order of the rows of L
//
// Guarantee: outer
//
// See also: mink_diff, is_bad_dir, lplus
//
// References:
//    [1] A. A. Kurzhanskiy, P. Varaiya. "Ellipsoidal Toolbox (ET)", CDC 2006, pp. 1498-1503.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/private/priv_lminkDiff.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "sets/ellipsoid/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The symmetric square root of the positive semidefinite Q.
Tensor aux_root(const Tensor &Q) {
    const auto eig = Q.eigh();
    return eig.second.multiply(eig.first.maximum(0.0).sqrt().matrix_transpose())
        .matmul(eig.second.matrix_transpose());
}

/// The shape of the ellipsoid that holds the difference in the unit direction l (n, 1).
Tensor aux_outer_shape(const Ellipsoid &E1, const Ellipsoid &E2, const Tensor &l) {
    const Tensor R1 = aux_root(E1.Q()), R2 = aux_root(E2.Q());
    const Tensor difference = R1 - priv_vecalign(R1.matmul(l), R2.matmul(l)).matmul(R2);
    return difference.matrix_transpose().matmul(difference);
}

/// The shape of the ellipsoid in the difference in the unit direction l (n, 1).
Tensor aux_inner_shape(const Ellipsoid &E1, const Ellipsoid &E2, const Tensor &l) {
    const double s1 = l.matrix_transpose().matmul(E1.Q()).matmul(l).sqrt().item();
    const double s2 = l.matrix_transpose().matmul(E2.Q()).matmul(l).sqrt().item();
    const double p = s1 / s2;
    return E1.Q() * (1.0 - 1.0 / p) + E2.Q() * (1.0 - p);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::lmink_diff are wrong.
void aux_check_inputs(const Ellipsoid &self, const Ellipsoid &E2, const Tensor &L,
                      const std::string &method) {
    if (!(method == "outer" || method == "inner")) {
        CORA_FAIL(Error::wrong_value,
                  "the method must be 'outer' or 'inner', got '" + method + "'");
    }
    priv_check_pair(self, E2);
    if (!(L.defined() && L.ndim() == 2 && L.shape()[1] == self.dim())) {
        CORA_FAIL(Error::wrong_value,
                  "L must have " + std::to_string(self.dim()) + " columns, one row per direction");
    }
    const std::vector<bool> bad = self.is_bad_dir(E2, L);
    if (std::any_of(bad.begin(), bad.end(), [](bool b) { return b; })) {
        CORA_FAIL(Error::wrong_value, std::string("L contains a bad direction (see is_bad_dir)"));
    }
}

/// The ellipsoid of each row l of the unit directions around the center.
std::vector<Ellipsoid> aux_per_direction(const Ellipsoid &E1, const Ellipsoid &E2,
                                         const Tensor &unit, const Tensor &center,
                                         const std::string &method) {
    std::vector<Ellipsoid> out;
    out.reserve(std::size_t(unit.shape()[0]));
    for (int64_t i = 0; i < unit.shape()[0]; ++i) {
        const Tensor l = unit.slice(0, i, i + 1).matrix_transpose();
        out.emplace_back(
            center, method == "outer" ? aux_outer_shape(E1, E2, l) : aux_inner_shape(E1, E2, l),
            std::min(E1.tol(), E2.tol()));
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Ellipsoid> Ellipsoid::lmink_diff(const Ellipsoid &E2, const Tensor &L,
                                             const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, E2, L, method);
    }

    // 1. the directions normalized
    const Tensor unit = L.divide(L.vector_norm(Tensor::Norm::two, -1, true));
    // 2. the ellipsoid of each direction, around the center of the difference
    return aux_per_direction(*this, E2, unit, q_ - E2.q(), method);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
