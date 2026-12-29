// is_bad_dir - which directions are bad for the Minkowski difference of two ellipsoids
//
// lambda is the largest generalized eigenvalue of Q2 against Q1, tol the least tolerance of the
// two. While the programs are checked (linprog_checked) true is proved in exact arithmetic
// (priv_exact_bad_dir).
//
// Syntax:
//           std::vector<bool> res = E1.is_bad_dir(E2, L);
//
// Inputs:
//           E2 - an ellipsoid of the dimension of E1, E1 with Q positive definite;
//           L - directions (k, n), one per row. Not a batch
//
// Outputs:
//           res - per row l: sqrt(l' Q1 l) / sqrt(l' Q2 l) > 1 / lambda + tol
//
// See also: is_bigger

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6
// Written:       04-November-2026
// Last update:   28-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/isBadDir.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "sets/ellipsoid/private/priv.h"
#include "sets/ellipsoid/private/priv_exact_shape.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::is_bad_dir are wrong.
void aux_check_inputs(const Ellipsoid &self, const Ellipsoid &E2, const Tensor &L) {
    priv_check_pair(self, E2);
    if (!(L.defined() && L.ndim() == 2 && L.shape()[1] == self.dim())) {
        CORA_FAIL(Error::wrong_value,
                  "L must have " + std::to_string(self.dim()) + " columns, one row per direction");
    }
}

/// Which rows of L are proved to be bad directions.
std::vector<bool> aux_proved(const Ellipsoid &E, const Ellipsoid &E2, const Tensor &L, double tol) {
    std::vector<bool> bad;
    bad.reserve(std::size_t(L.size(0)));
    for (int64_t k = 0; k < L.size(0); ++k) {
        bad.push_back(priv_exact_bad_dir(E, E2, L.slice(0, k, k + 1).data(), tol));
    }
    return bad;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<bool> Ellipsoid::is_bad_dir(const Ellipsoid &E2, const Tensor &L) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, E2, L);
    }

    // 1. tolerance
    const double tol = std::min(tol_, E2.tol());
    // 2. checked only with a proof
    if (linprog_checked()) {
        return aux_proved(*this, E2, L, tol);
    }
    // 3. 1 / the largest generalized eigenvalue
    const double r = 1.0 / priv_simdiag(Q_, E2.Q(), tol).second.diagonal().max().item();
    // 4. the directions as columns (n, k)
    const Tensor Lc = L.matrix_transpose();
    // 5. the first form
    const Tensor q1 = Lc.multiply(Q_.matmul(Lc)).sum(0, true);
    // 6. the second form
    const Tensor q2 = Lc.multiply(E2.Q().matmul(Lc)).sum(0, true);
    // 7. a direction is bad if their ratio is too large
    std::vector<bool> bad;
    // 8. ratio by ratio
    for (const double ratio : q1.sqrt().divide(q2.sqrt()).data()) {
        bad.push_back(ratio > r + tol);
    }
    // 9. the flags
    return bad;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
