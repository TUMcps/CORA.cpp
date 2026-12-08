// is_bad_dir - which directions are bad for the Minkowski difference of two ellipsoids
//
// lambda is the largest generalized eigenvalue of Q2 against Q1, tol the least tolerance of the
// two.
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

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/isBadDir.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/ellipsoid/private/priv.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <algorithm>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::is_bad_dir are wrong.
void aux_check_inputs(const Ellipsoid &self, const Ellipsoid &E2, const Tensor &L) {
    priv_check_pair(self, E2, "is_bad_dir");
    if (!(L.defined() && L.ndim() == 2 && L.shape()[1] == self.dim())) {
        CORA_FAIL(Error::wrong_value, "is_bad_dir: L must have " + std::to_string(self.dim()) +
                                          " columns, one row per direction");
    }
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
    // 2. 1 / the largest generalized eigenvalue
    const double r = 1.0 / priv_simdiag(Q_, E2.Q(), tol).second.diagonal().max().item();
    // 3. the directions as columns (n, k)
    const Tensor Lc = L.matrix_transpose();
    // 4. the first form
    const Tensor q1 = Lc.multiply(Q_.matmul(Lc)).sum(0, true);
    // 5. the second form
    const Tensor q2 = Lc.multiply(E2.Q().matmul(Lc)).sum(0, true);
    // 6. their ratios
    const std::vector<double> ratio = q1.sqrt().divide(q2.sqrt()).data();
    // 7. the flags
    std::vector<bool> bad;
    // 8. room
    bad.reserve(ratio.size());
    // 9. a direction is bad if too large
    for (const double x : ratio) {
        bad.push_back(x > r + tol);
    }
    // 10. the flags
    return bad;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
