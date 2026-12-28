// priv_halder_weight - how the shapes weigh in Halder's enclosure of a sum of two ellipsoids
//
// The ellipsoid of shape (1 + 1/b) Q1 + (1 + b) Q2 holds the sum for every b > 0; Halder's b is the
// fixed point of a map of the eigenvalues of Q1^-1 Q2.
//
// Syntax:
//           double b = priv_halder_weight(Q1, Q2, tol);
//
// Inputs:
//           Q1 - shape matrix of the first ellipsoid (n, n), positive definite
//           Q2 - shape matrix of the second ellipsoid (n, n)
//           tol - tolerance of the fixed point and of the diagonalization
//
// Outputs:
//           b - the weight, positive
//
// See also: priv.h, Ellipsoid::plus
//
// References:
//    [1] A. Halder. "On the parameterized computation of minimum volume outer ellipsoid of
//        Minkowski sum of ellipsoids", CDC 2018.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/private/priv_plusEllipsoidOA_halder.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "sets/ellipsoid/private/priv.h"

#include <cmath>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The next weight from beta and the eigenvalues l of Q1^-1 Q2.
double aux_next(const std::vector<double> &l, double beta) {
    double numerator = 0.0, denominator = 0.0;
    for (const double li : l) {
        numerator += 1.0 / (1.0 + beta * li);
        denominator += li / (1.0 + beta * li);
    }
    return std::sqrt(numerator / denominator);
}

/// The fixed point of aux_next, from 1/2 on, up to tol; an error if it is not reached.
double aux_fixed_point(const std::vector<double> &l, double tol) {
    double beta = 0.5;
    for (int step = 0; step <= numerics::kFixedPointSteps; ++step) {
        const double next = aux_next(l, beta);
        if (within_tol(beta, next, tol)) {
            return next;
        }
        beta = next;
    }
    CORA_FAIL(Error::not_supported, std::string("the fixed point of Halder did not converge"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

double priv_halder_weight(const Tensor &Q1, const Tensor &Q2, double tol) {
    // 1. the eigenvalues l of Q1^-1 Q2, from the simultaneous diagonalization
    const std::vector<double> l = priv_simdiag(Q1, Q2, tol).second.diagonal().data();
    // 2. the fixed point of the weight
    const double beta = aux_fixed_point(l, tol);
    // 3. a weight that is not positive gives no enclosure
    if (!(beta > 0.0 && !within_tol(beta, 0.0, tol))) {
        CORA_FAIL(Error::special_error, std::string("the weight of Halder is almost zero"));
    }
    // 4. the weight
    return beta;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
