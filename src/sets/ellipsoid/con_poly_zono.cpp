// con_poly_zono - the constrained polynomial zonotope of an ellipsoid
//
// The generators G = U sqrt(D) of the ellipsoid (Q = U D U') each depend on a factor of their own,
// and the constraint alpha_{n+1} / 2 ... holds the factors in the unit ball: with the extra factor
// beta = alpha_{n+1} in [-1, 1] the equation  sum_j alpha_j^2 - beta / 2 = 1 / 2  gives
// sum_j alpha_j^2 = (1 + beta) / 2 in [0, 1]. The set is exact.
//
// Syntax:
//           ConPolyZono cPZ = E.con_poly_zono();
//           ConPolyZono cPZ(E);
//
// Inputs:
//           E - ellipsoid of dimension n, single and not empty
//
// Outputs:
//           cPZ - the constrained polynomial zonotope with n + 1 factors
//
// Guarantee: exact
//
// See also: poly_zonotope, level_set

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/conPolyZono.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "sets/ellipsoid/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Data --------------------------------------------------------------------------------------------

/// The exponents of the n generators over n + 1 factors: one factor each, the last unused.
Exponents aux_generator_exponents(int64_t n) {
    Exponents E(std::size_t(n), std::vector<int>(std::size_t(n) + 1, 0));
    for (std::size_t j = 0; j < std::size_t(n); ++j) {
        E[j][j] = 1;
    }
    return E;
}

/// The exponents of the monomials beta, alpha_1^2, ..., alpha_n^2 of the constraint.
Exponents aux_constraint_exponents(int64_t n) {
    Exponents EC(std::size_t(n) + 1, std::vector<int>(std::size_t(n) + 1, 0));
    EC[0][std::size_t(n)] = 1;
    for (std::size_t j = 0; j < std::size_t(n); ++j) {
        EC[j + 1][j] = 2;
    }
    return EC;
}

/// The coefficients (1, n + 1) of the constraint sum alpha_j^2 - beta / 2 = 1 / 2.
Tensor aux_constraint_coefficients(const Tensor &like, int64_t n) {
    std::vector<double> a(std::size_t(n) + 1, 1.0);
    a[0] = -0.5;
    return Tensor::like(like, a, {1, n + 1});
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::con_poly_zono are wrong.
void aux_check_inputs(const Ellipsoid &self) {
    if (!(!priv_is_empty(self))) {
        CORA_FAIL(Error::empty_set, std::string("the ellipsoid is empty"));
    }
    priv_check_unbatched(self);
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConPolyZono Ellipsoid::con_poly_zono() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. the generators, one per row, each on a factor of its own
    const int64_t n = dim();
    const Tensor G = priv_generator_columns(Q_).matrix_transpose();
    // 2. the constraint: sum alpha_j^2 - beta / 2 = 1 / 2
    const Tensor A = aux_constraint_coefficients(Q_, n), b = Tensor::like(Q_, {0.5}, {1});
    // 3. the set
    return ConPolyZono(q_, G, aux_generator_exponents(n), A, b, aux_constraint_exponents(n),
                       Q_.zeros_like({0, n}), PolyZonotope::fresh_ids(n + 1));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
