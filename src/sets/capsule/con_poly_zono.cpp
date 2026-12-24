// con_poly_zono - the constrained polynomial zonotope of a capsule
//
// The sum of the segment {c + g a | |a| <= 1} and the ball of radius r. The ball has the generators
// r I on n factors and the constraint sum a_j^2 - b / 2 = 1 / 2 with one more factor b. The factors
// of the sum are the segment's, the ball's n, then b. Not a batch.
//
// Syntax:
//           ConPolyZono cPZ = C.con_poly_zono();
//
// Inputs:
//           C - a capsule of dimension n, not a batch
//
// Outputs:
//           cPZ - the same set; an empty capsule is Error::empty_set
//
// Guarantee: exact
//
// See also: zonotope, Ellipsoid::con_poly_zono

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@capsule/conPolyZono.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises if the inputs of Capsule::con_poly_zono are wrong.
void aux_check_inputs(const Capsule &self) {
    if (self.is_empty()) {
        CORA_FAIL(Error::empty_set, "the capsule is empty");
    }
    if (self.c().ndim() != 1) {
        CORA_FAIL(Error::not_supported, "it supports a single capsule, not a batch");
    }
}

/// The ball {G a | sum a_j^2 <= 1} of the generator rows G (n, n) around the origin.
ConPolyZono aux_ball(const Tensor &G) {
    const std::size_t n = std::size_t(G.shape()[0]);
    Exponents E(n, std::vector<int>(n + 1, 0)), EC(n + 1, std::vector<int>(n + 1, 0));
    std::vector<double> a(n + 1, 1.0);
    for (std::size_t j = 0; j < n; ++j) {
        E[j][j] = 1;
        EC[j][j] = 2;
    }
    EC[n][n] = 1;
    a[n] = -0.5;
    const int64_t m = int64_t(n);
    return {G.zeros_like({m}),
            G,
            E,
            Tensor::like(G, a, {1, m + 1}),
            Tensor::like(G, {0.5}, {1}),
            EC,
            G.zeros_like({0, m}),
            PolyZonotope::fresh_ids(m + 1)};
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConPolyZono Capsule::con_poly_zono() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. the segment on a factor of its own
    const ConPolyZono segment = Zonotope(c_, g_.expand_dims(-2)).con_poly_zono();
    // 2. plus the ball
    return segment.plus(aux_ball(rc().multiply(c_.eye_like(dim()))));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
