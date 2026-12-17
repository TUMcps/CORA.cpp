// poly_zonotope - a polynomial zonotope that contains an ellipsoid
//
// The ball is parametrized by the radius r in [0, 1] and the angles phi_1, ..., phi_{n-1} in
// [0, 2 pi] of the spherical coordinates, b_i = r sin(phi_1) ... sin(phi_{i-1}) cos(phi_i), as
// Taylor models of order 10; the ellipsoid is q + G b with G = U sqrt(D) (Q = U D U'). The
// remainders of the Taylor models become independent generators, so the set contains the ellipsoid.
//
// Syntax:
//           PolyZonotope pZ = E.poly_zonotope();
//           PolyZonotope pZ(E);
//
// Inputs:
//           E - ellipsoid of dimension n, single and not empty
//
// Outputs:
//           pZ - the polynomial zonotope
//
// Guarantee: outer
//
// See also: con_poly_zono, level_set, Taylm::poly_zonotope

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/polyZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/taylm/taylm.h"
#include "sets/ellipsoid/private/priv.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Spherical coordinates ---------------------------------------------------------------------------

/// The Taylor models of the point of the unit ball b_i = r sin(phi_1) ... sin(phi_{i-1}) cos(phi_i)
/// (the last coordinate has no cosine), r = v[0] and phi_i = v[i], in n variables.
std::vector<Taylm> aux_ball(const std::vector<Taylm> &v) {
    const std::size_t n = v.size();
    std::vector<Taylm> b(n, v[0]);
    for (std::size_t i = 1; i < n; ++i) {
        // the angle i splits the remaining coordinates into cosine and sine parts
        const Taylm c = v[i].cos(), s = v[i].sin();
        b[i - 1] = b[i - 1] * c;
        for (std::size_t j = i; j < n; ++j) {
            b[j] = b[j] * s;
        }
    }
    return b;
}


// Models ------------------------------------------------------------------------------------------

/// The Taylor models (order 10) of r in [0, 1] and the n - 1 angles in [0, 2 pi].
std::vector<Taylm> aux_variables(const Tensor &like, int64_t n) {
    std::vector<double> lo(std::size_t(n), 0.0), hi(std::size_t(n), 2.0 * std::numbers::pi);
    hi[0] = 1.0;
    return Taylm::from_interval(Interval(Tensor::like(like, lo, {n}), Tensor::like(like, hi, {n})),
                                10);
}

/// The models of q + G b, coordinate by coordinate, for the models b of the unit ball.
std::vector<Taylm> aux_image(const Ellipsoid &E, const std::vector<Taylm> &b) {
    const int64_t n = E.dim();
    const std::vector<double> G = priv_generator_columns(E.Q()).data(), c = E.q().data();
    std::vector<Taylm> x;
    for (int64_t i = 0; i < n; ++i) {
        Taylm xi = Taylm::constant(c[std::size_t(i)], n, 10);
        for (int64_t j = 0; j < n; ++j) {
            xi = xi + b[std::size_t(j)].times(G[std::size_t(i * n + j)]);
        }
        x.push_back(xi);
    }
    return x;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::poly_zonotope are wrong.
void aux_check_inputs(const Ellipsoid &self) {
    if (!(!priv_is_empty(self))) {
        CORA_FAIL(Error::empty_set, std::string("the ellipsoid is empty"));
    }
    priv_check_unbatched(self);
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope Ellipsoid::poly_zonotope() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. the unit ball in the spherical coordinates
    const std::vector<Taylm> b = aux_ball(aux_variables(Q_, dim()));
    // 2. the ellipsoid q + G b, coordinate by coordinate
    const std::vector<Taylm> x = aux_image(*this, b);
    // 3. the polynomial zonotope of the models
    return Taylm::poly_zonotope(x);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
