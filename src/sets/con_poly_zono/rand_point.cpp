// rand_point - random points of a constrained polynomial zonotope
//
// The factors a in [-1, 1]^p must satisfy the constraints h(a) = sum_j A(:, j) a^EC_j - b = 0. Of
// the type "standard" a uniform factor vector is moved onto the constraints by Gauss-Newton steps
// of least norm, clipped to the box, and the independent factors are uniform. Of the type "extreme"
// the dependent part is minimized along a random direction d by projected gradient steps on the
// constraints, from a uniform point, and the independent part is the vertex of its zonotope that is
// least along d. A start that does not reach the constraints is replaced by another one; after 10 N
// of them the points found are returned, fewer than N, or none for a set that seems to be empty.
// Every point satisfies the constraints up to 1e-10 relative to them; while the programs are
// checked (linprog_checked) this and the point are verified in exact arithmetic
// (priv_factors_proved).
//
// Syntax:
//           P = cPZ.rand_point(N);
//           P = cPZ.rand_point(N, type);
//           P = cPZ.rand_point(N, type, rng);
//
// Inputs:
//           cPZ - a constrained polynomial zonotope of dimension n
//           N - the number of points
//           type - "standard" (default) or "extreme"; "all" is not supported
//           rng - the random generator; default: a fresh Rng(kSeed)
//
// Outputs:
//           P - the points (N, n), one per row, fewer rows if no more were found
//
// See also: cont_set.h, PolyZonotope::rand_point

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/cont_set/cont_set.h"
#include "sets/con_poly_zono/private/priv.h"
#include "sets/cont_set/private/priv_require_proved.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Up to N points of the type, at most 10 N starts, checked to be points of the set.
Tensor aux_points(const ConPolyZono &S, int64_t N, bool extreme, Rng &rng) {
    const RandomFactors r = priv_rand_factors(S, N, extreme, rng);
    priv_require_proved([&] { return priv_factors_proved(S, r); });
    return Tensor::like(S.c(), r.points, {int64_t(r.factors.size()), S.dim()});
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor ConPolyZono::rand_point_impl(int64_t num_samples, Rng &rng) const {
    // 1. points of the interior of the factor box, moved onto the constraints
    return aux_points(*this, num_samples, false, rng);
}

Tensor ConPolyZono::rand_point_type_impl(int64_t num_samples, const std::string &type,
                                         Rng &rng) const {
    // 1. "extreme" is the only other type
    if (type != "extreme") {
        return ContSet::rand_point_type_impl(num_samples, type, rng);
    }
    // 2. points that minimize random directions
    return aux_points(*this, num_samples, true, rng);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
