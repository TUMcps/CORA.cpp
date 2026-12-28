// convex_hull - the convex hull of two spectrahedral shadows
//
// The cones of S1 x {1} and S2 x {1} are added and cut at height 1. The cone of a set is
// { s x | s >= 0 }: its inequality is s A_0 + sum beta_j A_j >= 0 for the points s c + G' beta. For
// s = 0 that would let a set without bounds add its directions, so a free t and the matrix
// [t, w'; w, s I] >= 0 for the point w make w = 0 there. The hull is exact for empty sets too.
//
// Syntax:
//           SpectraShadow R = S1.convex_hull(S2);
//
// Inputs:
//           S1 - a spectrahedral shadow of dimension n
//           S2 - a spectrahedral shadow of dimension n
//
// Outputs:
//           R - the convex hull of the union
//
// Guarantee: exact
//
// See also: unite, enclose

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/convHull_.m
// CORALean: ContSet/SpectraShadow/Float/Operations/ConvHull.lean
// CORALean: ContSet/SpectraShadow/Float/Operations/Cone.lean
// CORALean: ContSet/SpectraShadow/Float/Operations/ArrowMat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/set.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "sets/spectra_shadow/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The matrices [t, w'; w, s I] of the numbers s (r) and t (r) and the points w, the rows of W.
Tensor aux_arrow(const Tensor &s, const Tensor &t, const Tensor &W) {
    const int64_t r = W.size(0), n = W.size(1);
    const Tensor w = W.expand_dims(-1);
    const Tensor diagonal = s.reshape({r, 1, 1}).multiply(W.eye_like(n).expand_dims(0));
    return Tensor::concat({Tensor::concat({t.reshape({r, 1, 1}), w.matrix_transpose()}, 2),
                           Tensor::concat({w, diagonal}, 2)},
                          1);
}

/// The cone { s x | x in S, s >= 0 } with the variables (s, beta, t).
SpectraShadow aux_cone(const SpectraShadow &S) {
    const int64_t n = S.dim(), m = S.num_generators();
    const Tensor &c = S.c();
    const Tensor one = c.full_like({1}, 1.0), zero = c.zeros_like({1, n});
    // the points of the constant matrix, of s, beta and t
    const Tensor points = Tensor::concat({zero, c.expand_dims(0), S.generators(), zero}, 0);
    const Tensor s = Tensor::concat({c.zeros_like({1}), one, c.zeros_like({m + 1})}, 0);
    const Tensor t = Tensor::concat({c.zeros_like({m + 2}), one}, 0);
    // the inequality with A_0 on s
    const Tensor none = S.A().zeros_like({1, S.A().size(1), S.A().size(1)});
    const Tensor A = Tensor::concat({none, S.A(), none}, 0);
    return SpectraShadow(priv_blocks({A, aux_arrow(s, t, points)}), c.zeros_like(),
                         points.slice(0, 1, m + 3));
}

/// The first n dimensions.
std::vector<int64_t> aux_first(std::size_t n) {
    std::vector<int64_t> dims(n);
    std::iota(dims.begin(), dims.end(), 0);
    return dims;
}

/// The points (x, 1) for all x of the dimension of c.
SpectraShadow aux_hyperplane(const Tensor &c) {
    const int64_t n = c.size(0);
    return SpectraShadow(c.zeros_like({n + 1, 1, 1}),
                         Tensor::concat({c.zeros_like(), c.full_like({1}, 1.0)}, 0),
                         Tensor::concat({c.eye_like(n), c.zeros_like({n, 1})}, 1));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the sets have different dimensions.
void aux_check_inputs(int64_t n, int64_t other) {
    if (n != other) {
        CORA_FAIL(Error::dimension_mismatch, "the sets have the dimensions " + std::to_string(n) +
                                                 " and " + std::to_string(other));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

SpectraShadow SpectraShadow::convex_hull(const SpectraShadow &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dim(), S.dim());
    }

    // 1. both sets at height 1
    const Tensor one = c_.full_like({1}, 1.0);
    const SpectraShadow height(priv_equalities(one, one.expand_dims(0)));
    // 2. the sum of their cones
    const SpectraShadow cones = aux_cone(cart_prod(height)).plus(aux_cone(S.cart_prod(height)));
    // 3. cut at height 1
    const SpectraShadow cut = cones.intersect(aux_hyperplane(c_));
    // 4. without the height
    return cut.project(aux_first(std::size_t(dim()))).as<SpectraShadow>();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
