// polytope - a polytope that encloses a polynomial zonotope
//
// Without directions: the generators with an exponent of 2 or more are enclosed by a zonotope
// (zonotope of that part), whose generators join the independent ones; what is left is
// multi-affine in the factors (all exponents 0 or 1), and a multi-affine map attains the extreme
// points of its convex hull at the corners of the box of its factors. The images of the 2^(p+q)
// corners of the p dependent and q independent factors therefore span a polytope that contains
// the set (Polytope::enclose_points, its vertices). With directions (template): for every
// direction d, normalized, the halfspaces d'x <= u and -d'x <= -l with the bounds of the support
// function by halving (method "split" with 8 halvings).
//
// Syntax:
//           P = pZ.polytope();
//           P = pZ.polytope(directions);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n; without directions at most 20 factors
//             in all after the enclosure (Error::not_supported otherwise)
//           directions - the template directions (k, n), one per row, none zero
//             (Error::wrong_value otherwise)
//
// Outputs:
//           P - a polytope that contains pZ: by its vertices, or by the 2 k halfspaces
//
// Guarantee: outer
//
// See also: zonotope, Polytope::enclose_points, support_function

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/poly_zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The most factors whose corners are enumerated (2^20 points).
constexpr int64_t kMaxCornerFactors = 20;

/// The set with its generators of an exponent >= 2 replaced by their zonotope enclosure, whose
/// center joins the center and whose generators join the independent ones: multi-affine.
PolyZonotope aux_multi_affine(const PolyZonotope &S) {
    std::vector<int64_t> high, low;
    for (std::size_t j = 0; j < S.exponents().size(); ++j) {
        const std::vector<int> &e = S.exponents()[j];
        (std::any_of(e.begin(), e.end(), [](int x) { return x > 1; }) ? high : low)
            .push_back(int64_t(j));
    }
    const Exponents &E = S.exponents();
    Exponents E_high, E_low;
    for (int64_t j : high) {
        E_high.push_back(E[std::size_t(j)]);
    }
    for (int64_t j : low) {
        E_low.push_back(E[std::size_t(j)]);
    }
    // the zonotope enclosure of the part of higher exponents
    const Zonotope Z =
        PolyZonotope(S.center().zeros_like({S.dim()}), priv_rows(S.generators(), high),
                     S.center().zeros_like({0, S.dim()}), E_high, S.ids(), detail::Verbatim{})
            .zonotope();
    return {S.center() + Z.center(),
            priv_rows(S.generators(), low),
            Tensor::concat({S.independent_generators(), Z.generators()}, -2),
            E_low,
            S.ids(),
            detail::Verbatim{}};
}

/// The images of the corners of the factor box of a multi-affine set, one per row (2^(p+q), n).
Tensor aux_corner_images(const PolyZonotope &S) {
    const auto n = std::size_t(S.dim()), p = std::size_t(S.num_factors());
    const auto q = std::size_t(S.independent_generators().shape()[0]);
    const std::vector<double> c = S.center().data(), G = S.generators().data(),
                              GI = S.independent_generators().data();
    std::vector<double> points;
    for (std::size_t mask = 0; mask < (std::size_t(1) << (p + q)); ++mask) {
        std::vector<double> x = c;
        // the dependent generators at the corner: the product of the signs of their factors
        for (std::size_t j = 0; j < S.exponents().size(); ++j) {
            double m = 1.0;
            for (std::size_t k = 0; k < p; ++k) {
                m *= (S.exponents()[j][k] == 1 && ((mask >> k) & 1U) == 0) ? -1.0 : 1.0;
            }
            for (std::size_t i = 0; i < n; ++i) {
                x[i] += m * G[j * n + i];
            }
        }
        // the independent generators at the corner
        for (std::size_t l = 0; l < q; ++l) {
            const double s = ((mask >> (p + l)) & 1U) == 0 ? -1.0 : 1.0;
            for (std::size_t i = 0; i < n; ++i) {
                x[i] += s * GI[l * n + i];
            }
        }
        points.insert(points.end(), x.begin(), x.end());
    }
    return Tensor::like(S.center(), points, {int64_t(points.size() / n), int64_t(n)});
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the directions are not (k, n) rows without a zero one.
void aux_check_inputs(const PolyZonotope &S, const Tensor &directions) {
    if (!(directions.ndim() == 2 && directions.shape()[1] == S.dim())) {
        CORA_FAIL(Error::wrong_value, "the directions must be rows (k, n) of the dimension");
    }
    const std::vector<double> norm = directions.abs().sum(-1).data();
    if (!(std::all_of(norm.begin(), norm.end(), [](double v) { return v > 0.0; }))) {
        CORA_FAIL(Error::wrong_value, "a direction must not be zero");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope PolyZonotope::polytope() const {
    // check inputs
    InputChecks checks;

    // 1. the multi-affine set that contains this one
    const PolyZonotope M = aux_multi_affine(*this);
    // 2. the corners of its factors are few enough to enumerate
    if (M.num_factors() + M.independent_generators().shape()[0] > kMaxCornerFactors) {
        CORA_FAIL(Error::not_supported, "the vertex enclosure enumerates 2^(p+q) corners, "
                                        "at most 2^20: use the template directions");
    }
    // 3. the polytope of the images of the corners
    return Polytope::enclose_points(aux_corner_images(M));
}

Polytope PolyZonotope::polytope(const Tensor &directions) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, directions);
    }

    // 1. the directions normalized, one per row
    const Tensor D = directions.divide(directions.square().sum(-1, true).sqrt());
    // 2. the upper and the lower bounds of the set
    std::vector<double> upper, lower;
    // 3. the bounds direction by direction, by splitting
    for (int64_t k = 0; k < D.shape()[0]; ++k) {
        const Tensor d = D.slice(0, k, k + 1).reshape({dim()});
        upper.push_back(priv_support_bound(*this, d, "split"));
        lower.push_back(priv_support_bound(*this, -d, "split"));
    }
    // 4. the halfspaces d'x <= u and -d'x <= l', the offsets like the center
    const Tensor b = Tensor::concat(
        {Tensor::like(c_, upper, {D.shape()[0]}), Tensor::like(c_, lower, {D.shape()[0]})}, 0);
    // 5. the polytope of the 2 k halfspaces
    return {Tensor::concat({D, -D}, 0), b};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
