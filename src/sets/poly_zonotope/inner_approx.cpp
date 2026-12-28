// inner_approx - zonotopes whose union lies in a polynomial zonotope
//
// The dependent factors' domain [-1, 1]^p is bisected. For a piece X the box of its values (the
// natural interval extension met with the mean value form) is kept if it is proven to lie in the
// image of the whole domain (priv_image_contains, an interval Newton test); else X is halved along
// its widest side while every side has a radius of at least tol. Each box, with the independent
// generators added, lies in the set. The method needs at least as many dependent factors as
// dimensions, and its cost grows like (1 / tol)^(p - 1) or faster.
//
// Syntax:
//           std::vector<Zonotope> S = pZ.inner_approx();
//           std::vector<Zonotope> S = pZ.inner_approx(tol);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n with p >= n dependent factors
//           tol - the radius below which a piece of the factors is not halved; optional,
//             default: 0.01
//
// Outputs:
//           S - zonotopes inside the set (empty if nothing is proven)
//
// See also: contains, poly_zonotope.h
//
// References:
//    [1] A. Goldsztejn and L. Jaulin, "Inner approximation of the range of vector-valued
//        functions", Reliable Computing 14, 2010

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/innerApprox.m
// CORA: global/functions/helper/sets/contSet/polyZonotope/innerApproxImage.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/poly_zonotope/private/priv_image.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The box [lo, hi] plus the generators GI (r, n), as a zonotope like c.
Zonotope aux_zonotope(const Tensor &c, const std::vector<double> &lo, const std::vector<double> &hi,
                      const std::vector<double> &GI) {
    const std::size_t n = lo.size();
    std::vector<double> mid(n), G(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        mid[i] = 0.5 * (lo[i] + hi[i]);
        G[i * n + i] = 0.5 * (hi[i] - lo[i]);
    }
    G.insert(G.end(), GI.begin(), GI.end());
    const Shape shape{int64_t(G.size() / n), int64_t(n)};
    return Zonotope(Tensor::like(c, mid, {int64_t(n)}), Tensor::like(c, G, shape));
}

/// The bisection of the factor domain.
std::vector<Zonotope> aux_boxes(const PolyZonotope &S, std::optional<double> tol) {
    // 1. the dependent part and its factors
    const PolyMap whole = priv_poly_map(S);
    PolyMap f{whole.n, int64_t(S.ids().size()), whole.c, {}, {}};
    for (int64_t i = 0; i < S.num_dependent(); ++i) {
        f.G.push_back(whole.G[std::size_t(i)]);
        f.E.push_back(S.exponents()[std::size_t(i)]);
    }
    if (f.n > f.p) {
        CORA_FAIL(Error::not_supported,
                  "inner_approx needs at least as many dependent factors as dimensions");
    }
    const std::vector<double> GI = S.independent_generators().data();
    // 2. the pieces of the factor domain, breadth first
    const double least = tol.value_or(numerics::kInnerRadius);
    std::deque<std::pair<std::vector<double>, std::vector<double>>> pieces{
        {std::vector<double>(std::size_t(f.p), -1.0), std::vector<double>(std::size_t(f.p), 1.0)}};
    std::vector<Zonotope> out;
    while (!pieces.empty()) {
        const auto [lo, hi] = std::move(pieces.front());
        pieces.pop_front();
        // 3. a proven box of values is kept
        std::vector<double> mid(lo.size());
        std::size_t widest = 0;
        double narrowest = 1.0;
        for (std::size_t k = 0; k < lo.size(); ++k) {
            mid[k] = 0.5 * (lo[k] + hi[k]);
            narrowest = std::min(narrowest, 0.5 * (hi[k] - lo[k]));
            widest = hi[k] - lo[k] > hi[widest] - lo[widest] ? k : widest;
        }
        const auto [vlo, vhi] = priv_image_bounds(f, lo, hi);
        if (priv_image_contains(f, vlo, vhi, mid)) {
            out.push_back(aux_zonotope(S.center(), vlo, vhi, GI));
        } else if (narrowest >= least) {
            // 4. else the piece is halved
            std::vector<double> upper = hi, lower = lo;
            upper[widest] = mid[widest];
            lower[widest] = mid[widest];
            pieces.emplace_back(lo, std::move(upper));
            pieces.emplace_back(std::move(lower), hi);
        }
    }
    return out;
}

/// Raises unless tol is positive.
void aux_check_inputs(std::optional<double> tol) {
    if (tol && !(*tol > 0)) {
        CORA_FAIL(Error::wrong_value, std::string("tol must be positive"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Zonotope> PolyZonotope::inner_approx(std::optional<double> tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol);
    }

    // 1. the proven boxes of the bisected factor domain
    return aux_boxes(*this, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
