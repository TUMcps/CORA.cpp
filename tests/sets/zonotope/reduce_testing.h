// reduce_testing - the stated property of every order reduction of a zonotope
//
// The result contains the zonotope (sampled points of it lie in the result, and the support
// function of the result is at least that of the zonotope in random directions), keeps the center,
// and has at most order * n generators (at most n for a parallelotope).

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the helper of the tests of the reduction methods

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#pragma once

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace test {

/// Whether the zonotope Zred contains Z: sampled points of Z lie in it and its support function is
/// at least that of Z in random directions.
inline bool encloses(cora::Rng &rng, const cora::sets::Zonotope &Z,
                     const cora::sets::Zonotope &Zred) {
    // 1. sampled points of Z, and its vertices-like extreme points
    const cora::Tensor points = Z.rand_point(60, "standard", rng);
    const cora::Tensor extreme = Z.rand_point(60, "extreme", rng);
    bool ok =
        Zred.contains(points, "exact", 1e-7).all() && Zred.contains(extreme, "exact", 1e-7).all();
    // 2. the support function in random directions
    for (int d = 0; d < 12; ++d) {
        std::vector<double> v(std::size_t(Z.dim()));
        rng.normal(v.data(), v.size(), 1.0);
        const cora::Tensor dir = cora::Tensor::from_data(v, {Z.dim()});
        ok = ok && Zred.support_function(dir).item() >= Z.support_function(dir).item() - 1e-7;
    }
    return ok;
}

/// The stated property of `reduce` on random zonotopes of dimension 2 to 4 and orders 1 and 2: it
/// encloses, keeps the center, and has at most `bound(order, n)` generators.
inline void check_reduction(
    const std::string &what, cora::Rng &rng,
    const std::function<cora::sets::Zonotope(const cora::sets::Zonotope &, int)> &reduce,
    const std::function<int64_t(int, int64_t)> &bound) {
    for (const int64_t n : {2, 3, 4}) {
        for (const int order : {1, 2}) {
            for (const int64_t extra : {1, 4, 9}) {
                const cora::sets::Zonotope Z =
                    cora::sets::Zonotope::generate_random(rng, n, std::nullopt, n * order + extra);
                const cora::sets::Zonotope R = reduce(Z, order);
                const std::string where = what + ": n = " + std::to_string(n) + ", order " +
                                          std::to_string(order) + ", " + std::to_string(extra) +
                                          " extra generators";
                check(encloses(rng, Z, R), where + ", encloses");
                check(close(R.center(), Z.center()), where + ", the center stays");
                check(R.nr_generators() <= bound(order, n), where + ", the number of generators");
            }
        }
    }
}

} // namespace test

// ---------------------------------------  END OF CODE  ---------------------------------------- //
