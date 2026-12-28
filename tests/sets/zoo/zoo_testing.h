// zoo_testing - what the tests of the zoos share
//
// The methods of a zoo, the zoos of an interval given by its bounds, the ends of the range of a zoo
// and the property that an operation on zoos encloses the operation on numbers.
//
// Syntax:
//           std::vector<Zoo> x = test::zoos({1, 0}, {3, 2}, test::kZooMethods);
//           double lo = test::zoo_lo(z);
//           double hi = test::zoo_hi(z);
//           bool ok = test::zoo_encloses(rng, F, f, a, b);
//
// See also: testing.h

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zoo/zoo.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace test {

/// The eight methods of a zoo.
inline const std::vector<std::string> kZooMethods = {
    "interval",       "taylm(int)",  "taylm(bnb)",  "taylm(bnbAdv)",
    "taylm(linQuad)", "affine(int)", "affine(bnb)", "affine(bnbAdv)"};

/// The lower end of the range of z.
inline double zoo_lo(const cora::sets::Zoo &z) { return z.interval().inf().data()[0]; }

/// The upper end of the range of z.
inline double zoo_hi(const cora::sets::Zoo &z) { return z.interval().sup().data()[0]; }

/// The coordinates of the interval [a, b] by the methods.
inline std::vector<cora::sets::Zoo> zoos(const std::vector<double> &a, const std::vector<double> &b,
                                         const std::vector<std::string> &methods,
                                         int max_order = 6) {
    return cora::sets::Zoo::from_interval(cora::sets::Interval(vec(a), vec(b)), methods, max_order);
}

/// Whether F of the coordinates of [a, b] encloses f at random points, for all methods at once
/// and for each alone, and all at once are as tight as each alone.
inline bool
zoo_encloses(cora::Rng &rng,
             const std::function<cora::sets::Zoo(const std::vector<cora::sets::Zoo> &)> &F,
             const std::function<double(const std::vector<double> &)> &f,
             const std::vector<double> &a, const std::vector<double> &b) {
    const cora::sets::Zoo all = F(zoos(a, b, kZooMethods));
    const double lo = zoo_lo(all), hi = zoo_hi(all),
                 slack = 1e-9 * (1 + std::abs(lo) + std::abs(hi));
    bool ok = true;
    // the values at random points
    for (int s = 0; s < 200; ++s) {
        std::vector<double> x = rng.uniform(a.size(), 0.0, 1.0);
        for (std::size_t i = 0; i < x.size(); ++i) {
            x[i] = a[i] + x[i] * (b[i] - a[i]);
        }
        ok = ok && f(x) >= lo - slack && f(x) <= hi + slack;
    }
    // no method alone is tighter
    for (const std::string &m : kZooMethods) {
        const cora::sets::Zoo one = F(zoos(a, b, {m}));
        ok = ok && zoo_lo(one) <= lo + slack && zoo_hi(one) >= hi - slack;
    }
    return ok;
}

} // namespace test

// ---------------------------------------  END OF CODE  ---------------------------------------- //
