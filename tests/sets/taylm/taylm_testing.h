// taylm_testing - what the tests of the Taylor models share
//
// Syntax:
//           std::vector<Taylm> x = test::taylm_inputs(rng, max_order);
//           bool ok = test::encloses(F, f, T, rng);
//
// Models:
//           two variables on a random interval, their mean, and a mean with a remainder
//
// See also: testing.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/taylm/taylm.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <vector>

namespace test {

/// The value of the polynomial part of T at the point a of its variables.
inline double taylm_value(const cora::sets::Taylm &T, const std::vector<double> &a) {
    double sum = 0.0;
    for (const auto &[m, c] : T.get_coef()) {
        double term = c;
        for (std::size_t i = 0; i < m.size(); ++i) {
            term *= std::pow(a[i], m[i]);
        }
        sum += term;
    }
    return sum;
}

/// Whether F encloses f(T) on random samples: f(T(a) + r) lies in F(a) + R_F for a in the box of
/// the variables and r in the remainder of T, with a slack of 1e-9 relative for the rounding.
inline bool encloses(const cora::sets::Taylm &F, const std::function<double(double)> &f,
                     const cora::sets::Taylm &T, cora::Rng &rng, int samples = 300) {
    for (int s = 0; s < samples; ++s) {
        const std::vector<double> a = rng.uniform(std::size_t(T.num_vars()), -1.0, 1.0);
        const double r =
            T.remainder()[0] + (T.remainder()[1] - T.remainder()[0]) * rng.uniform(0.0, 1.0);
        const double y = f(taylm_value(T, a) + r), p = taylm_value(F, a);
        const double slack = 1e-9 * (1.0 + std::abs(y));
        if (!(y >= p + F.remainder()[0] - slack && y <= p + F.remainder()[1] + slack)) {
            return false;
        }
    }
    return true;
}

/// Random models inside [lo, hi]: the two coordinates of a random interval, their mean, and the
/// mean of the first with a model of the range of the second (a remainder), over two variables.
inline std::vector<cora::sets::Taylm> taylm_inputs(cora::Rng &rng, double lo, double hi,
                                                   int max_order = 6) {
    const std::vector<double> a = rng.uniform(2, lo, hi), b = rng.uniform(2, lo, hi);
    const cora::Tensor inf =
        cora::Tensor::from_data({std::min(a[0], b[0]), std::min(a[1], b[1])}, {2});
    const cora::Tensor sup =
        cora::Tensor::from_data({std::max(a[0], b[0]), std::max(a[1], b[1])}, {2});
    const cora::sets::Interval I(inf, sup);
    std::vector<cora::sets::Taylm> x = cora::sets::Taylm::from_interval(I, max_order);
    // a remainder: the range of the second coordinate, without dependency
    const cora::sets::Taylm r =
        cora::sets::Taylm::from_range(std::min(a[1], b[1]), std::max(a[1], b[1]), 2, max_order);
    return {x[0], x[1], x[0].plus(x[1]).times(0.5), x[0].plus(r).times(0.5)};
}

} // namespace test

// ---------------------------------------  END OF CODE  ---------------------------------------- //
