// stl_temporal_testing - random temporal formulas and the form of sampled time, for the tests

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: helpers of the tests of sampled_time and stl2rtl

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"

#include <cmath>

namespace stl_test {

/// A random formula of the given depth over x1 < 0 and x2 > 0 with ~, &, |, X, F, G, U and R,
/// windows from the multiples of 1/4 up to 2.
inline cora::specification::Stl random_temporal(cora::Rng &rng, int depth) {
    using cora::specification::Stl;
    using cora::specification::StlInterval;
    const auto x = cora::specification::StlExpr::variables("x", 2);
    double u[4];
    rng.uniform(u, 4, 0.0, 1.0);
    if (depth == 0 || u[0] < 0.2) {
        return u[1] < 0.5 ? Stl(x[0] < 0.0) : Stl(x[1] > 0.0);
    }
    // a window [lo, hi] of quarters
    const double lo = std::floor(u[2] * 4) / 4, hi = lo + std::floor(u[3] * 5) / 4;
    const Stl a = random_temporal(rng, depth - 1);
    switch (static_cast<int>(u[1] * 8)) {
    case 0:
        return ~a;
    case 1:
        return a & random_temporal(rng, depth - 1);
    case 2:
        return a | random_temporal(rng, depth - 1);
    case 3:
        return a.next(lo);
    case 4:
        return a.finally(StlInterval(lo, hi));
    case 5:
        return a.globally(StlInterval(lo, hi));
    case 6:
        return a.until(random_temporal(rng, depth - 1), StlInterval(lo, hi));
    default:
        return a.release(random_temporal(rng, depth - 1), StlInterval(lo, hi));
    }
}

/// Whether a formula is of the form of sampled time: next by whole steps, finally and globally
/// over [0, 1] of non-temporal formulas, and the connectives; no until or release.
inline bool is_sampled(const cora::specification::Stl &phi) {
    using cora::specification::StlKind;
    if (!phi.temporal()) {
        return true;
    }
    switch (phi.kind()) {
    case StlKind::next:
        return phi.from() == std::floor(phi.from()) && is_sampled(phi.lhs());
    case StlKind::finally:
    case StlKind::globally:
        return phi.from() == 0 && phi.to() == 1 && !phi.lhs().temporal();
    case StlKind::not_:
        return is_sampled(phi.lhs());
    case StlKind::and_:
    case StlKind::or_:
        return is_sampled(phi.lhs()) && is_sampled(phi.rhs());
    default:
        return false;
    }
}

} // namespace stl_test

// ---------------------------------------  END OF CODE  ---------------------------------------- //
