// stl_exact_testing - formulas over signals of whole time units, decided exactly
//
// A signal holds the states x1, x2 at the times 0, 1/8, 2/8, ... (the unit is an eighth). The
// formulas of random_formula have their windows on multiples of an eighth, so that holds() reads
// them with integers: a window [a, b] reads the samples a, ..., b after the current one, until
// needs its left operand before the witness (half-open), release is its dual. The signal must be
// long enough for every window of the formula.

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   30-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace stl_exact {

using cora::Rng;
using cora::specification::Stl;
using cora::specification::StlCmp;
using cora::specification::StlExpr;
using cora::specification::StlInterval;
using cora::specification::StlKind;

/// The time units of 1.
constexpr int64_t kUnits = 8;

/// The states at the times k / 8, one row (x1, x2) per sample.
using Signal = std::vector<std::vector<double>>;

/// A time in units.
inline int64_t units(double t) { return std::llround(t * static_cast<double>(kUnits)); }

/// The first multiple of stride from a on.
inline int64_t up(int64_t a, int64_t stride) { return (a + stride - 1) / stride * stride; }

/// Whether the formula holds at the time i (in units) of a signal whose samples are `stride` units
/// apart: a window reads the samples in it, next the first sample from its delay on.
inline bool holds(const Stl &phi, const Signal &x, int64_t i, int64_t stride = 1) {
    const StlKind k = phi.kind();
    switch (k) {
    case StlKind::true_:
        return true;
    case StlKind::false_:
        return false;
    case StlKind::not_:
        return !holds(phi.lhs(), x, i, stride);
    case StlKind::and_:
        return holds(phi.lhs(), x, i, stride) && holds(phi.rhs(), x, i, stride);
    case StlKind::or_:
        return holds(phi.lhs(), x, i, stride) || holds(phi.rhs(), x, i, stride);
    // the temporal operators over the samples
    case StlKind::next:
        return holds(phi.lhs(), x, i + up(units(phi.from()), stride), stride);
    case StlKind::comparison: {
        const auto j = static_cast<std::size_t>(phi.expr_lhs().index());
        const double a = x.at(static_cast<std::size_t>(i / stride))[j], b = phi.expr_rhs().value();
        const StlCmp op = phi.cmp();
        return op == StlCmp::lt   ? a < b
               : op == StlCmp::le ? a <= b
               : op == StlCmp::gt ? a > b
                                  : a >= b;
    }
    default:
        break;
    }
    const int64_t a = up(units(phi.from()), stride), b = units(phi.to());
    // finally and globally: one sample or all samples of the window
    if (k == StlKind::finally || k == StlKind::globally) {
        const bool all = k == StlKind::globally;
        for (int64_t d = a; d <= b; d += stride) {
            if (holds(phi.lhs(), x, i + d, stride) != all) {
                return !all;
            }
        }
        return all;
    }
    // until, and release as its dual: a witness of the right one, the left one before it
    const bool dual = k == StlKind::release;
    for (int64_t d = a; d <= b; d += stride) {
        bool found = holds(phi.rhs(), x, i + d, stride) != dual;
        for (int64_t l = 0; found && l < d; l += stride) {
            found = holds(phi.lhs(), x, i + l, stride) != dual;
        }
        if (found) {
            return !dual;
        }
    }
    return dual;
}

/// A whole number in [0, n).
inline int64_t pick(Rng &rng, int64_t n) {
    return std::min(n - 1, static_cast<int64_t>(rng.uniform(0.0, 1.0) * static_cast<double>(n)));
}

/// A comparison of x1 or x2 with 0, -1 or 1.
inline Stl random_predicate(Rng &rng) {
    const auto x = StlExpr::variables("x", 2);
    const StlExpr &v = x[static_cast<std::size_t>(pick(rng, 2))];
    const double c = static_cast<double>(pick(rng, 3) - 1);
    switch (pick(rng, 4)) {
    case 0:
        return v < c;
    case 1:
        return v <= c;
    case 2:
        return v > c;
    default:
        return v >= c;
    }
}

/// A formula of the given depth with negations and every temporal operator; the windows start and
/// end at multiples of 1/8 below 2, a third of them of length 0.
inline Stl random_formula(Rng &rng, int depth) {
    if (depth == 0) {
        return random_predicate(rng);
    }
    const Stl a = random_formula(rng, depth - 1), b = random_formula(rng, depth - 1);
    const double from = static_cast<double>(pick(rng, 16)) / kUnits;
    const double to =
        from + (pick(rng, 3) == 0 ? 0.0 : static_cast<double>(pick(rng, 16)) / kUnits);
    // one operator over the two operands
    switch (pick(rng, 8)) {
    case 0:
        return a.not_();
    case 1:
        return a.and_(b);
    case 2:
        return a.or_(b);
    case 3:
        return a.until(b, StlInterval(from, to));
    case 4:
        return a.release(b, StlInterval(from, to));
    case 5:
        return a.finally(StlInterval(from, to));
    case 6:
        return a.globally(StlInterval(from, to));
    default:
        return a.next(from);
    }
}

/// n samples of x1, x2 in -1, 0, 1 that change rarely, so that globally holds often.
inline Signal random_signal(Rng &rng, int64_t n) {
    Signal out;
    std::vector<double> x = {0.0, 0.0};
    for (int64_t i = 0; i < n; ++i) {
        for (double &v : x) {
            if (pick(rng, 6) == 0) {
                v = static_cast<double>(pick(rng, 3) - 1);
            }
        }
        out.push_back(x);
    }
    return out;
}

} // namespace stl_exact

// ---------------------------------------  END OF CODE  ---------------------------------------- //
