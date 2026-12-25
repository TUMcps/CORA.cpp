// interval_tight - the interval of a constrained zonotope that keeps the constraints, in floats
//
// interval solves two linear programs per coordinate. Here the factors are bounded by
// `passes` passes of Fourier-Motzkin contraction (Koller et al., ICLR 2026, Prop. 3) on the rows of
// the constraints from the unit box: each row contracts the box of the previous pass alone, and
// the contractions intersect. The interval is c + G J, with J the bounds of the factors,
// plus the rounding error. Every operation is one rounded step in a fixed order, so the result is
// bit-identical to the formalized definition; it is never tighter than the exact ranges of
// interval.
//
// Syntax:
//           Interval I = cz.interval_tight(passes);
//           Interval I = cut.interval_tight(passes);
//
// Inputs:
//           passes - the number of contraction passes (0: the interval enclosure of the zonotope)
//
// Outputs:
//           I - an interval that holds the set; empty if a pass proves the constraints infeasible
//
// Guarantee: outer
//
// See also: interval, cut, approximate_bounds

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       10-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA.cpp only: a floating-point interval by Fourier-Motzkin passes instead of linear programs
// CORA.cpp: coracpp/conZonotope/interval_tight
// CORALean: ContSet/Conversion/Float/Operations/ConZonotope_to_IntervalTight.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "global/blocks.h"
#include "sets/con_zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vec = std::vector<double>;


// Floats and rows ---------------------------------------------------------------------------------

/// The rows that absorbRounding makes of the constraints: C x <= d, then A x <= b and -A x <= -b.
/// The right-hand side is d + 0 (the slack and the error interval of a float set are zero).
FactorRows aux_rows(const ConZonotope::Cut &cut) {
    FactorRows rows;
    rows.h = cut.G.shape()[0];
    Vec C = priv_host_rows(cut.C), d = priv_host_rows(cut.d);
    const Vec A = priv_host_rows(cut.A), b = priv_host_rows(cut.b);
    // a row that overflowed bounds nothing
    priv_free_rows(C, d, rows.h);
    rows.a = C;
    for (const double x : d) {
        rows.r.push_back(x + 0.0);
    }
    // an equality is its two halves
    rows.a.insert(rows.a.end(), A.begin(), A.end());
    for (const double x : b) {
        rows.r.push_back(x + 0.0);
    }
    for (const double x : A) {
        rows.a.push_back(-x);
    }
    for (const double x : b) {
        rows.r.push_back(-x + 0.0);
    }
    return rows;
}


// One pass ----------------------------------------------------------------------------------------

/// The sum of the other terms of the row at the box, rounded up: the room that a_j x_j has.
double aux_rest(const double *a, const Vec &lo, const Vec &hi, int64_t h, int64_t j) {
    double acc = 0.0;
    for (int64_t k = h; k-- > 0;) {
        const double term = k == j ? 0.0 : priv_float_max((-a[k]) * hi[k], (-a[k]) * lo[k]);
        acc = term + acc;
    }
    return acc;
}

/// One pass: the box [lo, hi] contracted by each row alone, the contractions intersected.
void aux_pass(const FactorRows &rows, Vec &lo, Vec &hi) {
    const Vec from_lo = lo, from_hi = hi;
    const int64_t h = rows.h;
    for (std::size_t i = 0; i < rows.count(); ++i) {
        const double *a = rows.a.data() + std::ptrdiff_t(i) * h;
        for (int64_t j = 0; j < h; ++j) {
            const std::size_t jj = std::size_t(j);
            // a negative coefficient bounds the factor from below, a positive one from above
            double cut_lo = from_lo[jj], cut_hi = from_hi[jj];
            if (a[j] < 0.0) {
                const double c = rows.r[i] + aux_rest(a, from_lo, from_hi, h, j);
                cut_lo = priv_float_max(from_lo[jj], -(c / (-a[j])));
            } else if (0.0 < a[j]) {
                const double c = rows.r[i] + aux_rest(a, from_lo, from_hi, h, j);
                cut_hi = priv_float_min(from_hi[jj], c / a[j]);
            }
            lo[jj] = priv_float_max(lo[jj], cut_lo);
            hi[jj] = priv_float_min(hi[jj], cut_hi);
        }
    }
}

/// Whether two vectors agree in every bit.
bool aux_same(const Vec &a, const Vec &b) {
    return a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}


// Steps -------------------------------------------------------------------------------------------

/// Whether a factor has no value: the constraints have no point.
bool aux_has_empty_range(const FactorBox &box) {
    for (std::size_t j = 0; j < box.lo.size(); ++j) {
        if (box.lo[j] > box.hi[j]) {
            return true;
        }
    }
    return false;
}

/// The interval of the image: the center and the error interval (zero), plus the interval enclosure
/// of G J.
Interval aux_image_box(const Tensor &c, const Tensor &G, const FactorBox &box) {
    const int64_t n = c.shape()[0], h = G.shape()[0];
    Vec inf(std::size_t(n), 0.0), sup(std::size_t(n), 0.0);
    if (h > 0) {
        const Interval GJ = Interval(Tensor::like(c, box.lo, {h}), Tensor::like(c, box.hi, {h}))
                                .zonotope()
                                .linear_map(G.matrix_transpose())
                                .interval();
        inf = GJ.inf().data();
        sup = GJ.sup().data();
    }
    // the center is added to both ends
    const Vec center = c.data();
    for (std::size_t i = 0; i < center.size(); ++i) {
        inf[i] += center[i] + 0.0;
        sup[i] += center[i] + 0.0;
    }
    return {Tensor::like(c, inf, {n}), Tensor::like(c, sup, {n})};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::interval_tight are wrong.
void aux_check_inputs(const Tensor &c, int passes) {
    if (!(c.ndim() == 1)) {
        CORA_FAIL(Error::not_supported, std::string("a single set, not a batch"));
    }
    if (!(passes >= 0)) {
        CORA_FAIL(Error::wrong_value, "passes must be nonnegative, got " + std::to_string(passes));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void priv_free_rows(std::vector<double> &C, std::vector<double> &d, int64_t h) {
    // 1. row by row
    for (std::size_t k = 0; k < d.size(); ++k) {
        // 1.a whether the offset and the coefficients of the row are finite numbers
        double *row = C.data() + std::ptrdiff_t(k) * h;
        const bool numbers = std::isfinite(d[k]) &&
                             std::all_of(row, row + h, [](double x) { return std::isfinite(x); });
        // 1.b else the row holds always
        if (!numbers) {
            std::fill(row, row + h, 0.0);
            d[k] = 0.0;
        }
    }
}

/// The passes from the unit box of the factors; a pass that changes nothing is the last.
FactorBox priv_contract_factors(const FactorRows &rows, int passes) {
    // 1. the unit box
    FactorBox box{Vec(std::size_t(rows.h), -1.0), Vec(std::size_t(rows.h), 1.0)};
    // 2. pass by pass, until one changes nothing
    for (int k = 0; k < passes; ++k) {
        const FactorBox before = box;
        aux_pass(rows, box.lo, box.hi);
        if (aux_same(box.lo, before.lo) && aux_same(box.hi, before.hi)) {
            break;
        }
    }
    // 3. the ranges
    return box;
}

Interval ConZonotope::Cut::interval_tight(int passes) const {
    // check inputs
    InputChecks checks;

    // 1. the constraints as rows
    const FactorRows rows = aux_rows(*this);
    // 2. the factor ranges contracted pass by pass
    const FactorBox box = priv_contract_factors(rows, passes);
    // 3. a factor without a value: the constraints have no point
    if (aux_has_empty_range(box)) {
        return Interval::empty(c.shape()[0]);
    }
    // 4. the interval enclosure of the image
    return aux_image_box(c, G, box);
}

Interval ConZonotope::interval_tight(int passes) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(c_, passes);
    }

    // 1. the set as a cut without rows of its own
    return Cut{
        c_, G_, A(), b(), zeros_block(c_.expand_dims(-1), 0, G_.size(-2)), c_.zeros_like({0})}
        .interval_tight(passes);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
