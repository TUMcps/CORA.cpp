// priv_tighten_float - one constraint of CORALean LevelSet.tightenDomainFloat, at nearest
//
// See also: priv_tighten_float.h

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: specification/syntaxTree.m
// CORA: specification/syntaxTree.m:backpropagation
// CORA: specification/syntaxTree.m:plus
// CORA: specification/syntaxTree.m:minus
// CORA: specification/syntaxTree.m:times
// CORA: specification/syntaxTree.m:power
// CORA: specification/syntaxTree.m:sqrt
// CORA: specification/syntaxTree.m:exp
// CORA: specification/syntaxTree.m:log
// CORA: specification/syntaxTree.m:sin
// CORA: specification/syntaxTree.m:cos
// CORA: specification/syntaxTree.m:tan
// CORA: specification/syntaxTree.m:atan
// CORA: specification/syntaxTree.m:uminus
// CORA: specification/syntaxTree.m:mtimes
// CORA: specification/syntaxTree.m:mpower
// CORA: specification/syntaxTree.m:sum
// CORA: specification/syntaxTree.m:prod
// CORALean: Specification/SyntaxTree/Operations/PeriodicFloat.lean
// CORA.cpp: coracpp/levelSet/functions

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/level_set/private/priv_tighten_float.h"
#include "global/expr/private/priv_dyn_expr.h"
#include "global/nearest_interval.h"

#include "global/exact_rational.h"

#include <cmath>
#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

using cora::Iv;
using cora::tensor::DynExpr;
using cora::tensor::DynNode;
using cora::tensor::DynRanges;

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The Newton (here bisection) steps of the roots, CORALean default.
constexpr int kSteps = 60;
/// exp and log are inverted below 2^p / 2 with p = 20.
constexpr double kSmall = 524288.0;
/// pi at nearest, both ends 2 acos(0) (piFloat).
double aux_pi() { return std::acos(0.0) + std::acos(0.0); }


// The roots ---------------------------------------------------------------------------------------

/// A lower (upper = false) or upper bound of the k-th root of x >= 0 by bisection of [0, max(1,
/// x)].
double aux_root_bound(double x, int k, bool upper) {
    double lo = 0, hi = priv_max(1.0, x);
    for (int i = 0; i < kSteps; ++i) {
        const double mid = priv_max(0.0, 0.5 * (lo + hi));
        const double power = priv_repeated(mid, k);
        if (upper ? x <= power : !(power <= x)) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    return upper ? hi : lo;
}

/// An interval that holds the real k-th root of x, k >= 1.
Iv aux_nthroot(double x, int k) {
    if (0 <= x) {
        return {aux_root_bound(x, k, false), aux_root_bound(x, k, true)};
    }
    if (x <= 0) {
        return {-aux_root_bound(-x, k, true), -aux_root_bound(-x, k, false)};
    }
    const double a = priv_max(x, -x);
    return {-aux_root_bound(a, k, true), aux_root_bound(a, k, true)};
}


// The periodic functions --------------------------------------------------------------------------

/// R shifted by m periods of 2 pi.
Iv aux_shift(const Iv &R, double m) {
    const double two_pi = aux_pi() + aux_pi();
    return priv_plus(R, priv_times({m, m}, {two_pi, two_pi}));
}

/// The number of periods (b - end) / (2 pi), rounded up or down in exact rationals.
double aux_periods(double b, double end, bool up) {
    const ExactRational q = (ExactRational::from_double(b) - ExactRational::from_double(end)) /
                            ExactRational::from_double(aux_pi() + aux_pi());
    const ExactInt k = up ? q.ceil() : q.floor();
    return k.negative() ? -k.nearest_bits() : k.nearest_bits();
}

/// The upper bound below b that a branch R + 2 pi k allows; b where it cannot be counted.
double aux_upper(const Iv &R, double b) {
    if (!std::isfinite(b) || !std::isfinite(R.hi)) {
        return b;
    }
    const double k = aux_periods(b, R.hi, true);
    return b < aux_shift(R, k).lo ? aux_shift(R, k - 1).hi : b;
}

/// The lower bound above a that a branch R + 2 pi k allows; a where it cannot be counted.
double aux_lower(const Iv &R, double a) {
    if (!std::isfinite(a) || !std::isfinite(R.lo)) {
        return a;
    }
    const double k = aux_periods(a, R.lo, false);
    return aux_shift(R, k).hi < a ? aux_shift(R, k + 1).lo : a;
}

/// The part of prev whose points lie in a branch r1 or r2 shifted by whole periods.
Iv aux_periodic(const Iv &r1, const Iv &r2, const Iv &prev) {
    const double hi = priv_min(prev.hi, priv_max(aux_upper(r1, prev.hi), aux_upper(r2, prev.hi)));
    const double lo = priv_max(prev.lo, priv_min(aux_lower(r1, prev.lo), aux_lower(r2, prev.lo)));
    return {lo, hi};
}


// The inverses ------------------------------------------------------------------------------------

/// The roots of an even or odd power k of prev that reach t; none where t is below the even range.
std::optional<Iv> aux_inverse_power(int k, const Iv &t, const Iv &prev) {
    if (k % 2 != 0) {
        return priv_meet(prev, {aux_nthroot(t.lo, k).lo, aux_nthroot(t.hi, k).hi});
    }
    if (t.hi < 0) {
        return std::nullopt;
    }
    const double a = aux_nthroot(priv_max(t.lo, 0.0), k).lo, b = aux_nthroot(t.hi, k).hi;
    // the solutions +-r that the sign of prev allows
    Iv roots = {-priv_max(a, b), priv_max(a, b)};
    if (0 <= prev.lo) {
        roots = {priv_min(a, b), priv_max(a, b)};
    } else if (prev.hi <= 0) {
        roots = {-priv_max(a, b), -priv_min(a, b)};
    }
    return priv_meet(prev, roots);
}

/// The squares of t >= 0 within prev; none for a negative t.
std::optional<Iv> aux_inverse_sqrt(const Iv &t, const Iv &prev) {
    if (t.hi < 0) {
        return std::nullopt;
    }
    return priv_meet(prev, priv_int_power({priv_max(t.lo, 0.0), t.hi}, 2));
}

/// log(t) within prev, the bound of prev where the logarithm is not certified.
std::optional<Iv> aux_inverse_exp(const Iv &t, const Iv &prev) {
    const double lo = priv_max(t.lo, 0.0);
    if (t.hi < 0) {
        return std::nullopt;
    }
    return priv_meet(prev, {1 <= lo ? std::log(lo) : prev.lo, 0 < t.hi ? std::log(t.hi) : prev.hi});
}

/// The inverse of atan: tan of t where t is inside (-pi/2, pi/2), within prev.
std::optional<Iv> aux_inverse_atan(const Iv &t, const Iv &prev) {
    const double half_pi = 0.5 * aux_pi();
    if (t.hi < -half_pi) {
        return std::nullopt;
    }
    const double lo = -half_pi < t.lo && 0 < std::cos(t.lo) ? std::tan(t.lo) : prev.lo;
    const double hi = t.hi < half_pi && 0 < std::cos(t.hi) ? std::tan(t.hi) : prev.hi;
    return priv_meet(prev, {lo, hi});
}

/// The operand of sin, cos or tan: the two branches of the inverse, shifted by periods.
Iv aux_inverse_periodic(DynNode::Op op, const Iv &t, const Iv &prev) {
    const double pi = aux_pi();
    if (op == DynNode::Op::tan) {
        const Iv r1 = {std::atan(t.lo), std::atan(t.hi)};
        return aux_periodic(r1, {r1.lo + pi, r1.hi + pi}, prev);
    }
    const Iv cut = priv_meet(t, {-1.0, 1.0});
    if (op == DynNode::Op::sin) {
        const Iv r1 = {std::asin(cut.lo), std::asin(cut.hi)};
        return aux_periodic(r1, {pi - r1.hi, pi - r1.lo}, prev);
    }
    const Iv r1 = {std::acos(cut.hi), std::acos(cut.lo)};
    return aux_periodic(r1, priv_neg(r1), prev);
}


// The pass ----------------------------------------------------------------------------------------

/// The backward pass of one constraint over the box.
struct Backward {
    const std::vector<Iv> &box; ///< the box the ranges are read over
    DynRanges ranges;           ///< the ranges of the nodes over it

    using Cut = std::optional<std::vector<Iv>>;

    Iv range(const DynExpr &e) { return tensor::priv_dyn_range(e, box, ranges); }

    /// The operand a narrowed to v, none where v is none.
    Cut down(const DynExpr &a, const std::optional<Iv> &v, const std::vector<Iv> &cut) {
        return v ? (*this)(a, *v, cut) : std::nullopt;
    }

    /// The box cut to where e takes a value in target.
    Cut operator()(const DynExpr &e, const Iv &target, std::vector<Iv> cut) {
        // only the values the node takes over the box can reach the target
        const Iv t = priv_meet(target, range(e));
        if (t.hi < t.lo) {
            return std::nullopt;
        }
        switch (e->op) {
        case DynNode::Op::x: {
            const auto i = std::size_t(e->index);
            if (i < cut.size()) {
                cut[i] = {priv_max(t.lo, cut[i].lo), priv_min(t.hi, cut[i].hi)};
            }
            return cut;
        }
        case DynNode::Op::add:
        case DynNode::Op::sub:
        case DynNode::Op::mul:
            return binary(e, t, cut);
        // the numerator only
        case DynNode::Op::div:
            return (*this)(e->a, priv_meet(range(e->a), priv_times(t, range(e->b))), cut);
        case DynNode::Op::neg:
            return (*this)(e->a, priv_meet(range(e->a), priv_neg(t)), cut);
        case DynNode::Op::zero:
        case DynNode::Op::one:
        case DynNode::Op::constant:
            return cut;
        default:
            return unary(e, t, cut);
        }
    }

    /// a + b, a - b or a * b in t: a first, then b on the box a left.
    Cut binary(const DynExpr &e, const Iv &t, const std::vector<Iv> &cut) {
        const Iv a = range(e->a), b = range(e->b);
        Iv left = a, right = b;
        if (e->op == DynNode::Op::add) {
            left = priv_meet(a, priv_minus(t, b));
            right = priv_meet(b, priv_minus(t, a));
        } else if (e->op == DynNode::Op::sub) {
            left = priv_meet(a, priv_plus(t, b));
            right = priv_meet(b, priv_minus(a, t));
        } else {
            // a quotient only where the other factor is certified to exclude 0
            if (0 < b.lo || b.hi < 0) {
                left = priv_meet(a, priv_rdivide(t, b));
            }
            if (0 < a.lo || a.hi < 0) {
                right = priv_meet(b, priv_rdivide(t, a));
            }
        }
        const Cut first = (*this)(e->a, left, cut);
        return first ? (*this)(e->b, right, *first) : std::nullopt;
    }

    /// A function of one operand: the operand by its inverse.
    // NOLINT(length): one case per operation
    Cut unary(const DynExpr &e, const Iv &t, const std::vector<Iv> &cut) {
        const Iv a = range(e->a);
        const double half_pi = 0.5 * aux_pi();
        switch (e->op) {
        case DynNode::Op::pow:
            return e->index > 0 ? down(e->a, aux_inverse_power(e->index, t, a), cut) : Cut(cut);
        case DynNode::Op::sqrt:
            return down(e->a, aux_inverse_sqrt(t, a), cut);
        case DynNode::Op::exp:
            return range(e).hi <= kSmall ? down(e->a, aux_inverse_exp(t, a), cut) : Cut(cut);
        case DynNode::Op::log:
            return range(e).hi <= kSmall
                       ? (*this)(e->a, priv_meet(a, {std::exp(t.lo), std::exp(t.hi)}), cut)
                       : Cut(cut);
        // the periodic functions, tan within one period only
        case DynNode::Op::sin:
        case DynNode::Op::cos:
            return (*this)(e->a, aux_inverse_periodic(e->op, t, a), cut);
        case DynNode::Op::tan:
            return -half_pi < a.lo && a.hi < half_pi
                       ? (*this)(e->a, aux_inverse_periodic(e->op, t, a), cut)
                       : Cut(cut);
        case DynNode::Op::atan:
            return down(e->a, aux_inverse_atan(t, a), cut);
        default:
            return cut;
        }
    }
};

} // namespace


// ===========================================  MAIN  =========================================== //

std::optional<std::vector<Iv>> priv_tighten_float(const DynExpr &f, const std::vector<Iv> &box) {
    // 1. the ranges of the check, shared with the pass
    DynRanges checked;
    // 2. a tree that is not certified defined on the box cuts nothing
    if (!tensor::priv_dyn_regular(f, box, checked)) {
        return box;
    }
    // 3. 0 pushed back from the root
    return Backward{box, std::move(checked)}(f, priv_point(0), box);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
