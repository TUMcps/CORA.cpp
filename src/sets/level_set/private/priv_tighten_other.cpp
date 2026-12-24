// priv_tighten_other - the contractor of the constraints that CORALean trees do not cover
//
// The forward-backward pass over one constraint in doubles, for a constraint with an operation
// without a tree of CORALean (asin, acos, the hyperbolic functions, their inverses, a real power
// other than the square root) or a box with an infinite bound: an inverse per operation, a root or
// a logarithm widened by one ulp. No theorem of CORALean covers it.
//
// Syntax:
//           std::optional<std::vector<cora::Iv>> cut = priv_tighten_other(f, box);
//
// Inputs:
//           f - the constraint f(x) = 0
//           box - one interval per state
//
// Outputs:
//           cut - the cut box; none where the constraint has no solution in the box
//
// See also: priv_tighten_float.h, tighten_domain.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger, Zhuoling Li
// CORA: specification/syntaxTree.m:asin
// CORA: specification/syntaxTree.m:acos
// CORA: specification/syntaxTree.m:sinh
// CORA: specification/syntaxTree.m:cosh
// CORA: specification/syntaxTree.m:tanh
// CORA: specification/syntaxTree.m:asinh
// CORA: specification/syntaxTree.m:acosh
// CORA: specification/syntaxTree.m:atanh
// CORA: specification/syntaxTree.m:mtimes
// CORA: specification/syntaxTree.m:mpower
// CORA: specification/syntaxTree.m:sum
// CORA: specification/syntaxTree.m:prod
// CORA: specification/syntaxTree.m:uplus
// CORA.cpp: coracpp/levelSet/functions

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/level_set/private/priv_tighten_other.h"
#include "global/nearest_interval.h"

#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "global/directed_rounding.h"
#include "global/scalar_interval.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <math.h>
#include <optional>
#include <unordered_map>
#include <vector>

using namespace cora::tensor;

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Interval arithmetic on doubles ------------------------------------------------------------------

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kPi = 3.14159265358979323846;

using Iv = cora::detail::ScalarInterval;

/// a / b for a divisor that excludes 0, a corner 0 * Inf taken as 0.
Iv aux_div(const Iv &a, const Iv &b) {
    return cora::detail::times_zero_inf(a, {1.0 / b.hi, 1.0 / b.lo});
}

/// The signed n-th root of x for odd n.
double aux_root(double x, int n) {
    return std::isinf(x) ? x : std::copysign(std::pow(std::abs(x), 1.0 / n), x);
}


// The periodic functions -------------------------------------------------------------------------

/// pi bounded on both sides: the double below it and the next one above.
const Iv kPiIv = {M_PI, std::nextafter(M_PI, kInf)};

/// R shifted by m periods of 2 pi, widened against rounding.
Iv aux_shift(const Iv &R, double m) {
    const Iv period = {2 * kPiIv.lo, 2 * kPiIv.hi};
    return cora::detail::widen(R + cora::detail::times_zero_inf({m, m}, period));
}

/// The upper bound below b that a branch R + 2 pi k allows.
double aux_upper(const Iv &R, double b) {
    const double ind = std::ceil((b - R.hi) / (2 * kPiIv.lo));
    return b < aux_shift(R, ind).lo ? aux_shift(R, ind - 1).hi : b;
}

/// The lower bound above a that a branch R + 2 pi k allows.
double aux_lower(const Iv &R, double a) {
    const double ind = std::floor((a - R.lo) / (2 * kPiIv.lo));
    return aux_shift(R, ind).hi < a ? aux_shift(R, ind + 1).lo : a;
}

/// The part of prev whose points lie in a branch R1 or R2 shifted by whole periods; an infinite
/// end stays.
Iv aux_periodic(const Iv &R1, const Iv &R2, const Iv &prev) {
    double sup_new = prev.hi, inf_new = prev.lo;
    if (std::isfinite(prev.hi)) {
        sup_new = std::min(prev.hi, std::max(aux_upper(R1, prev.hi), aux_upper(R2, prev.hi)));
    }
    if (std::isfinite(prev.lo)) {
        inf_new = std::max(prev.lo, std::min(aux_lower(R1, prev.lo), aux_lower(R2, prev.lo)));
    }
    return {inf_new, sup_new};
}

/// The interval as the ranges of the variables of an expression.
CORA_FROM_NUMBERS std::vector<Range> aux_ranges(const std::vector<Iv> &box) {
    std::vector<Range> out;
    out.reserve(box.size());
    // 6. copied back
    for (const Iv &b : box) {
        out.emplace_back(Tensor::from_data({b.lo}, {1, 1}), Tensor::from_data({b.hi}, {1, 1}));
    }
    // 7. the result
    return out;
}


// The contractor ----------------------------------------------------------------------------------

/// One expression over an interval: its forward values and the interval it cuts.
class Contractor {
  public:
    Contractor(const Expr &f, const std::vector<Iv> &box)
        : f_(f), box_(box), cut_(box), ranges_(aux_ranges(box)) {}

    /// Pushes f = 0 back to the variables; false if that shows that no point satisfies it.
    bool run() {
        if (!backward(f_, {0.0, 0.0})) {
            return false;
        }
        box_ = cut_;
        return true;
    }

    const std::vector<Iv> &box() const { return box_; }

  private:
    /// The range of the subtree over the original interval (once per subtree).
    Iv forward(const Expr &e) {
        if (const auto it = forward_.find(e.id()); it != forward_.end()) {
            return it->second;
        }
        const Range r = e.enclose(ranges_);
        return forward_.emplace(e.id(), Iv{r.lo.data()[0], r.hi.data()[0]}).first->second;
    }

    /// Cuts the subtree to the values in `target`; false if it has none.
    bool backward(const Expr &e, const Iv &target) {
        // only the values the subtree takes over the interval can reach the target
        const Iv t = cora::detail::meet(target, forward(e));
        if (t.empty()) {
            return false;
        }
        const ExprView v = e.view();
        // each operation inverts as far as it soundly can
        switch (v.op) {
        case ExprOp::var: {
            Iv &x = cut_[std::size_t(v.index)];
            x = cora::detail::meet(x, t);
            return !x.empty();
        }
        case ExprOp::add:
            return backward(v.a, t - forward(v.b)) && backward(v.b, t - forward(v.a));
        case ExprOp::sub:
            return backward(v.a, t + forward(v.b)) && backward(v.b, forward(v.a) - t);
        case ExprOp::neg:
            return backward(v.a, -t);
        case ExprOp::mul:
            return backward(v.a,
                            forward(v.b).has_zero() ? Iv::whole() : aux_div(t, forward(v.b))) &&
                   backward(v.b, forward(v.a).has_zero() ? Iv::whole() : aux_div(t, forward(v.a)));
        case ExprOp::div:
            // a = t * b; the divisor is left as it is
            return backward(v.a, cora::detail::times_zero_inf(t, forward(v.b)));
        case ExprOp::pow:
            return backward_power(v, t);
        case ExprOp::rpow:
            return v.value == 0.5 ? backward_sqrt(v, t) : true;
        case ExprOp::exp:
            return t.hi > 0 && backward(v.a, cora::detail::widen(
                                                 {std::log(std::max(t.lo, 0.0)), std::log(t.hi)}));
        case ExprOp::log:
            return backward(v.a, cora::detail::widen({std::exp(t.lo), std::exp(t.hi)}));
        // the value must lie in the range of the function; the operand is its inverse there
        case ExprOp::asin:
            return backward_branch(v, t, {-kPi / 2, kPi / 2}, [](double y) { return std::sin(y); });
        case ExprOp::acos:
            return backward_branch(v, t, {0.0, kPi}, [](double y) { return std::cos(y); });
        case ExprOp::atan:
            // tan is unbounded towards the ends of its branch
            return backward_branch(v, t, {-kPi / 2, kPi / 2}, [](double y) {
                return y >= kPi / 2 ? kInf : y <= -kPi / 2 ? -kInf : std::tan(y);
            });
        // the hyperbolic functions and their inverses
        case ExprOp::sinh:
            return backward_branch(v, t, {-kInf, kInf}, [](double y) { return std::asinh(y); });
        case ExprOp::tanh:
            return backward_branch(v, t, {-1.0, 1.0}, [](double y) { return std::atanh(y); });
        case ExprOp::asinh:
            return backward_branch(v, t, {-kInf, kInf}, [](double y) { return std::sinh(y); });
        case ExprOp::acosh:
            return backward_branch(v, t, {0.0, kInf}, [](double y) { return std::cosh(y); });
        case ExprOp::atanh:
            return backward_branch(v, t, {-kInf, kInf}, [](double y) { return std::tanh(y); });
        // cosh: the two mirrored branches of acosh
        case ExprOp::cosh: {
            const Iv nonneg = cora::detail::meet(t, {1.0, kInf});
            if (nonneg.empty()) {
                return false;
            }
            return backward_mirror(
                v, cora::detail::widen({std::acosh(nonneg.lo), std::acosh(nonneg.hi)}));
        }
        case ExprOp::sin:
        case ExprOp::cos:
        case ExprOp::tan:
            return backward_periodic(v, t);
        default:
            // constants: nothing to narrow
            return true;
        }
    }

    /// f(a) = t for a function f with the monotone inverse `inverse` on the values `image`: the
    /// operand lies in the inverse of t cut to the image. Where the cut reaches an open end of
    /// The image (the poles of tan, the asymptotes of tanh) the operand is unbounded there.
    template <class Inverse>
    bool backward_branch(const ExprView &v, const Iv &t, const Iv &image, Inverse inverse) {
        const Iv cut = cora::detail::meet(t, image);
        if (cut.empty()) {
            return false;
        }
        const double a = inverse(cut.lo), b = inverse(cut.hi);
        // an inverse that falls (acos -> cos) swaps the ends
        return backward(v.a, cora::detail::widen({std::min(a, b), std::max(a, b)}));
    }

    /// The operand lies in r or in its mirror -r; the hull of what its range allows.
    bool backward_mirror(const ExprView &v, const Iv &r) {
        const Iv a = forward(v.a);
        const Iv pos = cora::detail::meet(a, r), neg = cora::detail::meet(a, -r);
        if (pos.empty() && neg.empty()) {
            return false;
        }
        if (pos.empty()) {
            return backward(v.a, neg);
        }
        if (neg.empty()) {
            return backward(v.a, pos);
        }
        return backward(v.a, {neg.lo, pos.hi});
    }

    /// sin(a) = t, cos(a) = t or tan(a) = t: the two branches of the inverse, shifted by periods.
    bool backward_periodic(const ExprView &v, const Iv &t) {
        Iv r1, r2;
        if (v.op == ExprOp::tan) {
            // atan(t) and atan(t) + pi
            r1 = cora::detail::widen({std::atan(t.lo), std::atan(t.hi)});
            r2 = cora::detail::widen(r1 + kPiIv);
        } else {
            const Iv cut = cora::detail::meet(t, {-1.0, 1.0});
            if (cut.empty()) {
                return false;
            }
            if (v.op == ExprOp::sin) {
                // asin(t) and pi - asin(t)
                r1 = cora::detail::widen({std::asin(cut.lo), std::asin(cut.hi)});
                r2 = cora::detail::widen(kPiIv - r1);
            } else {
                // acos(t) and -acos(t)
                r1 = cora::detail::widen({std::acos(cut.hi), std::acos(cut.lo)});
                r2 = -r1;
            }
        }
        const Iv res = aux_periodic(r1, r2, forward(v.a));
        return !res.empty() && backward(v.a, res);
    }

    /// a^n = t for an integer n >= 1: the roots, two of them for an even n.
    bool backward_power(const ExprView &v, const Iv &t) {
        if (v.index < 1) {
            return true;
        }
        if (v.index % 2 == 1) {
            return backward(
                v.a, cora::detail::widen({aux_root(t.lo, v.index), aux_root(t.hi, v.index)}));
        }
        const Iv nonneg = cora::detail::meet(t, {0.0, kInf});
        if (nonneg.empty()) {
            return false;
        }
        const Iv r = cora::detail::widen(
            {std::pow(nonneg.lo, 1.0 / v.index), std::pow(nonneg.hi, 1.0 / v.index)});
        // the operand is in [r.lo, r.hi] or in its mirror; take the hull of what the range allows
        return backward_mirror(v, r);
    }

    /// sqrt(a) = t: a in [t.lo^2, t.hi^2] for t >= 0.
    bool backward_sqrt(const ExprView &v, const Iv &t) {
        const Iv nonneg = cora::detail::meet(t, {0.0, kInf});
        if (nonneg.empty()) {
            return false;
        }
        return backward(v.a, cora::detail::widen({nonneg.lo * nonneg.lo, nonneg.hi * nonneg.hi}));
    }

    Expr f_;
    std::vector<Iv> box_, cut_;
    std::vector<Range> ranges_;
    std::unordered_map<const void *, Iv> forward_;
};

} // namespace


// ===========================================  MAIN  =========================================== //

std::optional<std::vector<cora::Iv>> priv_tighten_other(const Expr &f,
                                                        const std::vector<cora::Iv> &box) {
    // 1. the box as the intervals of the pass
    std::vector<Iv> in;
    in.reserve(box.size());
    // 2. copied over
    for (const cora::Iv &b : box) {
        in.push_back({b.lo, b.hi});
    }
    // 3. 0 pushed back from the root
    Contractor c(f, in);
    // 4. no solution in the box
    if (!c.run()) {
        return std::nullopt;
    }
    // 5. the cut box
    std::vector<cora::Iv> out;
    out.reserve(box.size());
    // 6. copied back
    for (const Iv &b : c.box()) {
        out.push_back({b.lo, b.hi});
    }
    // 7. the result
    return out;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
