// tighten_domain - an interval cut to the points that can solve f = 0
//
// The forward-backward contractor. The expression is evaluated over the interval (forward), then
// the value 0 is pushed back through every operation (backward): a + b = t gives a in t - range(b),
// a * b = t gives a in t / range(b) where range(b) excludes 0, an even power a^n = t gives the two
// roots, and so on down to the variables, whose intervals are cut. An operation narrows only where
// its inverse is sound: a real power other than the square root and a divisor are left as they are.
// sin, cos and tan invert on their two branches shifted by whole periods of 2 pi; a root is widened
// by one ulp against rounding. Every node is contracted: neg, add, sub, mul, the powers and the
// elementary functions. With several constraints, each cuts the interval that the previous ones
// left. Raises Error::wrong_value for an unknown type, Error::not_supported for a type other than
// "forwardBackward", Error::noops if a constraint is not '==' and Error::dimension_mismatch if the
// interval is not a single nonempty interval of dimension n.
//
// Syntax:
//           J = L.tighten_domain(I);
//           J = L.tighten_domain(I, type);
//
// Inputs:
//           L - a level set of dimension n whose constraints are all '=='
//           I - a single nonempty interval of dimension n
//           type - the contractor (optional):
//             "forwardBackward" (default)   the forward-backward contractor
//             "split"                       Error::not_supported
//             "taylor"                      Error::not_supported
//             "linear"                      Error::not_supported
//
// Outputs:
//           J - an interval in I that holds every solution in I of all f_i = 0; none if there is
//             none
//
// See also: contains, is_intersecting
//
// References:
//    [1] N. Kochdumper, M. Althoff. "Reachability analysis for hybrid systems with nonlinear guard
//        sets", HSCC 2020.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   15-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger, Zhuoling Li
// CORA: contSet/@levelSet/tightenDomain.m
// CORA: specification/syntaxTree.m
// CORA: specification/syntaxTree.m:backpropagation
// CORA: specification/syntaxTree.m:plus
// CORA: specification/syntaxTree.m:minus
// CORA: specification/syntaxTree.m:times
// CORA: specification/syntaxTree.m:power
// CORA: specification/syntaxTree.m:sqrt
// CORA: specification/syntaxTree.m:exp
// CORA: specification/syntaxTree.m:sin
// CORA: specification/syntaxTree.m:cos
// CORA: specification/syntaxTree.m:tan
// CORA: specification/syntaxTree.m:mtimes
// CORA: specification/syntaxTree.m:mpower
// CORA: specification/syntaxTree.m:sum
// CORA: specification/syntaxTree.m:prod
// CORA: specification/syntaxTree.m:uminus
// CORA: specification/syntaxTree.m:uplus
// CORA: specification/syntaxTree.m:log
// CORA: specification/syntaxTree.m:asin
// CORA: specification/syntaxTree.m:acos
// CORA: specification/syntaxTree.m:atan
// CORA: specification/syntaxTree.m:sinh
// CORA: specification/syntaxTree.m:cosh
// CORA: specification/syntaxTree.m:tanh
// CORA: specification/syntaxTree.m:asinh
// CORA: specification/syntaxTree.m:acosh
// CORA: specification/syntaxTree.m:atanh
// CORALean: Specification/SyntaxTree/Operations/PeriodicFloat.lean
// CORALean: Specification/SyntaxTree/Operations/PeriodicFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "global/scalar_interval.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <math.h>
#include <optional>
#include <string>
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
    for (const Iv &b : box) {
        out.emplace_back(Tensor::from_data({b.lo}, {1, 1}), Tensor::from_data({b.hi}, {1, 1}));
    }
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
    /// the image (the poles of tan, the asymptotes of tanh) the operand is unbounded there.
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


// The steps ---------------------------------------------------------------------------------------

/// The bounds of I as host intervals.
std::vector<Iv> aux_host_box(const Interval &I) {
    const std::vector<double> lo = I.inf().data(), hi = I.sup().data();
    std::vector<Iv> box;
    box.reserve(lo.size());
    for (std::size_t i = 0; i < lo.size(); ++i) {
        box.push_back({lo[i], hi[i]});
    }
    return box;
}

/// The interval after each constraint cut the interval the previous ones left, or nothing if one
/// shows that no point satisfies it.
std::optional<std::vector<Iv>> aux_contract(const std::vector<Expr> &constraints,
                                            std::vector<Iv> box) {
    for (const Expr &f : constraints) {
        Contractor c(f, box);
        if (!c.run()) {
            return std::nullopt;
        }
        box = c.box();
    }
    return box;
}

/// The host intervals as an Interval, on the backend of `like`.
Interval aux_interval_of(const std::vector<Iv> &box, const Tensor &like) {
    std::vector<double> lo, hi;
    for (const Iv &b : box) {
        lo.push_back(b.lo);
        hi.push_back(b.hi);
    }
    const int64_t n = static_cast<int64_t>(box.size());
    return Interval(Tensor::like(like, lo, {n}), Tensor::like(like, hi, {n}));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LevelSet::tighten_domain are wrong.
void aux_check_inputs(const LevelSet &self, const std::string &type, const std::vector<CompOp> &ops,
                      const Interval &I) {
    if (!(type == "forwardBackward" || type == "split" || type == "taylor" || type == "linear")) {
        CORA_FAIL(Error::wrong_value, "the type must be forwardBackward, split, taylor or "
                                      "linear, got '" +
                                          type + "'");
    }
    if (!(type == "forwardBackward")) {
        CORA_FAIL(Error::not_supported,
                  "the contractor '" + type + "' is not ported, only forwardBackward");
    }
    if (!(std::all_of(ops.begin(), ops.end(), [](CompOp op) { return op == CompOp::eq; }))) {
        CORA_FAIL(Error::noops, std::string("all constraints must be equalities"));
    }
    if (!(!I.is_empty() && I.elem_rank() == 1 &&
          I.inf().shape() == std::vector<int64_t>({self.dim()}))) {
        CORA_FAIL(Error::dimension_mismatch, "the interval must be a single nonempty interval of " +
                                                 std::to_string(self.dim()) + " states");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The checks and the contraction ------------------------------------------------------------------

std::optional<Interval> LevelSet::tighten_domain(const Interval &I, const std::string &type) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, type, ops_, I);
    }

    // 1. the interval as host intervals
    const std::vector<Iv> box = aux_host_box(I);
    // 2. each constraint cuts the interval the previous ones left
    const std::optional<std::vector<Iv>> cut = aux_contract(eq_, box);
    // 3. no point satisfies a constraint
    if (!cut) {
        return std::nullopt;
    }
    // 4. the tighter interval
    return aux_interval_of(*cut, I.inf());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
