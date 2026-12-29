// priv_tighten_tree - one constraint of the forward-backward contraction of its syntax tree
//
// See also: priv_tighten_tree.h

// Authors:       Claude Opus 5.6, Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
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
// CORA.cpp: coracpp/levelSet/functions

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/level_set/private/priv_tighten_tree.h"
#include "cora/global/expr.h"
#include "global/exact_rational.h"
#include "global/expr/private/priv_dyn_expr.h"
#include "global/nearest_interval.h"
#include "sets/level_set/private/priv_inverse.h"

#include <cmath>
#include <cstddef>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

using cora::Iv;
using cora::tensor::DynNode;
using cora::tensor::DynRanges;
using cora::tensor::Expr;
using cora::tensor::ExprOp;
using cora::tensor::ExprView;

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The bound ---------------------------------------------------------------------------------------

/// The bound of the series, 2^p / 2 with p = 20.
constexpr double kSmall = 524288.0;


// The ranges --------------------------------------------------------------------------------------

/// The range of a function that the trees of tighten_domain have too, over the operand's range a.
Iv aux_known(DynNode::Op op, const Iv &a) {
    const auto x = std::make_shared<const DynNode>(DynNode{DynNode::Op::x, 0, 0, nullptr, nullptr});
    DynRanges ranges;
    return tensor::priv_dyn_range(std::make_shared<const DynNode>(DynNode{op, 0, 0, x, nullptr}),
                                  {a}, ranges);
}

/// The range of cos. Over an empty interval (lo > hi) the ends pass for a rising and for a falling
/// arch: the falling one, as in CORALean, so that the result stays empty.
Iv aux_cos(const Iv &a) {
    if (a.hi < a.lo) {
        const double m = 0.5 * (a.lo + a.hi), r = priv_max(a.hi - m, m - a.lo);
        if (0 <= std::sin(m) - r) {
            return {std::cos(a.hi), std::cos(a.lo)};
        }
    }
    return aux_known(DynNode::Op::cos, a);
}

/// The range of cosh: from 1, or the end nearer to 0, to the value at the end farther from it.
Iv aux_cosh(const Iv &a) {
    const double lower = a.hi <= 0 ? std::cosh(a.hi) : 0 <= a.lo ? std::cosh(a.lo) : 1.0;
    return {lower, std::cosh(priv_max(-a.lo, a.hi))};
}

/// atanh(x) = log((1 + x) / (1 - x)) / 2; a bound from below is of a ratio of at least 1.
double aux_atanh(double x, bool upper) {
    if (!upper && x < 0) {
        return -aux_atanh(-x, true);
    }
    const double ratio = (1.0 + x) / (1.0 - x);
    return 0.5 * std::log(upper ? ratio : priv_max(1.0, ratio));
}

/// Whether (1 + v) / (1 - v) <= 2^19 for a v < 1, decided exactly.
bool aux_ratio_small(double v) {
    const ExactRational one(1), x = ExactRational::from_double(v);
    return (one + x) / (one - x) <= ExactRational::from_double(kSmall);
}

/// The range of the function over the operand's range a; none where it is not certified: outside
/// the domain, or above the bound of the series.
// NOLINT(length): one case per function
std::optional<Iv> aux_function(ExprOp op, const Iv &a) {
    const auto keep = [](bool certified, const Iv &r) {
        return certified ? std::optional<Iv>(r) : std::nullopt;
    };
    const bool below = a.hi <= kSmall && -a.lo <= kSmall, unit = -1 <= a.lo && a.hi <= 1;
    switch (op) {
    // the functions of tighten_domain
    case ExprOp::sin:
        return aux_known(DynNode::Op::sin, a);
    case ExprOp::cos:
        return aux_cos(a);
    case ExprOp::atan:
        return aux_known(DynNode::Op::atan, a);
    case ExprOp::tan: {
        const double q = 0.5 * priv_pi();
        return keep(-q < a.lo && a.hi < q && 0 < std::cos(a.lo) && 0 < std::cos(a.hi),
                    {std::tan(a.lo), std::tan(a.hi)});
    }
    case ExprOp::exp: {
        const Iv r = aux_known(DynNode::Op::exp, a);
        return keep(a.hi <= kSmall && r.hi <= kSmall, r);
    }
    case ExprOp::log: {
        const Iv r = aux_known(DynNode::Op::log, a);
        return keep(1 <= a.lo && a.lo <= kSmall && r.hi <= kSmall, r);
    }
    // the inverses of sin and cos
    case ExprOp::asin:
        return keep(unit, {std::asin(a.lo), std::asin(a.hi)});
    case ExprOp::acos:
        return keep(unit, {std::acos(a.hi), std::acos(a.lo)});
    // the hyperbolic functions
    case ExprOp::sinh: {
        const Iv r = {std::sinh(a.lo), std::sinh(a.hi)};
        return keep(below && r.hi <= 0.5 * (kSmall - 1), r);
    }
    case ExprOp::cosh: {
        const Iv r = aux_cosh(a);
        return keep(below && r.hi <= 0.5 * kSmall, r);
    }
    case ExprOp::tanh: {
        const Iv r = {std::tanh(a.lo), std::tanh(a.hi)};
        return keep(a.hi <= kSmall && r.hi < 1 && aux_ratio_small(r.hi), r);
    }
    // their inverses
    case ExprOp::asinh: {
        const Iv r = {std::asinh(a.lo), std::asinh(a.hi)};
        return keep(a.lo <= 0.5 * (kSmall - 1) && r.hi <= kSmall && -r.lo <= kSmall, r);
    }
    case ExprOp::acosh: {
        const Iv r = {std::acosh(a.lo), std::acosh(a.hi)};
        return keep(1 <= a.lo && a.lo <= 0.5 * kSmall && r.hi <= kSmall, r);
    }
    case ExprOp::atanh: {
        if (!(-1 < a.lo && a.hi < 1)) {
            return std::nullopt;
        }
        const Iv r = {aux_atanh(a.lo, false), aux_atanh(a.hi, true)};
        return keep((a.lo < 0 || aux_ratio_small(a.lo)) && r.hi <= kSmall, r);
    }
    default:
        return std::nullopt;
    }
}


// The inverses ------------------------------------------------------------------------------------

/// sin(t) within prev, t cut to [-pi/2, pi/2] where it starts below; none below that.
std::optional<Iv> aux_inverse_asin(const Iv &t, const Iv &prev) {
    const double q = 0.5 * priv_pi();
    if (t.hi < -q) {
        return std::nullopt;
    }
    return priv_meet(prev, aux_known(DynNode::Op::sin, t.lo < -q ? Iv{-q, q} : t));
}

/// The operand in [0, inf) of acos or acosh, by cos or cosh, within prev; none for a negative t.
std::optional<Iv> aux_inverse_nonnegative(ExprOp op, const Iv &t, const Iv &prev) {
    if (t.hi < 0) {
        return std::nullopt;
    }
    const Iv cut = {priv_max(t.lo, 0.0), t.hi};
    return priv_meet(prev, op == ExprOp::acos ? aux_cos(cut) : aux_cosh(cut));
}

/// The two mirrored solutions of cosh within prev; none for t below 1.
std::optional<Iv> aux_inverse_cosh(const Iv &t, const Iv &prev) {
    if (t.hi < 1) {
        return std::nullopt;
    }
    return priv_meet(prev,
                     priv_signed_roots(std::acosh(priv_max(t.lo, 1.0)), std::acosh(t.hi), prev));
}

/// atanh(t) within prev, the bound of prev where t reaches -1 or 1. The hull of the two ends: below
/// 0 they are computed by mirrored formulas, which at nearest may cross by one ulp at a point t.
Iv aux_inverse_tanh(const Iv &t, const Iv &prev) {
    const double lo = priv_max(t.lo, -1.0), hi = priv_min(t.hi, 1.0);
    const double a = 0 < 1.0 + lo ? aux_atanh(lo, false) : prev.lo;
    const double b = 0 < 1.0 - hi ? aux_atanh(hi, true) : prev.hi;
    return priv_meet(prev, {priv_min(a, b), priv_max(a, b)});
}

/// The part of the operand's range prev whose values can lie in t; none if there is none.
std::optional<Iv> aux_inverse(ExprOp op, const Iv &t, const Iv &prev) {
    switch (op) {
    // the inverses of tighten_domain
    case ExprOp::sin:
        return priv_inverse_periodic(DynNode::Op::sin, t, prev);
    case ExprOp::cos:
        return priv_inverse_periodic(DynNode::Op::cos, t, prev);
    case ExprOp::tan:
        return priv_inverse_periodic(DynNode::Op::tan, t, prev);
    case ExprOp::atan:
        return priv_inverse_atan(t, prev);
    case ExprOp::exp:
        return priv_inverse_exp(t, prev);
    case ExprOp::log:
        return priv_meet(prev, {std::exp(t.lo), std::exp(t.hi)});
    // the inverse functions
    case ExprOp::asin:
        return aux_inverse_asin(t, prev);
    case ExprOp::acos:
    case ExprOp::acosh:
        return aux_inverse_nonnegative(op, t, prev);
    case ExprOp::asinh:
        return priv_meet(prev, {std::sinh(t.lo), std::sinh(t.hi)});
    case ExprOp::atanh:
        return priv_meet(prev, {std::tanh(t.lo), std::tanh(t.hi)});
    // the hyperbolic functions
    case ExprOp::sinh:
        return priv_meet(prev, {std::asinh(t.lo), std::asinh(t.hi)});
    case ExprOp::cosh:
        return aux_inverse_cosh(t, prev);
    default:
        return aux_inverse_tanh(t, prev);
    }
}


// The two passes ----------------------------------------------------------------------------------

/// The ranges of the nodes over the box, then the way back.
class Tree {
  public:
    explicit Tree(const std::vector<Iv> &box) : box_(box), cut_(box) {}

    /// The range of e over the box, none where a node of it is not taken or not certified.
    std::optional<Iv> forward(const Expr &e) {
        if (const auto it = ranges_.find(e.id()); it != ranges_.end()) {
            return it->second;
        }
        const std::optional<Iv> r = range(e.view());
        if (r) {
            ranges_.emplace(e.id(), *r);
        }
        return r;
    }

    /// Cuts the box to where e can take a value in t; false where it cannot.
    // NOLINT(length): one case per operation
    bool backward(const Expr &e, const Iv &t) {
        const ExprView v = e.view();
        // a constant is no node, and an empty target is not passed on: no point reaches it
        if (v.op == ExprOp::constant) {
            return true;
        }
        if (t.hi < t.lo) {
            return false;
        }
        switch (v.op) {
        case ExprOp::var: {
            Iv &x = cut_[std::size_t(v.index)];
            x = priv_meet(t, x);
            return !(x.hi < x.lo);
        }
        case ExprOp::neg:
            return backward(v.a, priv_meet(at(v.a), priv_neg(t)));
        // the two operands, each by the range of the other
        case ExprOp::add:
            return backward(v.a, priv_meet(at(v.a), priv_minus(t, at(v.b)))) &&
                   backward(v.b, priv_meet(at(v.b), priv_minus(t, at(v.a))));
        case ExprOp::sub:
            return backward(v.a, priv_meet(at(v.a), priv_plus(t, at(v.b)))) &&
                   backward(v.b, priv_meet(at(v.b), priv_minus(at(v.a), t)));
        case ExprOp::mul:
            return backward(v.a, factor(t, at(v.a), at(v.b))) &&
                   backward(v.b, factor(t, at(v.b), at(v.a)));
        case ExprOp::pow:
            return operand(v, priv_inverse_power(v.index, t, at(v.a)));
        case ExprOp::rpow:
            return operand(v, priv_inverse_sqrt(t, at(v.a)));
        default:
            return operand(v, aux_inverse(v.op, t, at(v.a)));
        }
    }

    const std::vector<Iv> &cut() const { return cut_; }

  private:
    /// The range of a node from those of its operands.
    // NOLINT(length): one case per operation
    std::optional<Iv> range(const ExprView &v) {
        // the leaves
        if (v.op == ExprOp::constant) {
            return priv_point(v.value);
        }
        if (v.op == ExprOp::var) {
            return std::size_t(v.index) < box_.size()
                       ? std::optional<Iv>(box_[std::size_t(v.index)])
                       : std::nullopt;
        }
        const std::optional<Iv> a = forward(v.a);
        if (!a) {
            return std::nullopt;
        }
        switch (v.op) {
        // the operations of two operands
        case ExprOp::add:
        case ExprOp::sub:
        case ExprOp::mul: {
            const std::optional<Iv> b = forward(v.b);
            if (!b) {
                return std::nullopt;
            }
            return v.op == ExprOp::add   ? priv_plus(*a, *b)
                   : v.op == ExprOp::sub ? priv_minus(*a, *b)
                                         : priv_times(*a, *b);
        }
        case ExprOp::neg:
            return priv_neg(*a);
        // CORA's tree has no quotient and no negative or real exponent but the square root
        case ExprOp::pow:
            return v.index >= 1 ? std::optional<Iv>(priv_int_power(*a, v.index)) : std::nullopt;
        case ExprOp::rpow:
            return v.value == 0.5 && 0 <= a->lo
                       ? std::optional<Iv>(aux_known(DynNode::Op::sqrt, *a))
                       : std::nullopt;
        case ExprOp::div:
            return std::nullopt;
        default:
            return aux_function(v.op, *a);
        }
    }

    /// The range of a node that the first pass reached.
    Iv at(const Expr &e) const { return ranges_.at(e.id()); }

    /// The factor in prev of a product in t; a quotient only where the other one excludes 0.
    static Iv factor(const Iv &t, const Iv &prev, const Iv &other) {
        return 0 < other.lo || other.hi < 0 ? priv_meet(prev, priv_rdivide(t, other)) : prev;
    }

    /// The operand of the node narrowed to r, false where r is none.
    bool operand(const ExprView &v, const std::optional<Iv> &r) { return r && backward(v.a, *r); }

    const std::vector<Iv> &box_;
    std::vector<Iv> cut_;
    std::unordered_map<const void *, Iv> ranges_;
};

} // namespace


// ===========================================  MAIN  =========================================== //

std::optional<TreeCut> priv_tighten_tree(const Expr &f, const std::vector<Iv> &box) {
    // 1. the ranges of the nodes, none where one is not certified
    Tree tree(box);
    const std::optional<Iv> value = tree.forward(f);
    // 2. a node that is not certified
    if (!value) {
        return std::nullopt;
    }
    // 3. 0 pushed back from the root, no point where a node cannot reach it
    if (!tree.backward(f, priv_meet(priv_point(0), *value))) {
        return TreeCut();
    }
    // 4. the cut box
    return TreeCut(tree.cut());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
