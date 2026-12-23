// priv_dyn_expr - CORALean trees (DynExpr) at nearest: derivatives, ranges, domain check
//
// See also: priv_dyn_expr.h

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORALean trees of the dynamics and of the level sets
// CORA.cpp: coracpp/expr/enclose

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/expr/private/priv_dyn_expr.h"
#include "cora/global/expr.h"
#include "global/nearest_interval.h"

#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cora::tensor {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Numbers -----------------------------------------------------------------------------------------

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();


// The elementary functions ------------------------------------------------------------------------

/// cos over [l, u]: monotone where sin has a certified sign, else the midpoint form.
Iv aux_cos(const Iv &a) {
    const double m = 0.5 * (a.lo + a.hi);
    const double r = priv_max(a.hi - m, m - a.lo);
    if (0 <= std::sin(m) - r) {
        return {std::cos(a.hi), std::cos(a.lo)};
    }
    if (std::sin(m) + r <= 0) {
        return {std::cos(a.lo), std::cos(a.hi)};
    }
    return {priv_max(-1.0, std::cos(m) - r), priv_min(1.0, std::cos(m) + r)};
}

/// sin over [l, u]: monotone where cos has a certified sign, else the midpoint form.
Iv aux_sin(const Iv &a) {
    const double m = 0.5 * (a.lo + a.hi);
    const double r = priv_max(a.hi - m, m - a.lo);
    if (0 <= std::cos(m) - r) {
        return {std::sin(a.lo), std::sin(a.hi)};
    }
    if (std::cos(m) + r <= 0) {
        return {std::sin(a.hi), std::sin(a.lo)};
    }
    return {priv_max(-1.0, std::sin(m) - r), priv_min(1.0, std::sin(m) + r)};
}

/// tan of the bounds where certified free of poles (narrower than 3.125, cos of one sign), else
/// NaN.
Iv aux_tan(const Iv &a) {
    const double cl = std::cos(a.lo), ch = std::cos(a.hi);
    if (a.hi - a.lo < 3.125 && ((0 < cl && 0 < ch) || (cl < 0 && ch < 0))) {
        return {std::tan(a.lo), std::tan(a.hi)};
    }
    return {kNaN, kNaN};
}

/// The square root: below a / sqrt(a), 0 where sqrt(a) is not above 0.
Iv aux_sqrt(const Iv &a) {
    const double s = std::sqrt(a.lo);
    return {0 < s ? priv_max(0.0, a.lo) / s : 0.0, std::sqrt(a.hi)};
}


// The tree ----------------------------------------------------------------------------------------

/// A new node.
DynExpr aux_node(DynNode::Op op, DynExpr a = nullptr, DynExpr b = nullptr, double value = 0,
                 int index = 0) {
    return std::make_shared<const DynNode>(DynNode{op, value, index, std::move(a), std::move(b)});
}

/// The operation of an ExprOp, none where the trees lack it.
std::optional<DynNode::Op> aux_op(ExprOp op, double value) {
    switch (op) {
    case ExprOp::add:
        return DynNode::Op::add;
    case ExprOp::sub:
        return DynNode::Op::sub;
    case ExprOp::mul:
        return DynNode::Op::mul;
    case ExprOp::div:
        return DynNode::Op::div;
    case ExprOp::neg:
        return DynNode::Op::neg;
    // the elementary functions
    case ExprOp::sin:
        return DynNode::Op::sin;
    case ExprOp::cos:
        return DynNode::Op::cos;
    case ExprOp::tan:
        return DynNode::Op::tan;
    case ExprOp::atan:
        return DynNode::Op::atan;
    case ExprOp::exp:
        return DynNode::Op::exp;
    case ExprOp::log:
        return DynNode::Op::log;
    case ExprOp::pow:
        return DynNode::Op::pow;
    case ExprOp::rpow:
        return value == 0.5 ? std::optional<DynNode::Op>(DynNode::Op::sqrt) : std::nullopt;
    default:
        return std::nullopt;
    }
}

/// The converted nodes of one expression, so that shared subtrees stay shared.
struct Converter {
    std::unordered_map<const void *, DynExpr> done;

    std::optional<DynExpr> operator()(const Expr &e) {
        if (const auto it = done.find(e.id()); it != done.end()) {
            return it->second;
        }
        // a constant or a state is a leaf, an operation a node over its converted operands
        const ExprView v = e.view();
        DynExpr out;
        if (v.op == ExprOp::constant) {
            out = aux_node(DynNode::Op::constant, nullptr, nullptr, v.value);
        } else if (v.op == ExprOp::var) {
            out = aux_node(DynNode::Op::x, nullptr, nullptr, 0, v.index);
        } else {
            const std::optional<DynNode::Op> op = aux_op(v.op, v.value);
            if (!op) {
                return std::nullopt;
            }
            const bool binary = v.op == ExprOp::add || v.op == ExprOp::sub || v.op == ExprOp::mul ||
                                v.op == ExprOp::div;
            const std::optional<DynExpr> a = (*this)(v.a);
            const std::optional<DynExpr> b = binary ? (*this)(v.b) : DynExpr();
            if (!a || !b) {
                return std::nullopt;
            }
            out = aux_node(*op, *a, *b, 0, v.op == ExprOp::pow ? v.index : 0);
        }
        done.emplace(e.id(), out);
        return out;
    }
};


// The derivative ----------------------------------------------------------------------------------

bool aux_is_zero(const DynExpr &e) { return e->op == DynNode::Op::zero; }

/// a + b, a zero summand dropped.
DynExpr aux_add(const DynExpr &a, const DynExpr &b) {
    if (aux_is_zero(a)) {
        return b;
    }
    return aux_is_zero(b) ? a : aux_node(DynNode::Op::add, a, b);
}

/// -a, the negation of zero a zero.
DynExpr aux_negate(const DynExpr &a) { return aux_is_zero(a) ? a : aux_node(DynNode::Op::neg, a); }

/// a - b, a zero operand dropped.
DynExpr aux_subtract(const DynExpr &a, const DynExpr &b) {
    if (aux_is_zero(b)) {
        return a;
    }
    return aux_is_zero(a) ? aux_negate(b) : aux_node(DynNode::Op::sub, a, b);
}

/// a * b, a zero factor a zero, a one factor dropped.
DynExpr aux_multiply(const DynExpr &a, const DynExpr &b) {
    if (aux_is_zero(a) || aux_is_zero(b)) {
        return aux_node(DynNode::Op::zero);
    }
    if (a->op == DynNode::Op::one) {
        return b;
    }
    return b->op == DynNode::Op::one ? a : aux_node(DynNode::Op::mul, a, b);
}

/// a / b, a zero numerator a zero.
DynExpr aux_divide(const DynExpr &a, const DynExpr &b) {
    return aux_is_zero(a) ? a : aux_node(DynNode::Op::div, a, b);
}

/// a^k, a^0 a one and a^1 the base.
DynExpr aux_pow(const DynExpr &a, int k) {
    if (k == 0) {
        return aux_node(DynNode::Op::one);
    }
    return k == 1 ? a : aux_node(DynNode::Op::pow, a, nullptr, 0, k);
}

/// The derivatives by one state, each node once.
struct Differ {
    int i;
    std::unordered_map<const DynNode *, DynExpr> done;

    DynExpr operator()(const DynExpr &e) {
        if (const auto it = done.find(e.get()); it != done.end()) {
            return it->second;
        }
        DynExpr out = rule(e);
        done.emplace(e.get(), out);
        return out;
    }

    // NOLINT(length): one case per operation
    DynExpr rule(const DynExpr &e) {
        using Op = DynNode::Op;
        const DynExpr &a = e->a, &b = e->b;
        switch (e->op) {
        case Op::x:
            return aux_node(e->index == i ? Op::one : Op::zero);
        case Op::add:
            return aux_add((*this)(a), (*this)(b));
        case Op::sub:
            return aux_subtract((*this)(a), (*this)(b));
        case Op::mul:
            return aux_add(aux_multiply((*this)(a), b), aux_multiply(a, (*this)(b)));
        // (a' - (a / b) b') / b
        case Op::div:
            return aux_divide(aux_subtract((*this)(a), aux_multiply(e, (*this)(b))), b);
        // the chain rule of the functions of one operand
        case Op::neg:
            return aux_negate((*this)(a));
        case Op::sin:
            return aux_multiply(aux_node(Op::cos, a), (*this)(a));
        case Op::cos:
            return aux_negate(aux_multiply(aux_node(Op::sin, a), (*this)(a)));
        case Op::exp:
            return aux_multiply(aux_node(Op::exp, a), (*this)(a));
        case Op::sqrt:
            return aux_divide((*this)(a),
                              aux_node(Op::mul, aux_node(Op::constant, nullptr, nullptr, 2),
                                       aux_node(Op::sqrt, a)));
        case Op::log:
            return aux_divide((*this)(a), a);
        // tan and pow build the inner power first
        case Op::tan: {
            const DynExpr square = aux_node(Op::pow, aux_node(Op::tan, a), nullptr, 0, 2);
            return aux_multiply(aux_node(Op::add, aux_node(Op::one), square), (*this)(a));
        }
        case Op::atan:
            return aux_divide((*this)(a), aux_node(Op::add, aux_node(Op::one),
                                                   aux_node(Op::pow, a, nullptr, 0, 2)));
        case Op::pow: {
            const int k = e->index;
            if (k == 0) {
                return aux_node(Op::zero);
            }
            if (k == 1) {
                return (*this)(a);
            }
            const DynExpr c = aux_node(Op::constant, nullptr, nullptr, double(k));
            return aux_multiply(aux_multiply(c, aux_pow(a, k - 1)), (*this)(a));
        }
        default:
            return aux_node(Op::zero);
        }
    }
};


// The ranges --------------------------------------------------------------------------------------

/// The range of a node from the box.
// NOLINT(length): one case per operation
Iv aux_range(const DynNode &n, const std::vector<Iv> &box, DynRanges &ranges) {
    using Op = DynNode::Op;
    const auto of = [&](const DynExpr &e) { return priv_dyn_range(e, box, ranges); };
    switch (n.op) {
    // leaves and the arithmetic operations
    case Op::zero:
        return priv_point(0);
    case Op::one:
        return priv_point(1);
    case Op::constant:
        return priv_point(n.value);
    case Op::x:
        return std::size_t(n.index) < box.size() ? box[std::size_t(n.index)] : priv_point(0);
    case Op::add:
        return priv_plus(of(n.a), of(n.b));
    case Op::sub:
        return priv_minus(of(n.a), of(n.b));
    case Op::mul:
        return priv_times(of(n.a), of(n.b));
    case Op::div:
        return priv_rdivide(of(n.a), of(n.b));
    case Op::neg:
        return priv_neg(of(n.a));
    // the elementary functions
    case Op::sin:
        return aux_sin(of(n.a));
    case Op::cos:
        return aux_cos(of(n.a));
    case Op::tan:
        return aux_tan(of(n.a));
    // the monotone functions: the values at the two ends
    case Op::atan: {
        const Iv a = of(n.a);
        return {std::atan(a.lo), std::atan(a.hi)};
    }
    case Op::exp: {
        const Iv a = of(n.a);
        return {std::exp(a.lo), std::exp(a.hi)};
    }
    case Op::log: {
        const Iv a = of(n.a);
        return {std::log(a.lo), std::log(a.hi)};
    }
    case Op::sqrt:
        return aux_sqrt(of(n.a));
    case Op::pow:
        // a negative exponent is the reciprocal of the positive power
        return n.index >= 0 ? priv_int_power(of(n.a), n.index)
                            : priv_rdivide(priv_point(1), priv_int_power(of(n.a), -n.index));
    }
    return priv_point(0);
}

/// Whether the interval is certified to exclude 0.
bool aux_excludes_zero(const Iv &a) { return 0 < a.lo || a.hi < 0; }

/// The check of the nodes, each once.
bool aux_regular(const DynExpr &e, const std::vector<Iv> &box, DynRanges &ranges,
                 std::unordered_map<const DynNode *, bool> &seen) {
    using Op = DynNode::Op;
    if (!e) {
        return true;
    }
    if (const auto it = seen.find(e.get()); it != seen.end()) {
        return it->second;
    }
    bool ok = e->op != Op::x || std::size_t(e->index) < box.size();
    ok = ok && aux_regular(e->a, box, ranges, seen) && aux_regular(e->b, box, ranges, seen);
    // the operation itself: its operand in the domain over the box
    if (ok) {
        const auto of = [&](const DynExpr &c) { return priv_dyn_range(c, box, ranges); };
        switch (e->op) {
        case Op::div:
            ok = aux_excludes_zero(of(e->b));
            break;
        // sqrt and log need a positive operand, tan no pole
        case Op::sqrt:
        case Op::log:
            ok = 0 < of(e->a).lo;
            break;
        case Op::tan: {
            const Iv t = aux_tan(of(e->a));
            ok = !std::isnan(t.lo);
            break;
        }
        case Op::pow:
            ok = e->index >= 0 || aux_excludes_zero(priv_int_power(of(e->a), -e->index));
            break;
        default:
            break;
        }
    }
    seen.emplace(e.get(), ok);
    return ok;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::optional<DynExpr> priv_dyn_expr(const Expr &f) { return Converter{}(f); }

DynExpr priv_dyn_diff(const DynExpr &e, int i) { return Differ{i, {}}(e); }

Iv priv_dyn_range(const DynExpr &e, const std::vector<Iv> &box, DynRanges &ranges) {
    // 1. a node seen before keeps its range
    if (const auto it = ranges.find(e.get()); it != ranges.end()) {
        return it->second;
    }
    // 2. else its range from those of its operands, remembered
    const Iv r = aux_range(*e, box, ranges);
    ranges.emplace(e.get(), r);
    return r;
}

bool priv_dyn_regular(const DynExpr &e, const std::vector<Iv> &box, DynRanges &ranges) {
    // 1. each node of the tree once
    std::unordered_map<const DynNode *, bool> seen;
    return aux_regular(e, box, ranges, seen);
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
