// priv_tighten_float - one constraint of CORALean LevelSet.tightenDomainFloat, at nearest
//
// See also: priv_tighten_float.h

// Authors:       Claude Sonnet 5.6, Claude Opus 5.6
// Written:       22-December-2026
// Last update:   28-December-2026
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
#include "sets/level_set/private/priv_inverse.h"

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
// The series --------------------------------------------------------------------------------------

/// exp and log are inverted below 2^p / 2 with p = 20.
constexpr double kSmall = 524288.0;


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
        const double half_pi = 0.5 * priv_pi();
        switch (e->op) {
        case DynNode::Op::pow:
            return e->index > 0 ? down(e->a, priv_inverse_power(e->index, t, a), cut) : Cut(cut);
        case DynNode::Op::sqrt:
            return down(e->a, priv_inverse_sqrt(t, a), cut);
        case DynNode::Op::exp:
            return range(e).hi <= kSmall ? down(e->a, priv_inverse_exp(t, a), cut) : Cut(cut);
        case DynNode::Op::log:
            return range(e).hi <= kSmall
                       ? (*this)(e->a, priv_meet(a, {std::exp(t.lo), std::exp(t.hi)}), cut)
                       : Cut(cut);
        // the periodic functions, tan within one period only
        case DynNode::Op::sin:
        case DynNode::Op::cos:
            return (*this)(e->a, priv_inverse_periodic(e->op, t, a), cut);
        case DynNode::Op::tan:
            return -half_pi < a.lo && a.hi < half_pi
                       ? (*this)(e->a, priv_inverse_periodic(e->op, t, a), cut)
                       : Cut(cut);
        case DynNode::Op::atan:
            return down(e->a, priv_inverse_atan(t, a), cut);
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
