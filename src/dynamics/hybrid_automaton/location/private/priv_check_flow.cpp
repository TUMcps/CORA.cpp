// priv_check_flow - the sets whose flow may cross a hyperplane or level set guard
//
// A set is left out only where certainly no jump leaves it through the guard, for runs whose stay
// before the jump has a positive length. For a nonlinear flow the functions h are those that are
// at most 0 on the invariant and at least 0 on the guard: a row of the invariant whose negation is
// a row of the guard, or a constraint of one whose negation is written as one of the other. The set
// is left out if for one of them no point of the box of its zonotope has h = 0, or the growth
// sum_j dh/dx_j f_j over that box, cut to h = 0, is certified below 0. A run that only touches the
// guard is kept. For a linear flow the guard normal is turned by a row of the invariant (none: no
// set is left out) and a set is left out if the flow over its projection onto the hyperplane is
// certified strictly inward (docs/cora-differences.md).
//
// Syntax:
//           std::vector<Set> P = priv_check_flow(loc, guard, R, U_state);
//           bool in = priv_flow_inward(invariant, sys, U, guard, Z);
//
// Inputs:
//           loc - the location
//           guard - a hyperplane guard (one equality, maybe inequalities) or a level set
//           R - the sets that meet it
//           U_state - the input set in the state space (B U + c), or that of f
//           invariant - the invariant of the location
//           sys - the nonlinear flow
//           U - its input set
//           Z - the zonotope of a set
//
// Outputs:
//           P - the sets of R that the flow may carry through the guard, in their order
//           in - whether the flow points into the invariant wherever Z meets the guard
//
// See also: priv_guard_intersect, priv_sound_poly.cpp
//
// References: none (CORA cites only a thesis; the paper behind its chapter has no such check)

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       09-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: hybridDynamics/@location/checkFlow.m
// CORALean: HybridDynamics/Operations/CheckFlowFloat.lean
// CORALean: HybridDynamics/Operations/LocationGuardOrientFloat.lean
// CORALean: HybridDynamics/Operations/GuardRegionInwardFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"
#include "dynamics/hybrid_automaton/location/private/priv_float_con_zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv_sound_region.h"
#include "dynamics/linear_sys/private/priv_krylov_rounding.h"
#include "global/expr/private/priv_dyn_expr.h"
#include "global/nearest_interval.h"
#include "sets/level_set/private/priv_tighten_float.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

using namespace cora::sets;
using namespace cora::tensor;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The guard normal n and offset g as they are, or negated,
/// whichever an inequality row of the invariant certifies (the row equal to it with a right-hand
/// side at most g); none if no row does, also for an invariant that is not a polytope.
std::optional<std::pair<Tensor, double>> aux_oriented_by_row(const Location &loc,
                                                             const Polytope &guard) {
    const auto *inv = std::get_if<Polytope>(&loc.invariant());
    if (inv == nullptr) {
        return std::nullopt;
    }
    const Tensor n = guard.Ae().slice(-2, 0, 1).matrix_transpose();
    const double g = guard.be().data()[0];
    const std::vector<double> nv = n.data();
    const std::vector<double> A = inv->A().data(), b = inv->b().data();
    const std::size_t dim = nv.size(), rows = b.size();
    // whether some row i has A_i = s n and b_i <= s g
    const auto certifies = [&](double s) {
        for (std::size_t i = 0; i < rows; ++i) {
            bool same = true;
            for (std::size_t j = 0; j < dim && same; ++j) {
                same = A[i * dim + j] == s * nv[j];
            }
            if (same && b[i] <= s * g) {
                return true;
            }
        }
        return false;
    };
    if (certifies(1.0)) {
        return std::make_pair(n, g);
    }
    if (certifies(-1.0)) {
        return std::make_pair(-n, -g);
    }
    return std::nullopt;
}


// The functions of a guard ------------------------------------------------------------------------

using tensor::DynExpr;
using tensor::DynNode;

/// The node of the operation on a and b.
DynExpr aux_node(DynNode::Op op, DynExpr a = nullptr, DynExpr b = nullptr, double value = 0,
                 int index = 0) {
    return std::make_shared<const DynNode>(DynNode{op, value, index, std::move(a), std::move(b)});
}

/// Whether two trees agree in every node, constants as numbers.
bool aux_same(const DynExpr &a, const DynExpr &b) {
    if (a == nullptr || b == nullptr) {
        return a == b;
    }
    return a->op == b->op && a->value == b->value && a->index == b->index && aux_same(a->a, b->a) &&
           aux_same(a->b, b->b);
}

/// The halfspaces c'x <= d of the rows of a polytope, an equality as two.
std::vector<std::pair<std::vector<double>, double>> aux_halfspaces(const Polytope &P) {
    const HostRows rows = priv_float_rows(P);
    std::vector<std::pair<std::vector<double>, double>> out;
    out.reserve(rows.A.size() + 2 * rows.Ae.size());
    for (std::size_t i = 0; i < rows.A.size(); ++i) {
        out.emplace_back(rows.A[i], rows.b[i]);
    }
    for (std::size_t i = 0; i < rows.Ae.size(); ++i) {
        std::vector<double> negated = rows.Ae[i];
        for (double &x : negated) {
            x = -x;
        }
        out.emplace_back(rows.Ae[i], rows.be[i]);
        out.emplace_back(std::move(negated), -rows.be[i]);
    }
    return out;
}

/// The tree of c'x - d, zero coefficients left out.
DynExpr aux_row_tree(const std::vector<double> &c, double d) {
    DynExpr sum = aux_node(DynNode::Op::zero);
    for (std::size_t j = 0; j < c.size(); ++j) {
        if (c[j] != 0.0) {
            const DynExpr term =
                aux_node(DynNode::Op::mul, aux_node(DynNode::Op::constant, nullptr, nullptr, c[j]),
                         aux_node(DynNode::Op::x, nullptr, nullptr, 0, int(j)));
            sum = aux_node(DynNode::Op::add, sum, term);
        }
    }
    return aux_node(DynNode::Op::sub, sum, aux_node(DynNode::Op::constant, nullptr, nullptr, d));
}

/// The functions that the constraints of a level set bound by zero, both signs of an equality;
/// constraints without a tree left out.
std::vector<DynExpr> aux_signed(const LevelSet &G) {
    std::vector<DynExpr> out;
    for (std::size_t i = 0; i < G.equations().size(); ++i) {
        const std::optional<DynExpr> f = tensor::priv_dyn_expr(G.equations()[i]);
        if (!f) {
            continue;
        }
        out.push_back(*f);
        if (G.comp_ops()[i] == CompOp::eq) {
            out.push_back(aux_node(DynNode::Op::neg, *f));
        }
    }
    return out;
}

/// Functions at most 0 on the invariant and at least 0 on the guard.
std::vector<DynExpr> aux_outward(const Region &invariant, const Region &guard) {
    std::vector<DynExpr> out;
    const auto *P = std::get_if<Polytope>(&invariant);
    const auto *Q = std::get_if<Polytope>(&guard);
    // rows of the invariant whose negation bounds the guard
    if (P != nullptr && Q != nullptr) {
        const auto rows = aux_halfspaces(*Q);
        for (const auto &[c, d] : aux_halfspaces(*P)) {
            const bool opposed = std::any_of(rows.begin(), rows.end(), [&](const auto &s) {
                for (std::size_t j = 0; j < c.size(); ++j) {
                    if (!(s.first[j] == -c[j])) {
                        return false;
                    }
                }
                return s.second <= -d;
            });
            if (opposed) {
                out.push_back(aux_row_tree(c, d));
            }
        }
        return out;
    }
    // constraints of the invariant whose negation is written as one of the guard
    const auto *G = std::get_if<LevelSet>(&invariant);
    const auto *H = std::get_if<LevelSet>(&guard);
    if (G == nullptr || H == nullptr) {
        return out;
    }
    const std::vector<DynExpr> others = aux_signed(*H);
    for (const DynExpr &h : aux_signed(*G)) {
        const bool opposed = std::any_of(others.begin(), others.end(), [&](const DynExpr &g) {
            return aux_same(g, aux_node(DynNode::Op::neg, h)) ||
                   aux_same(h, aux_node(DynNode::Op::neg, g));
        });
        if (opposed) {
            out.push_back(h);
        }
    }
    return out;
}


// The growth along the flow -----------------------------------------------------------------------

/// An upper bound of sum_j dh/dx_j f_j over the box x of the states and u of the inputs; none
/// unless every tree is certified defined there.
std::optional<double> aux_flow_up(const std::vector<DynExpr> &f, const DynExpr &h,
                                  const std::vector<Iv> &x, const std::vector<Iv> &u) {
    std::vector<Iv> z = x;
    z.insert(z.end(), u.begin(), u.end());
    tensor::DynRanges of_h, of_f;
    if (!tensor::priv_dyn_regular(h, x, of_h)) {
        return std::nullopt;
    }
    double sum = 0.0;
    for (std::size_t j = x.size(); j-- > 0;) {
        const DynExpr slope = tensor::priv_dyn_diff(h, int(j));
        tensor::DynRanges slope_ranges;
        if (!tensor::priv_dyn_regular(slope, x, slope_ranges) ||
            !tensor::priv_dyn_regular(f[j], z, of_f)) {
            return std::nullopt;
        }
        const Iv a = tensor::priv_dyn_range(slope, x, slope_ranges);
        const Iv b = tensor::priv_dyn_range(f[j], z, of_f);
        // the products rounded up, summed from the last state
        sum = lean_mul_hi(a.lo, a.hi, b.lo, b.hi) + sum;
    }
    return sum;
}

/// The intervals of a box.
std::vector<Iv> aux_box(const Interval &I) {
    const std::vector<double> lo = I.inf().data(), hi = I.sup().data();
    std::vector<Iv> out;
    out.reserve(lo.size());
    for (std::size_t i = 0; i < lo.size(); ++i) {
        out.push_back({lo[i], hi[i]});
    }
    return out;
}


// The trees of the flow ---------------------------------------------------------------------------

/// The trees of the flow of sys; none if one of its operations has no tree.
std::optional<std::vector<DynExpr>> aux_trees(const NonlinearSys &sys) {
    std::vector<DynExpr> f;
    for (const tensor::Expr &e : sys.expressions()) {
        const std::optional<DynExpr> tree = tensor::priv_dyn_expr(e);
        if (!tree) {
            return std::nullopt;
        }
        f.push_back(*tree);
    }
    return f;
}


// The test of a function --------------------------------------------------------------------------

/// Whether h = 0 has no point in the box x, or the growth of h along the flow is below 0 at them.
bool aux_inward_at(const std::vector<DynExpr> &f, const DynExpr &h, const std::vector<Iv> &x,
                   const std::vector<Iv> &u) {
    const std::optional<std::vector<Iv>> on_guard = priv_tighten_float(h, x);
    if (!on_guard) {
        return true;
    }
    const std::optional<double> up = aux_flow_up(f, h, *on_guard, u);
    return up && *up < 0;
}


// The test of a set -------------------------------------------------------------------------------

/// Whether the flow set of some zonotope of S, projected onto a'x = d, reaches a flow along a of at
/// least 0; false if a member of a bundle is certified to have no outward flow.
bool aux_flow_along(const Location &loc, const Tensor &a, double d, const Set &S,
                    const Zonotope &U_state) {
    const Tensor &A = priv_flow_matrix(loc);
    const Tensor P = A.eye_like() - a.matmul(a.matrix_transpose());
    const int64_t n = A.shape()[0];
    const std::vector<double> flow = A.data(), uc = U_state.center().data(), nv = a.data();
    for (const Zonotope &Z : priv_zonotopes(S)) {
        // the set projected onto the hyperplane
        const Zonotope proj = Z.linear_map(P) + (a * d).squeeze(-1);
        // the fast test: the flow at the center, summed from the last term
        const std::vector<double> m = proj.center().data();
        double outward = 0;
        for (int64_t i = n - 1; i >= 0; --i) {
            double row = 0;
            for (int64_t j = n - 1; j >= 0; --j) {
                row = flow[std::size_t(i * n + j)] * m[std::size_t(j)] + row;
            }
            outward = nv[std::size_t(i)] * (row + uc[std::size_t(i)]) + outward;
        }
        if (!(outward <= 0)) {
            continue;
        }
        // the flow set A proj + V, bounded from above along the normal
        if (proj.linear_map(A).plus(U_state).support_function(a.squeeze(-1)).item() < 0) {
            return false;
        }
    }
    return true;
}

/// Whether the flow of a nonlinear location may carry some zonotope of S through the guard.
bool aux_may_leave(const Location &loc, const Region &guard, const Set &S,
                   const Zonotope &U_state) {
    const auto *sys = std::get_if<NonlinearSys>(&loc.flow());
    if (sys == nullptr) {
        return true;
    }
    const std::optional<Zonotope> U =
        sys->input_dim() > 0 ? std::optional<Zonotope>(U_state) : std::nullopt;
    const std::vector<Zonotope> members = priv_zonotopes(S);
    return std::none_of(members.begin(), members.end(), [&](const Zonotope &Z) {
        return priv_flow_inward(loc.invariant(), *sys, U, guard, Z);
    });
}

/// The sets of R that pass the test, in their order.
template <class F>
std::vector<Set> aux_kept(const std::vector<Set> &R, F keep) {
    std::vector<Set> out;
    std::copy_if(R.begin(), R.end(), std::back_inserter(out), keep);
    return out;
}

/// The sets whose linear flow is not certified inward, the normal oriented by a row of the
/// invariant; all of them where no row certifies a side.
std::vector<Set> aux_linear(const Location &loc, const Polytope &guard, const std::vector<Set> &R,
                            const Zonotope &U_state) {
    const auto oriented = aux_oriented_by_row(loc, guard);
    if (!oriented) {
        return R;
    }
    return priv_check_flow_outward(loc, oriented->first, oriented->second, R, U_state);
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool priv_flow_inward(const Region &invariant, const NonlinearSys &sys,
                      const std::optional<Zonotope> &U, const Region &guard, const Zonotope &Z,
                      int depth) {
    // 1. the trees of the flow
    const std::optional<std::vector<DynExpr>> f = aux_trees(sys);
    // 2. no certificate without them
    if (!f) {
        return false;
    }
    // 3. the box of the inputs
    const std::vector<Iv> u = U ? aux_box(U->interval()) : std::vector<Iv>{};
    // 4. the functions that bound the invariant and the guard from opposite sides
    const std::vector<DynExpr> outward = aux_outward(invariant, guard);
    // 5. whether one certifies every piece of the set
    return !outward.empty() && priv_all_pieces(Z, depth, [&](const Zonotope &P) {
        const std::vector<Iv> x = aux_box(P.interval());
        return std::any_of(outward.begin(), outward.end(),
                           [&](const DynExpr &h) { return aux_inward_at(*f, h, x, u); });
    });
}

std::vector<Set> priv_check_flow_outward(const Location &loc, const Tensor &a, double d,
                                         const std::vector<Set> &R, const Zonotope &U_state) {
    // 1. a set stays unless its flow is certified strictly against the normal
    return aux_kept(R, [&](const Set &S) { return aux_flow_along(loc, a, d, S, U_state); });
}

std::vector<Set> priv_check_flow(const Location &loc, const LevelSet &guard,
                                 const std::vector<Set> &R, const Zonotope &U_state) {
    // 1. a set stays unless the flow certainly points into the invariant
    return aux_kept(R, [&](const Set &S) { return aux_may_leave(loc, Region(guard), S, U_state); });
}

std::vector<Set> priv_check_flow(const Location &loc, const Polytope &guard,
                                 const std::vector<Set> &R, const Zonotope &U_state) {
    // 1. a linear flow: the normal oriented by a row of the invariant
    if (std::holds_alternative<LinearSys>(loc.flow())) {
        return aux_linear(loc, guard, R, U_state);
    }
    // 2. a nonlinear flow: the sets it may carry through the guard
    return aux_kept(R, [&](const Set &S) { return aux_may_leave(loc, Region(guard), S, U_state); });
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
