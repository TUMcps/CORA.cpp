// priv_reach_backward_interval - the backward reachable sets of a linear system over the steps
//
// The time-interval sets of the two algorithms that have them: the outer approximation of AE and
// the inner approximation of EA [1]. AE intersects the convex hull of the target at both ends of a
// step, enlarged by the curvature of the backward flow and the disturbance, with the halfspaces
// that the support functions of the particular solutions give, as a constrained zonotope. EA takes
// the convex hull of two constrained zonotopes at the ends of the step, each a box of the target
// reduced by the curvature and the disturbance and cut to the Minkowski difference of a polytope,
// and subtracts the explicit solution of the input. The time interval [-t_k, -t_{k-1}] of step k
// starts at t = 0; the sets of EA stop at the first empty one.
//
// Syntax:
//           std::vector<Set> S = priv_reach_backward_ae_timeinterval(sys, problem, dt, terms);
//           std::vector<Set> S = priv_reach_backward_ea_timeinterval(sys, problem, dt, terms);
//
// Inputs:
//           sys - a linear system
//           problem - the target set (bounded), the input set, the disturbance set and t_final
//           dt - the step size
//           terms - the order of the series of the particular solutions
//
// Outputs:
//           S - the set of each step as a constrained zonotope
//
// See also: priv_reach_backward.h, backward_ae.h, backward_ea.h
//
// References:
//    [1] M. Wetzlinger, M. Althoff. "Backward reachability analysis of perturbed continuous-time
//        linear systems using set propagation", arXiv:2310.19083, 2023.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_reach_backward_AE_timeinterval.m
// CORA: contDynamics/@linearSys/private/priv_reach_backward_EA_timeinterval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/backward_problem.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_reach_backward.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Support functions and interval matrices ---------------------------------------------------------

/// For each row d of D (r, n): d'c + |d' G| 1, the support function of Z in the rows, the center
/// entering with `sign`.
Tensor aux_support_rows(const Tensor &D, const Zonotope &Z, double sign) {
    const int64_t n = D.size(1), rows = D.size(0);
    Tensor total = D.matmul((Z.center() * sign).reshape(Shape{n, 1})).reshape(Shape{rows});
    if (Z.nr_generators() > 0) {
        total = total + D.matmul(Z.generators().matrix_transpose()).abs().sum(1);
    }
    return total;
}

/// The support function of the set S in each row of D.
Tensor aux_set_support_rows(const ContSet &S, const Tensor &D, double sign) {
    std::vector<double> values;
    for (int64_t i = 0; i < D.size(0); ++i) {
        const Tensor row = D.slice(0, i, i + 1).reshape(Shape{D.size(1)}) * sign;
        values.push_back(S.support_function(row).item());
    }
    return Tensor::like(D, values, Shape{D.size(0)});
}

/// The vector with its two halves exchanged: [v(n+1:end); v(1:n)].
Tensor aux_swap(const Tensor &v, int64_t n) {
    return Tensor::concat({v.slice(0, n, 2 * n), v.slice(0, 0, n)}, 0);
}

/// The center and the generator rows of the interval matrix M times the set (c, G): the center
/// m c and the generators [G m', diag(r (|c| + sum |G|))], with m and r the center and the radius.
std::pair<Tensor, Tensor> aux_interval_times(const Interval &M, const Tensor &c, const Tensor &G) {
    const int64_t n = c.size(0);
    const Tensor m = (M.infimum() + M.supremum()) * 0.5, r = (M.supremum() - M.infimum()) * 0.5;
    const Tensor extent = c.abs() + (G.size(0) > 0 ? G.abs().sum(0) : c.zeros_like());
    const Tensor diag = c.eye_like(n).multiply(r.matmul(extent.reshape(Shape{n, 1})));
    return {m.matmul(c.reshape(Shape{n, 1})).reshape(Shape{n}),
            Tensor::concat({G.matmul(m.matrix_transpose()), diag}, 0)};
}

/// The interval matrix times a constrained zonotope: the constraints get n zero columns.
ConZonotope aux_interval_times(const Interval &M, const ConZonotope &cz) {
    const auto [c, G] = aux_interval_times(M, cz.c(), cz.generators());
    const Tensor A =
        Tensor::concat({cz.A(), cz.A().zeros_like(Shape{cz.A().size(0), c.size(0)})}, 1);
    return {c, G, A, cz.b()};
}

/// The interval matrix times a zonotope.
Zonotope aux_interval_times(const Interval &M, const Zonotope &Z) {
    const auto [c, G] = aux_interval_times(M, Z.center(), Z.generators());
    return {c, G};
}

/// The matrix e^{A t}: the exponential of A scaled by t.
Tensor aux_expm(const Tensor &A, double t) { return (A * t).expm(); }


// Intersections with halfspaces -------------------------------------------------------------------

/// The intersection of the constrained zonotope with {x | d_lb <= N x <= d_ub} as a constrained
/// zonotope: one zero-length generator per row of N with the equality that places N x in the range.
ConZonotope aux_intersection(const ConZonotope &cz, const Tensor &N, const Tensor &d_ub,
                             const Tensor &d_lb) {
    const int64_t rows = N.size(0), n = N.size(1);
    const Tensor slack =
        cz.c().eye_like(rows).multiply(((d_lb - d_ub) * 0.5).reshape(Shape{rows, 1}));
    const Tensor top = Tensor::concat({cz.A(), cz.A().zeros_like(Shape{cz.A().size(0), rows})}, 1);
    const Tensor bottom = Tensor::concat({N.matmul(cz.generators().matrix_transpose()), slack}, 1);
    const Tensor G = Tensor::concat({cz.generators(), cz.c().zeros_like(Shape{rows, n})}, 0);
    const Tensor mid =
        (d_ub + d_lb) * 0.5 - N.matmul(cz.c().reshape(Shape{n, 1})).reshape(Shape{rows});
    return {cz.c(), G, Tensor::concat({top, bottom}, 0), Tensor::concat({cz.b(), mid}, 0)};
}


// Solutions of one step ---------------------------------------------------------------------------

/// How a solution over one step is made: the step, the order of the series, outer or inner, and
/// whether the set is negated first.
struct SolutionOptions {
    double time_step; ///< the step size
    int taylor_terms; ///< the order of the series
    bool inner;       ///< the inner solution (constant input), else the outer one
    bool negate;      ///< the solution of -Z
};

/// The solution over one step of Z (the origin without it).
Zonotope aux_solution_of(const LinearSys &sys, const std::optional<Zonotope> &Z,
                         const SolutionOptions &o) {
    const Zonotope set = Z ? (o.negate ? -*Z : *Z) : Zonotope::origin(sys.dim());
    return priv_backward_solution(sys, set, o.time_step, o.taylor_terms, o.inner);
}

/// The Cartesian directions e_i and -e_i as the 2n rows of a matrix.
Tensor aux_directions(const Tensor &like, int64_t n) {
    return Tensor::concat({like.eye_like(n), like.eye_like(n) * -1.0}, 0);
}


// AE over the steps -------------------------------------------------------------------------------

/// What the steps of AE share: the directions, the target, the correction matrix of the backward
/// flow and the solutions of the negated sets over one step.
struct AeContext {
    Tensor N;           ///< the 2n directions e_i and -e_i as rows
    Tensor e_adt;       ///< e^{-A dt}
    ConZonotope target; ///< the target as a constrained zonotope
    Interval F;         ///< the correction matrix of the state of the backward flow
    Zonotope zw;        ///< the outer solution of -W over one step
    Zonotope zu;        ///< the inner solution of -U over one step
};

/// What the steps of AE carry: e^{-A t}, the support functions of the target and of the sums.
struct AeState {
    Tensor e_prev;   ///< e^{-A t_{k-1}}
    Tensor xend;     ///< the support functions of the target in N e^{-A t_{k-1}}
    Tensor zw_sf;    ///< the support function of the sum of the W solutions
    Tensor zw_c;     ///< the part of it that comes from the centers
    Tensor zu_sf;    ///< the support function of the sum of the U solutions
    Zonotope zw_sum; ///< the explicit sum of the W solutions
};

/// The context of AE: the solutions of -W and -U with the forward system, F with the backward one.
AeContext aux_ae_context(const LinearSys &sys, const BackwardProblem &problem, double time_step,
                         int taylor_terms) {
    const std::optional<Zonotope> U = priv_backward_state_input(sys, problem);
    const Zonotope zw =
        aux_solution_of(sys, problem.disturbance_set, {time_step, taylor_terms, false, true});
    const Zonotope zu = aux_solution_of(sys, U, {time_step, taylor_terms, true, true});
    const Interval F = LinearSys(sys.A() * -1.0).correction_matrix_state(time_step, taylor_terms);
    return {aux_directions(sys.A(), sys.dim()),
            aux_expm(sys.A(), -time_step),
            ConZonotope(*problem.target_set),
            F,
            zw,
            zu};
}

/// The state before the first step: the identity, the support functions of the target, zero sums.
AeState aux_ae_start(const AeContext &ctx) {
    const int64_t n = ctx.N.size(1);
    const Tensor zeros = ctx.N.zeros_like(Shape{2 * n});
    return {ctx.N.eye_like(n),  aux_set_support_rows(ctx.target, ctx.N, 1.0), zeros, zeros, zeros,
            Zonotope::origin(n)};
}

/// The sums of the solutions of one step with the directions D of its start.
void aux_ae_sums(const AeContext &ctx, AeState &s) {
    const Tensor D = ctx.N.matmul(s.e_prev);
    s.zw_sum = s.zw_sum.plus(ctx.zw.linear_map(s.e_prev));
    s.zw_c =
        s.zw_c + D.matmul(ctx.zw.center().reshape(Shape{D.size(1), 1})).reshape(Shape{D.size(0)});
    s.zw_sf = s.zw_sf + aux_support_rows(D, ctx.zw, 1.0);
    s.zu_sf = s.zu_sf + aux_support_rows(D, ctx.zu, -1.0);
}

/// One step of AE: the sums of the particular solutions advance, and the set of the step is the
/// hull of the target at both ends plus the curvature and the disturbance, cut by the halfspaces.
ConZonotope aux_ae_step(const AeContext &ctx, AeState &s) {
    const int64_t n = ctx.N.size(1);
    const Tensor zu_before = s.zu_sf;
    aux_ae_sums(ctx, s);
    // the target at the end of the step and the curvature of the start
    const Tensor e_next = s.e_prev.matmul(ctx.e_adt);
    const Tensor xend_next = aux_set_support_rows(ctx.target, ctx.N.matmul(e_next), 1.0);
    const ConZonotope start = ctx.target.linear_map(s.e_prev);
    const ConZonotope curvature = aux_interval_times(ctx.F, start);
    const Tensor curvature_sf = aux_set_support_rows(curvature, ctx.N, -1.0) * -1.0;
    // the convex hull and the offsets of the halfspaces
    const ConZonotope hull =
        start.convex_hull(ctx.target.linear_map(e_next)).plus(curvature).plus(s.zw_sum);
    const Tensor top = s.xend.maximum(xend_next);
    const Tensor lower =
        aux_swap(top, n) * -1.0 + curvature_sf + aux_swap(s.zw_sf, n) - s.zw_c * 2.0;
    s.e_prev = e_next;
    s.xend = xend_next;
    return priv_finite_backward(
        aux_intersection(hull, ctx.N, top + s.zw_sf - zu_before, lower - 1.0));
}


// EA over the steps -------------------------------------------------------------------------------

/// What the steps of EA share: the halfspaces of the target at the start and the end of a step,
/// the two polytopes reduced by the curvature and the disturbance, the box of the target, and the
/// solutions over one step.
struct EaContext {
    Tensor e_adt;  ///< e^{A dt}
    Tensor e_back; ///< e^{-A dt}
    Tensor A1;     ///< the halfspaces at the start of the step
    Tensor A2;     ///< the halfspaces at its end, A e^{-A dt}
    Polytope P1;   ///< the target minus the curvature and the ball of radius mu
    Polytope P2;   ///< e^{A dt} times the target, the same
    Tensor box_c;  ///< the center of the box of the target
    Tensor box_g;  ///< its generators as rows (n, n)
    Zonotope zw;   ///< the outer solution of W over one step
    Zonotope zu;   ///< the inner solution of U over one step
};

/// What the steps of EA carry: the propagation matrices and the sums of the particular solutions.
struct EaState {
    Tensor e_prev;   ///< e^{A t_{k-1}}
    Tensor e_back;   ///< e^{-A t_k} after the step
    Tensor c1;       ///< the sum of the centers of the W solutions in the halfspaces of the start
    Tensor g1;       ///< the sum of the generator terms in them
    Tensor c2;       ///< the same for the halfspaces of the end
    Tensor g2;       ///< the same
    Zonotope zu_sum; ///< the explicit sum of the input solutions before the step
};

/// The radius mu of the ball that bounds the linear combination error of the box generators G.
double aux_mu(const Tensor &e_adt, const Tensor &G) {
    const Tensor diff = (e_adt - e_adt.eye_like(G.size(0))).matmul(G.matrix_transpose());
    return std::sqrt(static_cast<double>(G.size(0))) * diff.matrix_norm(Tensor::Norm::two).item();
}

/// The two polytopes of the target reduced by the curvature of its box and the ball of radius mu.
std::pair<Polytope, Polytope> aux_ea_polytopes(const Polytope::Constraints &target,
                                               const Tensor &A2, const Zonotope &curvature,
                                               double mu) {
    return {Polytope(target.A, target.b - aux_support_rows(target.A, curvature, 1.0) - mu),
            Polytope(A2, target.b - aux_support_rows(A2, curvature, 1.0) - mu)};
}

/// The context of EA: the box of the target, the curvature of the box, and the two polytopes.
EaContext aux_ea_context(const LinearSys &sys, const BackwardProblem &problem, double time_step,
                         int taylor_terms) {
    // 1. the box of the target as a zonotope, and the propagation matrices
    const Polytope::Constraints target = problem.target_set->constraints();
    const Interval box = problem.target_set->interval();
    const Tensor c = (box.infimum() + box.supremum()) * 0.5;
    const Tensor G = sys.A().eye_like(sys.dim()).multiply(
        ((box.supremum() - box.infimum()) * 0.5).reshape(Shape{sys.dim(), 1}));
    const Tensor e_adt = aux_expm(sys.A(), time_step), e_back = aux_expm(sys.A(), -time_step);
    // 2. the curvature of the box and the two polytopes reduced by it
    const Zonotope curvature =
        aux_interval_times(sys.correction_matrix_state(time_step, taylor_terms), Zonotope(c, G));
    const Tensor A2 = target.A.matmul(e_back);
    const auto [P1, P2] = aux_ea_polytopes(target, A2, curvature, aux_mu(e_adt, G));
    // 3. the solutions of the disturbance and the input over one step
    const std::optional<Zonotope> U = priv_backward_state_input(sys, problem);
    return {e_adt,
            e_back,
            target.A,
            A2,
            P1,
            P2,
            c,
            G,
            aux_solution_of(sys, problem.disturbance_set, {time_step, taylor_terms, false, false}),
            aux_solution_of(sys, U, {time_step, taylor_terms, true, false})};
}

/// The box of the target as a constrained zonotope cut to the polytope P reduced by the sums of the
/// disturbance solutions (c_sum their centers, g_sum their generator terms): the box with one slack
/// factor per halfspace.
ConZonotope aux_cut_box(const Polytope &P, const Tensor &A_all, const Zonotope &box,
                        const Tensor &c_sum, const Tensor &g_sum) {
    const int64_t rows = A_all.size(0), n = box.center().size(0);
    const Tensor b_all = P.constraints().b - (c_sum + g_sum);
    const Tensor sigma = aux_set_support_rows(P, A_all, -1.0) * -1.0 + g_sum - c_sum;
    // 1. a halfspace whose bounds cross holds no state: the set is empty
    const Tensor radius = (b_all - sigma) * 0.5;
    if (radius.min(0).item() < 0) {
        return ConZonotope::empty(n);
    }
    // 2. the box with a slack factor per halfspace
    const Tensor slack = box.center().eye_like(rows).multiply(radius.reshape(Shape{rows, 1}));
    const Tensor G = Tensor::concat({box.generators(), box.center().zeros_like(Shape{rows, n})}, 0);
    const Tensor A = Tensor::concat({A_all.matmul(box.generators().matrix_transpose()), slack}, 1);
    const Tensor center = A_all.matmul(box.center().reshape(Shape{n, 1})).reshape(Shape{rows});
    return {box.center(), G, A, (b_all + sigma) * 0.5 - center};
}

/// The state before the first step: e^{0}, no sums.
EaState aux_ea_start(const EaContext &ctx) {
    const Tensor zeros = ctx.A1.zeros_like(Shape{ctx.A1.size(0)});
    return {ctx.e_adt.eye_like(ctx.box_c.size(0)),
            ctx.e_adt.eye_like(ctx.box_c.size(0)),
            zeros,
            zeros,
            zeros,
            zeros,
            Zonotope::origin(ctx.box_c.size(0))};
}

/// The sums of the disturbance solutions in the halfspaces of the start of the step (1) or its end
/// (2), advanced by one step.
void aux_ea_sums(const EaContext &ctx, EaState &s) {
    const Tensor L1 = ctx.A1.matmul(s.e_prev), L2 = ctx.A2.matmul(s.e_prev);
    const Tensor c = ctx.zw.center().reshape(Shape{ctx.zw.center().size(0), 1});
    s.c1 = s.c1 + L1.matmul(c).reshape(Shape{L1.size(0)});
    s.c2 = s.c2 + L2.matmul(c).reshape(Shape{L2.size(0)});
    s.g1 = s.g1 + aux_support_rows(L1, ctx.zw, 0.0);
    s.g2 = s.g2 + aux_support_rows(L2, ctx.zw, 0.0);
}

/// One step of EA: the constrained zonotopes of the box at the start and the end of the step, their
/// convex hull minus the input solutions so far, mapped back; none if one of them is empty.
std::optional<ConZonotope> aux_ea_step(const EaContext &ctx, EaState &s) {
    aux_ea_sums(ctx, s);
    // 1. the box at the start and at the end of the step, cut to the polytopes
    const Zonotope start_box(ctx.box_c, ctx.box_g);
    const Zonotope end_box(ctx.e_adt.matmul(ctx.box_c.reshape(Shape{ctx.box_c.size(0), 1}))
                               .reshape(Shape{ctx.box_c.size(0)}),
                           ctx.box_g.matmul(ctx.e_adt.matrix_transpose()));
    const ConZonotope start =
        priv_finite_backward(aux_cut_box(ctx.P1, ctx.A1, start_box, s.c1, s.g1));
    const ConZonotope end = priv_finite_backward(aux_cut_box(ctx.P2, ctx.A2, end_box, s.c2, s.g2));
    // 2. an empty set stays empty
    const bool empty = start.representsa("emptySet") || end.representsa("emptySet");
    // 3. the hull minus the input solutions so far, mapped back to the start of the interval
    s.e_back = s.e_back.matmul(ctx.e_back);
    std::optional<ConZonotope> result;
    if (!empty) {
        result = priv_finite_backward(start.convex_hull(end).plus(-s.zu_sum).linear_map(s.e_back));
    }
    s.zu_sum = s.zu_sum.plus(ctx.zu.linear_map(s.e_prev));
    s.e_prev = s.e_prev.matmul(ctx.e_adt);
    return result;
}

/// The number of steps of 0:dt:t_final.
int64_t aux_steps(const BackwardProblem &problem, double time_step) {
    return static_cast<int64_t>(std::floor(problem.t_final / time_step + numerics::kStepCount));
}

/// The sets of the steps of AE.
std::vector<Set> aux_ae_steps(const AeContext &ctx, AeState &state, int64_t steps) {
    std::vector<Set> sets;
    sets.reserve(static_cast<std::size_t>(steps));
    for (int64_t k = 0; k < steps; ++k) {
        sets.emplace_back(aux_ae_step(ctx, state));
    }
    return sets;
}

/// The sets of the steps of EA, up to the first empty one.
std::vector<Set> aux_ea_steps(const EaContext &ctx, EaState &state, int64_t steps) {
    std::vector<Set> sets;
    sets.reserve(static_cast<std::size_t>(steps));
    for (int64_t k = 0; k < steps; ++k) {
        const std::optional<ConZonotope> next = aux_ea_step(ctx, state);
        if (!next) {
            break;
        }
        sets.emplace_back(*next);
    }
    return sets;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Set> priv_reach_backward_ae_timeinterval(const LinearSys &sys,
                                                     const BackwardProblem &problem,
                                                     double time_step, int taylor_terms) {
    // 1. the context
    const AeContext ctx = aux_ae_context(sys, problem, time_step, taylor_terms);
    // 2. the state before the first step
    AeState state = aux_ae_start(ctx);
    // 3. the sets of the steps
    return aux_ae_steps(ctx, state, aux_steps(problem, time_step));
}

std::vector<Set> priv_reach_backward_ea_timeinterval(const LinearSys &sys,
                                                     const BackwardProblem &problem,
                                                     double time_step, int taylor_terms) {
    // 1. the context
    const EaContext ctx = aux_ea_context(sys, problem, time_step, taylor_terms);
    // 2. the state before the first step
    EaState state = aux_ea_start(ctx);
    // 3. the sets of the steps, up to the first empty one
    return aux_ea_steps(ctx, state, aux_steps(problem, time_step));
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
