// inner_projection - the algorithm "inner_projection" of NonlinearSys::reach
//
// A Taylor method on z = (x, vec J), J = dx(t)/dx(0): a step encloses z over [0, h] by a Picard
// box r, F(z) = z' mapped from the start into r, and z(s) by the terms s^i/i! L_i(z(0)) of the
// Lie derivatives up to order k - 1 plus s^k/k! L_k(r) [1], the former in the mean value form
// phi(m) + Dphi(z) (z - m), which keeps the dependency on z. Run for all initial states (box of
// the parallelotope, J = I) and for the center. By the mean value theorem x(t) = x_c(t) +
// J G a over the factors a of the initial set, and priv_miranda_box gives the values reached.
//
// Syntax:
//           ReachSet<Set> R = alg.run(sys, problem);
//
// Inputs:
//           sys - a nonlinear system; its inputs are zero
//           problem - initial_set (a parallelotope) and t_final
//
// Outputs:
//           R.time_point - the inner approximation at the step times (intervals or empty sets)
//           R.time_interval - the same over the steps
//           R.outer_time_point - the outer approximation at the step times
//           R.outer_time_interval - the same over the steps
//
// Guarantee: inner
//
// See also: inner_projection.h, priv_inner_sets.h
//
// References:
//    [1] E. Goubault, S. Putot. "Forward inner-approximated reachability of non-linear
//        continuous systems", HSCC 2017.

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@nonlinearSys/private/priv_reachInnerProjection.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/algorithms/inner_projection.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/empty_set/empty_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv.h"
#include "dynamics/nonlinear_sys/private/priv_inner_sets.h"
#include "global/horizon_step.h"

#include <cmath>
#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;
using cora::tensor::Expr;
using cora::tensor::Range;

namespace cora::dynamics::alg {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The sets ----------------------------------------------------------------------------------------

/// A box lo <= z <= hi.
struct Bounds {
    Eigen::VectorXd lo, hi;
};

/// The values of the expressions over the box.
Bounds aux_enclose(const std::vector<Expr> &exprs, const Bounds &z, const Tensor &like) {
    std::vector<Range> x;
    x.reserve(std::size_t(z.lo.size()));
    for (Eigen::Index i = 0; i < z.lo.size(); ++i) {
        x.emplace_back(Tensor::like(like, {z.lo(i)}, {1}), Tensor::like(like, {z.hi(i)}, {1}));
    }
    const std::vector<Range> values = Expr::enclose(exprs, x);
    const Eigen::Index n = Eigen::Index(values.size());
    Bounds out{Eigen::VectorXd(n), Eigen::VectorXd(n)};
    for (Eigen::Index i = 0; i < n; ++i) {
        out.lo(i) = values[std::size_t(i)].lo.data()[0];
        out.hi(i) = values[std::size_t(i)].hi.data()[0];
    }
    if (!out.lo.allFinite() || !out.hi.allFinite()) {
        CORA_FAIL(Error::out_of_domain, "the dynamics are not bounded on the states of a step; "
                                        "choose a smaller time_step");
    }
    return out;
}

/// The Lie derivatives L_1 = F, L_{i+1} = (dL_i/dz) F up to the order.
std::vector<std::vector<Expr>> aux_lie(const std::vector<Expr> &F, int order) {
    std::vector<std::vector<Expr>> L = {F};
    for (int i = 1; i < order; ++i) {
        std::vector<Expr> next;
        for (const Expr &g : L.back()) {
            Expr sum(0.0);
            for (std::size_t b = 0; b < F.size(); ++b) {
                sum = sum + g.diff(int(b)) * F[b];
            }
            next.push_back(sum);
        }
        L.push_back(std::move(next));
    }
    return L;
}

/// A box r that holds z(s) for s in [0, h]: z + [0, h] F(r) lies in r (Picard-Lindeloef).
Bounds aux_rough(const std::vector<Expr> &F, const Bounds &z, double h, const Tensor &like) {
    Bounds r = z;
    for (int it = 0; it < 100; ++it) {
        const Bounds f = aux_enclose(F, r, like);
        const Bounds next{z.lo + h * f.lo.cwiseMin(0.0), z.hi + h * f.hi.cwiseMax(0.0)};
        if ((next.lo.array() >= r.lo.array()).all() && (next.hi.array() <= r.hi.array()).all()) {
            return r;
        }
        // the hull, widened by a tenth so that the iteration can close
        const Eigen::VectorXd lo = next.lo.cwiseMin(r.lo);
        const Eigen::VectorXd hi = next.hi.cwiseMax(r.hi);
        r = {lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo)};
    }
    CORA_FAIL(Error::wrong_value,
              "no enclosure of the states over a step was found; choose a smaller time_step");
}

/// The states after a step: over [0, h] and at h.
struct TaylorStep {
    Bounds over, end;
};

/// The Lie derivatives up to order k and the derivatives (row by row) of those below k.
struct Lie {
    std::vector<std::vector<Expr>> L, DL;
};


// The Taylor step ---------------------------------------------------------------------------------

/// The Lie derivatives of F with their derivatives by z.
Lie aux_lie_with_derivatives(const std::vector<Expr> &F, int order) {
    Lie lie{aux_lie(F, order), {}};
    for (int i = 0; i + 1 < order; ++i) {
        std::vector<Expr> D;
        for (const Expr &g : lie.L[std::size_t(i)]) {
            for (std::size_t b = 0; b < F.size(); ++b) {
                D.push_back(g.diff(int(b)));
            }
        }
        lie.DL.push_back(std::move(D));
    }
    return lie;
}

/// A box with the derivative of the map from z to it, as bounds.
struct Form {
    Bounds value;               ///< the value at the midpoint of z, plus the remainder
    Eigen::MatrixXd D_lo, D_hi; ///< the derivative over z
};

/// [lo, hi] + p [t_lo, t_hi] for the interval p = [p_lo, p_hi], p_lo >= 0, of a power of the step.
template <class M>
void aux_add(M &lo, M &hi, double p_lo, double p_hi, const M &t_lo, const M &t_hi) {
    lo += (p_lo * t_lo).cwiseMin(p_hi * t_lo);
    hi += (p_lo * t_hi).cwiseMax(p_hi * t_hi);
}

/// The image of z under the Taylor map, by the mean value form: phi(m) + Dphi(z) (z - m).
Bounds aux_apply(const Form &phi, const Bounds &z) {
    const Eigen::VectorXd w = 0.5 * (z.hi - z.lo);
    const Eigen::VectorXd r = phi.D_lo.cwiseAbs().cwiseMax(phi.D_hi.cwiseAbs()) * w;
    return {phi.value.lo - r, phi.value.hi + r};
}

/// The row-major derivatives over the box as two matrices.
std::pair<Eigen::MatrixXd, Eigen::MatrixXd> aux_matrix(const std::vector<Expr> &D, const Bounds &z,
                                                       const Tensor &like) {
    const Bounds d = aux_enclose(D, z, like);
    const Eigen::Index n = z.lo.size();
    Eigen::MatrixXd lo(n, n);
    Eigen::MatrixXd hi(n, n);
    for (Eigen::Index i = 0; i < n; ++i) {
        lo.row(i) = d.lo.segment(i * n, n).transpose();
        hi.row(i) = d.hi.segment(i * n, n).transpose();
    }
    return {lo, hi};
}

/// One Taylor step of order k from z.
TaylorStep aux_step(const Lie &lie, const Bounds &z, double h, const Tensor &like) {
    const Bounds r = aux_rough(lie.L.front(), z, h, like);
    const Eigen::VectorXd m = 0.5 * (z.lo + z.hi);
    const Eigen::MatrixXd I = Eigen::MatrixXd::Identity(m.size(), m.size());
    Form end{{m, m}, I, I};
    Form over = end;
    double power = 1.0;
    for (std::size_t i = 0; i < lie.L.size(); ++i) {
        // the term h^(i+1)/(i+1)!: at the midpoint of z, the last one over r
        power *= h / double(i + 1);
        const bool last = i + 1 == lie.L.size();
        const Bounds d = aux_enclose(lie.L[i], last ? r : Bounds{m, m}, like);
        aux_add(end.value.lo, end.value.hi, power, power, d.lo, d.hi);
        aux_add(over.value.lo, over.value.hi, 0.0, power, d.lo, d.hi);
        if (!last) {
            const auto [lo, hi] = aux_matrix(lie.DL[i], z, like);
            aux_add(end.D_lo, end.D_hi, power, power, lo, hi);
            aux_add(over.D_lo, over.D_hi, 0.0, power, lo, hi);
        }
    }
    return {aux_apply(over, z), aux_apply(end, z)};
}

/// The box of the states x (n) of z as a zonotope.
Zonotope aux_zonotope(const Bounds &z, Eigen::Index n, const Tensor &like) {
    const Eigen::MatrixXd G = (0.5 * (z.hi - z.lo).head(n)).asDiagonal();
    return {priv_tensor_of(like, 0.5 * (z.lo + z.hi).head(n)).squeeze(-1), priv_tensor_of(like, G)};
}

/// The inner box of the states: the center states x_c and J G of the sensitivity of all states.
Set aux_inner_set(const Bounds &center, const Bounds &all, const Eigen::MatrixXd &G, bool distinct,
                  const Tensor &like) {
    const Eigen::Index n = G.rows();
    MidRad J{Eigen::MatrixXd(n, n), Eigen::MatrixXd(n, n)};
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = 0; j < n; ++j) {
            J.mid(i, j) = 0.5 * (all.lo(n + i * n + j) + all.hi(n + i * n + j));
            J.rad(i, j) = 0.5 * (all.hi(n + i * n + j) - all.lo(n + i * n + j));
        }
    }
    const std::optional<MidRad> B = priv_miranda_box(
        {0.5 * (center.lo + center.hi).head(n), 0.5 * (center.hi - center.lo).head(n)},
        {J.mid * G, J.rad * G.cwiseAbs()}, distinct);
    if (!B) {
        return EmptySet(n);
    }
    return Interval(priv_tensor_of(like, B->mid - B->rad).squeeze(-1),
                    priv_tensor_of(like, B->mid + B->rad).squeeze(-1));
}


// The start ---------------------------------------------------------------------------------------

/// The start boxes of (x, vec J = I): of all states of X and of its center.
std::pair<Bounds, Bounds> aux_starts(const Parallelotope &X) {
    const Eigen::Index n = X.c.size();
    Eigen::VectorXd c = Eigen::VectorXd::Zero(n + n * n);
    c.head(n) = X.c;
    for (Eigen::Index i = 0; i < n; ++i) {
        c(n + i * n + i) = 1.0;
    }
    Eigen::VectorXd r = Eigen::VectorXd::Zero(n + n * n);
    r.head(n) = X.G.cwiseAbs().rowwise().sum();
    return {Bounds{c - r, c + r}, Bounds{c, c}};
}


// The run -----------------------------------------------------------------------------------------

/// The run of the algorithm.
ReachSet<Set> aux_run(const InnerProjection &self, const NonlinearSys &sys,
                      const ReachProblem<Polytope> &problem) {
    // 1. the step whose steps reach t_final, and the initial parallelotope
    const InnerProjection alg = on_horizon(self, problem.t_final);
    const Parallelotope X = priv_parallelotope(*problem.initial_set, sys.dim());
    const Tensor like = problem.initial_set->constraints().b;
    // 2. the Lie derivatives of the system of (x, vec J)
    const Lie lie = aux_lie_with_derivatives(priv_sensitivity_system(sys, true).expressions(),
                                             alg.taylor_order);
    // 3. the start boxes
    auto [all, center] = aux_starts(X);
    // 4. the steps, with the inner set of each step and step time
    ReachSet<Set> R;
    R.time_step = alg.time_step;
    R.time_point.emplace_back(*problem.initial_set);
    R.outer_time_point.push_back(X.zonotope(like));
    const int steps = priv_num_steps(problem.t_final, alg.time_step);
    for (int k = 0; k < steps; ++k) {
        const TaylorStep whole = aux_step(lie, all, alg.time_step, like);
        const TaylorStep point = aux_step(lie, center, alg.time_step, like);
        R.time_interval.emplace_back(
            aux_inner_set(point.over, whole.over, X.G, !alg.projections, like));
        R.time_point.emplace_back(aux_inner_set(point.end, whole.end, X.G, !alg.projections, like));
        R.outer_time_interval.push_back(aux_zonotope(whole.over, X.c.size(), like));
        R.outer_time_point.push_back(aux_zonotope(whole.end, X.c.size(), like));
        all = whole.end;
        center = point.end;
    }
    return R;
}

} // namespace


// ===========================================  MAIN  =========================================== //

void InnerProjection::check(const NonlinearSys &sys, const ReachProblem<Polytope> &problem) const {
    // 1. the horizon holds a step, and there is no input set
    if (!(problem.t_final >= time_step)) {
        CORA_FAIL(Error::wrong_value,
                  "t_final must be at least one time_step, got " + std::to_string(problem.t_final));
    }
    // 2. the inputs are zero
    if (problem.input_set) {
        CORA_FAIL(Error::not_supported, "inner_projection takes no input_set: the "
                                        "inputs are zero (inner_parallelotope takes inputs)");
    }
    // 3. the initial set is a parallelotope
    priv_parallelotope(*problem.initial_set, sys.dim());
}

ReachSet<Set> InnerProjection::run(const NonlinearSys &sys,
                                   const ReachProblem<Polytope> &problem) const {
    // 1. the inner and outer sets
    return aux_run(*this, sys, problem);
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
