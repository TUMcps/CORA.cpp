// inner_parallelotope - the algorithm "inner_parallelotope" of NonlinearSys::reach
//
// The states of the center and the sensitivity J = dx(t)/dx(0) of all initial states are enclosed
// by the reach of the system and of the system of (x, vec J). With x0 = c + G a the states are
// x_c(t) + J G a; after the multiplication by C = mid(J G)^-1 each component has its own factor,
// and the box of priv_miranda_box mapped back by mid(J G) is reached [1]. Without that box, or
// for an ill conditioned mid(J G), the same is tried without the multiplication.
//
// Syntax:
//           ReachSet<Set> R = alg.run(sys, problem);
//
// Inputs:
//           sys - a nonlinear system
//           problem - initial_set (a parallelotope), input_set and t_final
//
// Outputs:
//           R.time_point - the inner approximation at the step times (zonotopes or empty sets)
//           R.time_interval - the same over the steps
//           R.outer_time_point - the outer approximation at the step times
//           R.outer_time_interval - the same over the steps
//
// Guarantee: inner
//
// See also: inner_parallelotope.h, priv_inner_sets.h
//
// References:
//    [1] E. Goubault, S. Putot. "Robust under-approximations and application to reachability of
//        non-linear control systems with disturbances", IEEE Control Systems Letters, 2021.

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@nonlinearSys/private/priv_reachInnerParallelotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/algorithms/inner_parallelotope.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/empty_set/empty_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlinear_sys/private/priv_inner_sets.h"
#include "global/horizon_step.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics::alg {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The sets ----------------------------------------------------------------------------------------

/// The bounds of a zonotope as midpoints and radii (d, 1) each.
MidRad aux_box(const Zonotope &Z) {
    const Interval I = Z.interval();
    const Eigen::VectorXd lo = priv_matrix_of(I.inf());
    const Eigen::VectorXd hi = priv_matrix_of(I.sup());
    return {0.5 * (lo + hi), 0.5 * (hi - lo)};
}

/// J G (n, n) of the box of (x, vec J), J row by row.
MidRad aux_times_generators(const MidRad &z, const Eigen::MatrixXd &G) {
    const Eigen::Index n = G.rows();
    MidRad J{Eigen::MatrixXd(n, n), Eigen::MatrixXd(n, n)};
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = 0; j < n; ++j) {
            J.mid(i, j) = z.mid(n + i * n + j, 0);
            J.rad(i, j) = z.rad(n + i * n + j, 0);
        }
    }
    return {J.mid * G, J.rad * G.cwiseAbs()};
}

/// The parallelotope that the box of C f = C (f0 + J a) gives, mapped back by C^-1.
std::optional<Zonotope> aux_mapped_box(const MidRad &f0, const MidRad &J, const Eigen::MatrixXd &C,
                                       const Eigen::MatrixXd &inverse, const Tensor &like) {
    const std::optional<MidRad> B = priv_miranda_box({C * f0.mid, C.cwiseAbs() * f0.rad},
                                                     {C * J.mid, C.cwiseAbs() * J.rad}, true);
    if (!B) {
        return std::nullopt;
    }
    const Eigen::MatrixXd G = inverse * B->rad.col(0).asDiagonal();
    return Zonotope(priv_tensor_of(like, inverse * B->mid).squeeze(-1),
                    priv_tensor_of(like, G.transpose()));
}

/// The inner set for the center states f0 (n, 1) and J G: preconditioned, else as it is.
Set aux_inner_set(const MidRad &f0, const MidRad &J, const Tensor &like) {
    const Eigen::Index n = J.mid.rows();
    const Eigen::MatrixXd identity = Eigen::MatrixXd::Identity(n, n);
    // preconditioned where mid(J G) has a condition below 100
    const Eigen::FullPivLU<Eigen::MatrixXd> lu(J.mid);
    if (lu.isInvertible() && J.mid.norm() * lu.inverse().norm() < 100.0 * double(n)) {
        if (std::optional<Zonotope> Z = aux_mapped_box(f0, J, lu.inverse(), J.mid, like)) {
            return *Z;
        }
    }
    if (std::optional<Zonotope> Z = aux_mapped_box(f0, J, identity, identity, like)) {
        return *Z;
    }
    return EmptySet(n);
}

/// The first n coordinates of a zonotope.
Zonotope aux_states(const Zonotope &Z, int64_t n) {
    const Eigen::MatrixXd c = priv_matrix_of(Z.center());
    const Eigen::MatrixXd G = priv_matrix_of(Z.generators());
    return {priv_tensor_of(Z.center(), c.topRows(n)).squeeze(-1),
            priv_tensor_of(Z.center(), G.leftCols(n))};
}

/// The zonotopes of the sets of a reach at the step times and over the steps.
struct Reached {
    std::vector<Zonotope> time_point, time_interval;
};

/// The reach of sys from the zonotope Z0, on polynomial zonotopes for polynomialization.
Reached aux_reach(const NonlinearSys &sys, const Zonotope &Z0,
                  const ReachProblem<Polytope> &problem, const InnerParallelotope &alg) {
    const ReachProblem<PolyZonotope> P{.initial_set = PolyZonotope(Z0),
                                       .input_set = problem.input_set,
                                       .t_final = problem.t_final};
    const ReachSet<PolyZonotope> R = priv_outer_reach(sys, P, alg);
    Reached out;
    for (const PolyZonotope &X : R.time_point) {
        out.time_point.push_back(X.zonotope());
    }
    for (const PolyZonotope &X : R.time_interval) {
        out.time_interval.push_back(X.zonotope());
    }
    return out;
}

/// The reach of the center states and of (x, vec J) from the parallelotope X.
std::pair<Reached, Reached> aux_reaches(const NonlinearSys &sys, const Parallelotope &X,
                                        const ReachProblem<Polytope> &problem,
                                        const InnerParallelotope &alg) {
    const Tensor like = problem.initial_set->constraints().b;
    const Eigen::Index n = X.c.size();
    // the center alone, and the box with J = I: the generators of x in the first coordinates
    Eigen::VectorXd c = Eigen::VectorXd::Zero(n + n * n);
    c.head(n) = X.c;
    for (Eigen::Index i = 0; i < n; ++i) {
        c(n + i * n + i) = 1.0;
    }
    Eigen::MatrixXd G = Eigen::MatrixXd::Zero(n, n + n * n);
    G.leftCols(n) = X.G.transpose();
    const Zonotope centered(priv_tensor_of(like, X.c).squeeze(-1),
                            priv_tensor_of(like, Eigen::MatrixXd(0, n)));
    const Zonotope sensitivity(priv_tensor_of(like, c).squeeze(-1), priv_tensor_of(like, G));
    const NonlinearSys augmented = priv_sensitivity_system(sys, false);
    return {aux_reach(sys, centered, problem, alg),
            aux_reach(augmented, sensitivity, problem, alg)};
}


// The run -----------------------------------------------------------------------------------------

/// The run of the algorithm.
ReachSet<Set> aux_run(const InnerParallelotope &self, const NonlinearSys &sys,
                      const ReachProblem<Polytope> &problem) {
    // 1. the step whose steps reach t_final, and the initial parallelotope
    const InnerParallelotope alg = on_horizon(self, problem.t_final);
    const Parallelotope X = priv_parallelotope(*problem.initial_set, sys.dim());
    const Tensor like = problem.initial_set->constraints().b;
    // 2. the outer approximations of the center and of the sensitivity
    const auto [center, sensitivity] = aux_reaches(sys, X, problem, alg);
    // 3. the inner set of each step time and step, beside the outer set of the states
    ReachSet<Set> R;
    R.time_step = alg.time_step;
    R.time_point.emplace_back(*problem.initial_set);
    R.outer_time_point.push_back(X.zonotope(like));
    for (std::size_t k = 1; k < center.time_point.size(); ++k) {
        const MidRad J = aux_times_generators(aux_box(sensitivity.time_point[k]), X.G);
        R.time_point.emplace_back(aux_inner_set(aux_box(center.time_point[k]), J, like));
        R.outer_time_point.push_back(aux_states(sensitivity.time_point[k], sys.dim()));
    }
    for (std::size_t k = 0; k < center.time_interval.size(); ++k) {
        const MidRad J = aux_times_generators(aux_box(sensitivity.time_interval[k]), X.G);
        R.time_interval.emplace_back(aux_inner_set(aux_box(center.time_interval[k]), J, like));
        R.outer_time_interval.push_back(aux_states(sensitivity.time_interval[k], sys.dim()));
    }
    return R;
}

} // namespace


// ===========================================  MAIN  =========================================== //

void InnerParallelotope::check(const NonlinearSys &sys,
                               const ReachProblem<Polytope> &problem) const {
    // 1. the horizon holds a step
    if (!(problem.t_final >= time_step)) {
        CORA_FAIL(Error::wrong_value,
                  "t_final must be at least one time_step, got " + std::to_string(problem.t_final));
    }
    // 2. the initial set is a parallelotope and the inputs fit
    priv_parallelotope(*problem.initial_set, sys.dim());
    sys.validate_inputs(problem.input_set);
}

ReachSet<Set> InnerParallelotope::run(const NonlinearSys &sys,
                                      const ReachProblem<Polytope> &problem) const {
    // 1. the inner and outer sets
    return aux_run(*this, sys, problem);
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
