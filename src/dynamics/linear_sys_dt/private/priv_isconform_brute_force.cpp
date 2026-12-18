// priv_isconform_brute_force - isconform by the reachable output sets of every test case
//
// On the augmented system of priv_conform_setup (input [u; w; v] in U' = U x W x V): for each test
// case m, the reachable states from x0(m) + R0 under its inputs u(m) + U' (reach), their outputs
// (output_set) reduced to post_processing_order * p generators if it is set, and whether each
// measurement y(m, s, k) lies in the output set of step k (NaN measurements count as inside). The
// deviations are those from the centers of the output sets.
//
// Syntax:
//           ConformCheck c = priv_isconform_brute_force(sys, suite, problem, alg, tol);
//
// Inputs:
//           sys - a linear discrete-time system
//           suite - the test cases with inputs u, initial states x and outputs y
//           problem - the sets R0, U, W, V and t_final (0: the whole suite)
//           alg - alg::IsconformBruteForce
//           tol - the tolerance of the containment
//
// Outputs:
//           c - whether every measurement lies inside, the flags and the deviations
//
// See also: isconform, priv_conform_setup

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@contDynamics/private/priv_isconform_BF.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/conformance.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys_dt/algorithms/discrete_standard.h"
#include "cora/dynamics/linear_sys_dt/algorithms/isconform_brute_force.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys_dt/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The output sets of test case m at its K time points, reduced if the algorithm asks it.
std::vector<sets::Zonotope> aux_output_sets(const ConformSetup &s, int64_t m,
                                            const alg::IsconformBruteForce &alg) {
    // the problem of the test case: its initial state plus R0, its inputs plus U'
    ReachProblem<> P{.initial_set = s.X0.plus(s.x0.slice(0, m, m + 1).squeeze(0)),
                     .input_set = s.U,
                     .t_final = double(std::max<int64_t>(s.K - 1, 1)) * s.sys.time_step()};
    if (s.u.defined()) {
        P.input = s.u.slice(0, m, m + 1).squeeze(0);
    }
    const ReachSet<> R =
        s.sys.reach(P, alg::DiscreteStandard{.zonotope_order = alg.zonotope_order});
    // the outputs of the first K steps
    std::vector<sets::Zonotope> Y;
    for (int64_t k = 0; k < s.K; ++k) {
        const sets::Zonotope Yk = s.sys.output_set(R.time_point[std::size_t(k)], P, k);
        Y.push_back(alg.post_processing_order > 0 ? Yk.reduce(alg.post_processing_order) : Yk);
    }
    return Y;
}

/// The flags and the deviations of the samples of every test case at every time point, in order.
void aux_cases(const ConformSetup &s, const alg::IsconformBruteForce &alg, Tol tol,
               std::vector<Tensor> &flags, std::vector<Tensor> &deviations) {
    for (int64_t m = 0; m < s.y.shape()[0]; ++m) {
        const std::vector<sets::Zonotope> Y = aux_output_sets(s, m, alg);
        for (int64_t k = 0; k < s.K; ++k) {
            const Tensor y = s.y.slice(0, m, m + 1).slice(2, k, k + 1).squeeze(2).squeeze(0);
            flags.push_back(priv_conform_contains(Y[std::size_t(k)], y, tol));
            deviations.push_back(y - Y[std::size_t(k)].center());
        }
    }
}

/// The result: the flags (M, S, K), the deviations (M, S, K, p), conform if all are inside.
ConformCheck aux_check(const ConformSetup &s, const std::vector<Tensor> &flags,
                       const std::vector<Tensor> &deviations) {
    const int64_t M = s.y.shape()[0], S = s.y.shape()[1], p = s.y.shape()[3];
    ConformCheck c;
    c.inside = Tensor::stack(flags, 0).reshape(Shape{M, s.K, S}).matrix_transpose();
    c.deviations =
        Tensor::stack(deviations, 0).reshape(Shape{M, s.K, S, p}).permute_dims({0, 2, 1, 3});
    c.conform = c.inside.min().item() > 0;
    return c;
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConformCheck priv_isconform_brute_force(const LinearSysDT &sys, const Trajectory &suite,
                                        const ReachProblem<> &problem,
                                        const alg::IsconformBruteForce &alg, Tol tol) {
    // 1. the augmented system and the suite, checked
    const ConformSetup s = priv_conform_setup(sys, suite, problem);
    // 2. per test case and time point: the flags of its samples and their deviations
    std::vector<Tensor> flags, deviations;
    aux_cases(s, alg, tol, flags, deviations);
    // 3. the flags (M, S, K) and deviations (M, S, K, p), conform if all are inside
    return aux_check(s, flags, deviations);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
