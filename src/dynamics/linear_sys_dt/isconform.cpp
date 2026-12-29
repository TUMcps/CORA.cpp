// isconform - whether the measured outputs of a test suite lie in the reachable outputs
//
// The deviation y(k) - y_nom(k) from the nominal output of the centers must lie in the zonotope of
// the generators C A^k R0, C A^(k-1-j) B U', D U', with U' = U x W x V (see priv_conform_setup),
// for every measurement [1]. With t_final infinity, Corollary 1 of [1] decides every horizon: the
// state after one step deviates by a point of E W and the first output by a point of F V, which
// needs the measured states. While linprog checks its answers (the lean backend) dyn accepts a
// measurement only with exact factors of the sets that prove it. The offset k and the set U enter
// the check (docs/cora-differences.md). Raises Error::dimension_mismatch if a set or the suite does
// not fit the system; Error::wrong_value for a suite without outputs or states, or another sampling
// time.
//
// Syntax:
//           ConformCheck c = sys.isconform(suite, problem);
//           ConformCheck c = sys.isconform(suite, problem, tol);
//           ConformCheck c = sys.isconform(suite, problem, alg);
//           ConformCheck c = sys.isconform(suite, problem, alg, tol);
//           ConformCheck c = sys.isconform(suite, problem, name);
//           ConformCheck c = sys.isconform(suite, problem, name, options);
//           ConformCheck c = sys.isconform(suite, problem, name, options, tol);
//
// Inputs:
//           sys - a linear discrete-time system
//           suite - the test cases with inputs u, initial states x and outputs y
//           problem - the sets: initial_set R0 (required), input_set U, disturbance_set W,
//             noise_set V, and t_final (infinity: every horizon; 0: the whole suite)
//           alg - alg::IsconformDyn (the default) or alg::IsconformBruteForce, the reachable output
//             sets of every test case
//           name - the name of a registered algorithm, with its options by name
//           tol - how far a measurement may lie outside, max norm; optional, default: the
//             repository tolerance
//           options - the options of the named algorithm; optional, default: none
//
// Outputs:
//           c.conform - whether every measurement lies inside
//           c.inside - the flag of each measurement, 1 inside (M, S, K)
//           c.deviations - the deviations of the measurements from the nominal outputs (M, S, K, p)
//
// See also: conform
//
// References:
//    [1] S. B. Liu, B. Schuermann, M. Althoff. "Guarantees for real robotic systems: unifying
//        formal controller synthesis and reachset-conformant identification", IEEE T-RO 2023.
//    [2] M. Althoff, J. M. Dolan. "Reachability computation of low-order models for the safety
//        verification of high-order road vehicle models", ACC 2012, pp. 3559-3566.

// Authors:       Claude Opus 5.5, Claude Opus 5.6
// Written:       30-November-2026
// Last update:   29-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@contDynamics/isconform.m
// CORA: contDynamics/@linearSysDT/isconform_dyn.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/conformance.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys_dt/algorithms/isconform_brute_force.h"
#include "cora/dynamics/linear_sys_dt/algorithms/linear_isconform.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/options.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys_dt/private/priv.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <variant>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The Infinite Horizon ----------------------------------------------------------------------------

/// Corollary 1 of [1] as two finite horizons, whose measurements are proved: the step from the
/// measured states with W alone, and the first output with V alone.
Tensor aux_infinite_horizon_proved(const LinearSysDT &sys, const Trajectory &suite,
                                   const ReachProblem<> &problem, double tol) {
    const int64_t M = suite.num_trajectories(), S = suite.num_samples(), N = M * S;
    const int64_t n = sys.dim(), p = sys.output_dim();
    const Tensor x = suite.x()->slice(2, 0, 2).reshape(Shape{N, 1, 2, n});
    const Tensor start = x.slice(2, 0, 1), y0 = suite.y()->slice(2, 0, 1);
    std::optional<Tensor> u0;
    if (sys.input_dim() > 0 && suite.u()) {
        const int64_t m = suite.u()->shape()[2];
        u0 = suite.u()->slice(1, 0, 1).broadcast_to(Shape{M, S, m}).reshape(Shape{N, 1, m});
    }
    // the sets without R0 and U, which the corollary does not read
    ReachProblem<> of_states, of_outputs;
    of_states.initial_set = Zonotope(x.zeros_like(Shape{n}), x.zeros_like(Shape{1, n}));
    of_outputs.initial_set = of_states.initial_set;
    of_states.disturbance_set = problem.disturbance_set;
    of_outputs.noise_set = problem.noise_set;
    // the states as outputs, then the outputs of the first time point
    const std::optional<Tensor> none;
    const LinearSysDT states(sys.A(), sys.B(), sys.c(), none, none, none, sys.E(), none,
                             sys.time_step());
    const auto proved = [&](const LinearSysDT &model, const Tensor &y, const ReachProblem<> &sets) {
        const ConformSetup setup =
            priv_conform_setup(model, Trajectory(u0, start, y, {}, sys.time_step()), sets);
        return priv_conform_proved(setup, priv_conform_data(setup), tol);
    };
    const Tensor w = proved(states, x, of_states);
    const Tensor v = proved(sys, y0.reshape(Shape{N, 1, 1, p}), of_outputs);
    return w.slice(2, 1, 2).multiply(v);
}

/// Corollary 1 of [1]: x(1) - (A x(0) + B u(0) + c) in E W and y(0) - (C x(0) + D u(0) + k) in F V.
ConformCheck aux_infinite_horizon(const LinearSysDT &sys, const Trajectory &suite,
                                  const ReachProblem<> &problem, Tol tol) {
    if (!suite.x() || suite.x()->shape()[2] < 2 || !suite.y()) {
        CORA_FAIL(Error::wrong_value, "an infinite horizon needs the measured states "
                                      "at two time points and the outputs");
    }
    const int64_t M = suite.num_trajectories(), S = suite.num_samples();
    const int64_t n = sys.dim(), p = sys.output_dim();
    const Tensor x = *suite.x(), y = *suite.y();
    const Tensor x0 = x.slice(2, 0, 1).reshape(Shape{M * S, n});
    const Tensor x1 = x.slice(2, 1, 2).reshape(Shape{M * S, n});
    const Tensor y0 = y.slice(2, 0, 1).reshape(Shape{M * S, p});
    // the inputs at time 0 of every realization
    std::optional<Tensor> u0;
    if (sys.input_dim() > 0 && suite.u()) {
        u0 = suite.u()
                 ->slice(1, 0, 1)
                 .broadcast_to(Shape{M, S, sys.input_dim()})
                 .reshape(Shape{M * S, sys.input_dim()});
    }
    const Trajectory step =
        sys.simulate(x0, sys.time_step(), u0 ? std::optional<Tensor>(u0->expand_dims(1)) : u0);
    const Tensor w = x1 - step.x()->slice(2, 1, 2).reshape(Shape{M * S, n});
    const Tensor v = y0 - step.y()->slice(2, 0, 1).reshape(Shape{M * S, p});
    // the sets E W and F V, a point at the origin where there is none
    const Tensor &A = sys.A();
    const Zonotope EW =
        problem.disturbance_set
            ? problem.disturbance_set->linear_map(sys.E() ? *sys.E() : A.eye_like(n))
            : Zonotope(A.zeros_like(Shape{n}), A.zeros_like(Shape{1, n}));
    const Zonotope FV = problem.noise_set
                            ? problem.noise_set->linear_map(sys.F() ? *sys.F() : A.eye_like(p))
                            : Zonotope(A.zeros_like(Shape{p}), A.zeros_like(Shape{1, p}));
    const Tensor inside =
        linprog_checked()
            ? aux_infinite_horizon_proved(sys, suite, problem, resolve_tol(tol, y.dtype()))
            : priv_conform_contains(EW, w, tol).multiply(priv_conform_contains(FV, v, tol));
    ConformCheck c;
    c.inside = inside.reshape(Shape{M, S, 1});
    c.deviations = v.reshape(Shape{M, S, 1, p});
    c.conform = inside.min().item() > 0;
    return c;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises for measured outputs that are NaN throughout: NaN counts as not measured, so no point of
/// the suite would be checked.
void aux_check_measured(const Trajectory &suite) {
    if (suite.y() && suite.y()->numel() > 0 && suite.y()->isnan().min().item() > 0) {
        CORA_FAIL(Error::empty_set, "every measured output of the test suite is NaN");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConformCheck LinearSysDT::isconform(const Trajectory &test_suite, const ReachProblem<> &problem,
                                    Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_measured(test_suite);
    }

    // 1. infinite horizon: its own check
    if (std::isinf(problem.t_final)) {
        return aux_infinite_horizon(*this, test_suite, problem, tol);
    }
    // 2. the setup of the conformance problem
    const ConformSetup setup = priv_conform_setup(*this, test_suite, problem);
    // 3. its data
    const ConformData data = priv_conform_data(setup);
    // 4. the result
    ConformCheck c;
    // 5. whether each sample is inside: proved while the programs are checked
    c.inside = linprog_checked()
                   ? priv_conform_proved(setup, data, resolve_tol(tol, data.deviations.dtype()))
                   : priv_conform_inside(data, tol);
    // 6. the deviations
    c.deviations = data.deviations;
    // 7. conform if all are inside
    c.conform = c.inside.min().item() > 0;
    // 8. the result
    return c;
}

ConformCheck LinearSysDT::isconform(const Trajectory &test_suite, const ReachProblem<> &problem,
                                    const alg::LinearIsconform &alg, Tol tol) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        validate_options(alg);
        aux_check_measured(test_suite);
    }

    // 1. the check of the algorithm: the closed form, or the reachable sets of every test case
    return std::visit(
        [&](const auto &a) {
            if constexpr (std::is_same_v<std::decay_t<decltype(a)>, alg::IsconformBruteForce>) {
                return priv_isconform_brute_force(*this, test_suite, problem, a, tol);
            } else {
                return isconform(test_suite, problem, tol);
            }
        },
        alg);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
