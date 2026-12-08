// isconform - whether the measured outputs of a test suite lie in the reachable outputs
//
// The deviation y(k) - y_nom(k) from the nominal output of the centers must lie in the zonotope of
// the generators C A^k R0, C A^(k-1-j) B U', D U', with U' = U x W x V (see priv_conform_setup),
// for every measurement [1]. With t_final infinity, Corollary 1 of [1] decides every horizon: the
// state after one step deviates by a point of E W and the first output by a point of F V, which
// needs the measured states. The offset k and the set U enter the check (docs/cora-differences.md).
//
// Syntax:
//           ConformCheck c = sys.isconform(suite, problem);
//           ConformCheck c = sys.isconform(suite, problem, tol);
//
// Inputs:
//           sys - a linear discrete-time system
//           suite - the test cases with inputs u, initial states x and outputs y
//           problem - the sets: initial_set R0 (required), input_set U, disturbance_set W,
//             noise_set V,
//             and t_final (infinity: every horizon; 0: the whole suite)
//           tol - the tolerance of the containment, absolute or relative; default: the repository
//             tolerance
//
// Outputs:
//           c.conform - whether every measurement lies inside
//           c.inside - the flag of each measurement, 1 inside (M, S, K)
//           c.deviations - the deviations of the measurements from the nominal outputs (M, S, K, p)
//
// Errors:
//           Error::dimension_mismatch - a set or the suite does not fit the system
//           Error::wrong_value - a suite without outputs or states, or another sampling time
//
// See also: conform
//
// References:
//    [1] S. B. Liu, B. Schuermann, M. Althoff. "Guarantees for real robotic systems: unifying
//        formal controller synthesis and reachset-conformant identification", IEEE T-RO 2023.
//    [2] M. Althoff, J. M. Dolan. "Reachability computation of low-order models for the safety
//        verification of high-order road vehicle models", ACC 2012, pp. 3559-3566.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@contDynamics/isconform.m
// CORA: contDynamics/@linearSysDT/isconform_dyn.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys_dt/private/priv.h"
#include "cora/cont_dynamics/conformance.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"

#include <cmath>
#include <cstdint>
#include <optional>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The Infinite Horizon ----------------------------------------------------------------------------

/// Corollary 1 of [1]: x(1) - (A x(0) + B u(0) + c) in E W and y(0) - (C x(0) + D u(0) + k) in F V.
ConformCheck aux_infinite_horizon(const LinearSysDT &sys, const Trajectory &suite,
                                  const ReachProblem<> &problem, Tol tol) {
    if (!suite.x() || suite.x()->shape()[2] < 2 || !suite.y()) {
        CORA_FAIL(Error::wrong_value, "isconform: an infinite horizon needs the measured states "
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
        priv_conform_contains(EW, w, tol).multiply(priv_conform_contains(FV, v, tol));
    ConformCheck c;
    c.inside = inside.reshape(Shape{M, S, 1});
    c.deviations = v.reshape(Shape{M, S, 1, p});
    c.conform = inside.min().item() > 0;
    return c;
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConformCheck LinearSysDT::isconform(const Trajectory &test_suite, const ReachProblem<> &problem,
                                    Tol tol) const {
    // check inputs
    InputChecks checks;

    // 1. infinite horizon: its own check
    if (std::isinf(problem.t_final)) {
        return aux_infinite_horizon(*this, test_suite, problem, tol);
    }
    // 2. the setup of the conformance problem
    const ConformSetup setup = priv_conform_setup(*this, test_suite, problem, "isconform");
    // 3. its data
    const ConformData data = priv_conform_data(setup);
    // 4. the result
    ConformCheck c;
    // 5. whether each sample is inside
    c.inside = priv_conform_inside(data, tol);
    // 6. the deviations
    c.deviations = data.deviations;
    // 7. conform if all are inside
    c.conform = c.inside.min().item() > 0;
    // 8. the result
    return c;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
