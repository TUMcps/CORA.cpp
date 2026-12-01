// isconform - reachset conformance checking of a linear discrete-time system, as CORA's isconform
//
// Whether every measured output of the test suite lies in its reachable output set (CORA's type
// "dyn", isconform_dyn [1]): the deviation y(k) - y_nom(k) from the nominal output of the centers
// must lie in the zonotope of the generators C A^k R0, C A^(k-1-j) B U', D U' (U' = U x W x V,
// see priv_conform_setup); CORA tests the halfspaces of these sets, here their exact containment
// of the points. CORA ignores U and the offset k here; both are part of the check. With t_final
// infinity, Corollary 1 of [1] decides every horizon: the state after one step deviates by a point
// of E W, and the first output by a point of F V, which needs the measured states.
//
// Syntax:   c = sys.isconform(suite, problem);   c = sys.isconform(suite, problem, tol);
// Inputs:   suite - the test cases, problem - R0, U, W, V, t_final, tol - containment tolerance
// Outputs:  c - conform, the deviations (M, S, K, p), the flags (M, S, K)
// See also: conform
// References:
//    [1] S. B. Liu, B. Schuermann, M. Althoff. "Guarantees for real robotic systems: unifying
//        formal controller synthesis and reachset-conformant identification", IEEE Transactions on
//        Robotics 39(5), 2023, pp. 3776-3790.
//    [2] M. Althoff, J. M. Dolan. "Reachability computation of low-order models for the safety
//        verification of high-order road vehicle models", ACC 2012, pp. 3559-3566.
//
// CORA: contDynamics/@contDynamics/isconform.m
// CORA: contDynamics/@linearSysDT/isconform_dyn.m
// CORA authors: Matthias Althoff
// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

#include "cont_dynamics/linear_sys_dt/private/priv.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tolerance.h"

#include <cmath>
#include <vector>

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Containment -------------------------------------------------------------------------------------

/// Which of the points (N, d) lie in Z, NaN rows counted as inside; flags (N).
Tensor aux_inside(const Zonotope &Z, const Tensor &points, Tol tol) {
    const int64_t N = points.shape()[0];
    const Tensor nan = points.detach().isnan().any(1);
    const Tensor clean = Tensor::where(points.detach().isnan(), points.zeros_like(), points);
    const Tensor in = Z.contains(clean, "exact", tol).tensor().reshape(Shape{N});
    return Tensor::where(nan, nan.ones_like(), in);
}

// The Infinite Horizon ----------------------------------------------------------------------------

/// Corollary 1 of [1]: x(1) - (A x(0) + B u(0) + c) in E W and y(0) - (C x(0) + D u(0) + k) in F V.
ConformCheck aux_infinite_horizon(const LinearSysDT &sys, const Trajectory &suite,
                                  const DiscreteProblem &problem, Tol tol) {
    if (!suite.x() || suite.x()->shape()[2] < 2 || !suite.y())
        CORA_FAIL(Error::wrong_value, "isconform: an infinite horizon needs the measured states "
                                      "at two time points and the outputs");
    const int64_t M = suite.num_trajectories(), S = suite.num_samples();
    const int64_t n = sys.dim(), p = sys.output_dim();
    const Tensor x = *suite.x(), y = *suite.y();
    const Tensor x0 = x.slice(2, 0, 1).reshape(Shape{M * S, n});
    const Tensor x1 = x.slice(2, 1, 2).reshape(Shape{M * S, n});
    const Tensor y0 = y.slice(2, 0, 1).reshape(Shape{M * S, p});
    // the inputs at time 0 of every realization
    std::optional<Tensor> u0;
    if (sys.input_dim() > 0 && suite.u())
        u0 = suite.u()
                 ->slice(1, 0, 1)
                 .broadcast_to(Shape{M, S, sys.input_dim()})
                 .reshape(Shape{M * S, sys.input_dim()});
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
    const Tensor inside = aux_inside(EW, w, tol).multiply(aux_inside(FV, v, tol));
    ConformCheck c;
    c.inside = inside.reshape(Shape{M, S, 1});
    c.deviations = v.reshape(Shape{M, S, 1, p});
    c.conform = inside.min().item() > 0;
    return c;
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConformCheck LinearSysDT::isconform(const Trajectory &test_suite, const DiscreteProblem &problem,
                                    Tol tol) const {
    detail::Entry entry;
    if (std::isinf(problem.t_final)) return aux_infinite_horizon(*this, test_suite, problem, tol);
    const ConformSetup setup = priv_conform_setup(*this, test_suite, problem, "isconform");
    const OutputGenerators out = priv_output_generators(setup);
    const int64_t M = out.deviations.shape()[0], S = out.deviations.shape()[1];
    const int64_t K = setup.K, p = output_dim();
    std::vector<Tensor> flags;
    for (int64_t k = 0; k < K; ++k) {
        // the output set at time point k: R0 and the inputs up to step k
        const Tensor G =
            out.G.slice(0, k, k + 1).squeeze(0).slice(1, 0, out.eta_x + (k + 1) * out.eta_u);
        const Zonotope Y(G.zeros_like(Shape{p}), G.matrix_transpose());
        const Tensor points = out.deviations.slice(2, k, k + 1).reshape(Shape{M * S, p});
        flags.push_back(aux_inside(Y, points, tol).reshape(Shape{M, S}));
    }
    ConformCheck c;
    c.inside = Tensor::stack(flags, 2);
    c.deviations = out.deviations;
    c.conform = c.inside.min().item() > 0;
    return c;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
