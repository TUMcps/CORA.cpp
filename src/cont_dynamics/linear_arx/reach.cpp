// reach - the reachable outputs of a linear ARX model, as CORA's linearARX.reach
//
// The output set at time point k is exact from the GO model [1]: the nominal output of the centers
// plus C_k times the generators of the initial window and D_kj times those of the input set of
// every time point j <= k, each input set independent (CORA's exactAddition; its algorithms
// tvpGeneral and tvpEfficient give the same sets with less memory in MATLAB loops). All time points
// come from one batched product. The noise set V enters as an input with B_0 = I (CORA's
// augment_u_with_v); a disturbance set is not supported, as in CORA.
//
// Syntax:
//           R = sys.reach({.initial_set = Y0, .input_set = U, .t_final = 1});
//
// Inputs:
//           problem - Y0 (the window of the first p outputs), U, V, u_nom ((m) or (K, m)), t_final
//
// Outputs:
//           R - the output sets of the time points 0, dt, .., t_final (R.time_point)
//
// See also: compute_go, simulate
//
// References:
//    [1] L. Luetzow, M. Althoff. "Reachability analysis of ARMAX models", CDC 2023,
//        pp. 7027-7034.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@linearARX/reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys_dt/private/priv.h"
#include "cora/cont_dynamics/linear_arx/linear_arx.h"
#include "cora/global/error.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearARX::reach are wrong.
void aux_check_inputs(const ReachProblem<> &problem, int64_t p, int64_t q, int64_t m) {
    // the fields the system uses, and the initial window
    reject_unused("reach", problem, Uses::noise_set | Uses::input);
    if (!(problem.initial_set && problem.initial_set->dim() == p * q))
        CORA_FAIL(Error::dimension_mismatch,
                  "reach: the initial set is the window of the first p outputs (" +
                      std::to_string(p * q) + ")");
    // the sets of the inputs and of the noise, then the horizon and the nominal input
    if (!(!problem.input_set || problem.input_set->dim() == m))
        CORA_FAIL(Error::dimension_mismatch, std::string("reach: U must have the input dimension"));
    if (!(!problem.noise_set || problem.noise_set->dim() == q))
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("reach: V must have the output dimension"));
    if (!(!problem.disturbance_set))
        CORA_FAIL(Error::not_supported,
                  std::string("reach: a linear ARX model has no disturbance W"));
}

/// Raises if the inputs of LinearARX::reach are wrong.
void aux_check_late(int64_t K, int64_t p, const ReachProblem<> &problem, int64_t m) {
    if (!(K >= p))
        CORA_FAIL(Error::wrong_value,
                  std::string("reach: the horizon must hold the given outputs"));
    if (!(!problem.input || (problem.input->shape().back() == m &&
                             (problem.input->ndim() == 1 || problem.input->shape()[0] >= K))))
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("reach: input must be (m) or one row per time point"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

ReachSet<> LinearARX::reach(const ReachProblem<> &problem) const {
    // check inputs
    InputChecks checks;

    const int64_t p = order(), q = output_dim(), m = input_dim();

    if (checks.on()) aux_check_inputs(problem, p, q, m);

    const int64_t K = priv_steps(time_step_, problem.t_final, "reach") + 1;

    if (checks.on()) aux_check_late(K, p, problem, m);

    // the model with the inputs [u; v] and the input set U x V
    const Zonotope &Y0 = *problem.initial_set;
    const Tensor like = Y0.center();
    const Zonotope U = problem.input_set
                           ? *problem.input_set
                           : Zonotope(like.zeros_like(Shape{m}), like.zeros_like(Shape{0, m}));
    LinearARX sys = *this;
    Zonotope Uv = U;
    if (problem.noise_set) {
        const Tensor I = like.eye_like(q).expand_dims(0);
        const Tensor Z = like.zeros_like(Shape{p, q, q});
        sys = LinearARX(A_bar_, Tensor::concat({B_bar_, Tensor::concat({I, Z}, 0)}, 2), time_step_);
        Uv = U.cart_prod(*problem.noise_set);
    }
    // the nominal run of the centers, then the generators of every time point at once
    Tensor u = problem.input ? *problem.input : like.zeros_like(Shape{m});
    if (u.ndim() == 2) u = u.slice(0, 0, K);
    u = u + U.center();
    if (problem.noise_set) {
        const Tensor v = problem.noise_set->center();
        u = Tensor::concat({u, u.ndim() == 2 ? v.expand_dims(0).broadcast_to(Shape{K, q}) : v},
                           int(u.ndim()) - 1);
    }
    const GOModel G = sys.compute_go(K, Y0.center().reshape(Shape{1, p, q}),
                                     u.ndim() == 1 ? u : u.expand_dims(0));
    const Tensor center = G.y->squeeze(0);                            // (K, q)
    const Tensor GY = Y0.generators().matmul(G.C.matrix_transpose()); // (K, g0, q)
    const int64_t gu = Uv.nr_generators();
    const Tensor GU = Uv.generators()
                          .matmul(G.D.matrix_transpose())
                          .reshape( // (K, K gu, q)
                              Shape{K, K * gu, q});
    ReachSet<> R;
    R.time_step = time_step_;
    for (int64_t k = 0; k < K; ++k) {
        // the inputs of the time points j <= k, none before the first computed output
        const int64_t inputs = k < p ? 0 : (k + 1) * gu;
        const Tensor gens = Tensor::concat({GY.slice(0, k, k + 1).squeeze(0),
                                            GU.slice(0, k, k + 1).squeeze(0).slice(0, 0, inputs)},
                                           0);
        R.time_point.emplace_back(center.slice(0, k, k + 1).squeeze(0), gens);
    }
    return R;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
