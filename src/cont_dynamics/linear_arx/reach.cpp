// reach - the reachable outputs of a linear ARX model from a window of outputs
//
// The output set at time point k is exact by the general output model [1]: the nominal output of
// the centers plus C_k times the generators of the initial window and D_kj times those of the input
// set of every time point j <= k, each input set independent. All time points come from one batched
// product. The noise set V enters as an input with B_0 = I. The nominal input is problem.input
// (default: zero) plus the center of the input set. Raises Error::dimension_mismatch if a set or
// the input does not fit p, q or m; Error::wrong_value if the horizon does not hold the p given
// outputs; Error::not_supported if the problem sets a field that this model does not use, or a
// disturbance set.
//
// Syntax:
//           ReachSet<> R = sys.reach(problem);
//
// Inputs:
//           sys - a linear ARX model of order p
//           problem - the problem:
//             initial_set - the window of the first p outputs Y0, dimension p q (required)
//             input_set - the set U of the input deviation, dimension m; default: the origin
//             noise_set - the set V of the output noise, dimension q; default: none
//             input - the nominal input, (m) or one row per time point (K, m); default: zero
//             t_final - the time horizon, at least (p - 1) sampling times
//
// Outputs:
//           R.time_point - the output sets (dimension q) at the times 0, dt, .., t_final
//           R.time_step - the sampling time
//
// See also: general_output_model, simulate
//
// References:
//    [1] L. Luetzow, M. Althoff. "Reachability analysis of ARMAX models", CDC 2023,
//        pp. 7027-7034.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@linearARX/reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys_dt/private/priv.h"
#include "cora/cont_dynamics/conformance.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_arx/linear_arx.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <string>
#include <utility>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The set of the inputs: the given one, or the zero set.
Zonotope aux_input_set(const ReachProblem<> &problem, const Tensor &like, int64_t m) {
    return problem.input_set ? *problem.input_set
                             : Zonotope(like.zeros_like(Shape{m}), like.zeros_like(Shape{0, m}));
}

/// The model with the inputs [u; v] and the input set U x V, if there is noise; else the model and
/// the input set themselves.
std::pair<LinearARX, Zonotope> aux_noisy_model(const LinearARX &self, const ReachProblem<> &problem,
                                               const Zonotope &U, const Tensor &like) {
    if (!problem.noise_set) {
        return {self, U};
    }
    const int64_t q = self.output_dim(), p = self.order();
    const Tensor I = like.eye_like(q).expand_dims(0);
    const Tensor Z = like.zeros_like(Shape{p, q, q});
    return {LinearARX(self.A_bar(), Tensor::concat({self.B_bar(), Tensor::concat({I, Z}, 0)}, 2),
                      self.time_step()),
            U.cart_prod(*problem.noise_set)};
}

/// The nominal input of the centers: the given input (or zero) plus the center of U, and the
/// center of the noise set appended.
Tensor aux_nominal_input(const ReachProblem<> &problem, const Zonotope &U, const Tensor &like,
                         int64_t K, int64_t m, int64_t q) {
    Tensor u = problem.input ? *problem.input : like.zeros_like(Shape{m});
    if (u.ndim() == 2) {
        u = u.slice(0, 0, K);
    }
    u = u + U.center();
    if (problem.noise_set) {
        const Tensor v = problem.noise_set->center();
        u = Tensor::concat({u, u.ndim() == 2 ? v.expand_dims(0).broadcast_to(Shape{K, q}) : v},
                           int(u.ndim()) - 1);
    }
    return u;
}

/// The zonotope of every time point: the nominal output as center, the generators of the initial
/// window and of the inputs of all time points j <= k, as given by the model G.
ReachSet<> aux_time_points(const GeneralOutputModel &G, const Zonotope &Y0, const Zonotope &Uv,
                           int64_t K, int64_t p, double time_step) {
    const Tensor center = G.y->squeeze(0);                            // (K, q)
    const Tensor GY = Y0.generators().matmul(G.C.matrix_transpose()); // (K, g0, q)
    const int64_t gu = Uv.nr_generators();
    const Tensor GU = Uv.generators()
                          .matmul(G.D.matrix_transpose())
                          .reshape( // (K, K gu, q)
                              Shape{K, K * gu, center.shape()[1]});
    ReachSet<> R;
    R.time_step = time_step;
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


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearARX::reach are wrong.
void aux_check_inputs(const ReachProblem<> &problem, int64_t p, int64_t q, int64_t m,
                      double time_step) {
    // the fields the system uses, and the initial window
    reject_unused("reach", problem, Uses::noise_set | Uses::input);
    if (!(problem.initial_set && problem.initial_set->dim() == p * q)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "reach: the initial set is the window of the first p outputs (" +
                      std::to_string(p * q) + ")");
    }
    // the sets of the inputs and of the noise, then the horizon and the nominal input
    if (!(!problem.input_set || problem.input_set->dim() == m)) {
        CORA_FAIL(Error::dimension_mismatch, std::string("reach: U must have the input dimension"));
    }
    if (!(!problem.noise_set || problem.noise_set->dim() == q)) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("reach: V must have the output dimension"));
    }
    if (!(!problem.disturbance_set)) {
        CORA_FAIL(Error::not_supported,
                  std::string("reach: a linear ARX model has no disturbance W"));
    }
    // the horizon holds the given outputs, the nominal input has a row per time point
    const int64_t K = priv_steps(time_step, problem.t_final, "reach") + 1;
    if (!(K >= p)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("reach: the horizon must hold the given outputs"));
    }
    if (!(!problem.input || (problem.input->shape().back() == m &&
                             (problem.input->ndim() == 1 || problem.input->shape()[0] >= K)))) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("reach: input must be (m) or one row per time point"));
    }
}


} // namespace


// ===========================================  MAIN  =========================================== //

ReachSet<> LinearARX::reach(const ReachProblem<> &problem) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(problem, order(), output_dim(), input_dim(), time_step());
    }

    // 1. the sizes: order, outputs, inputs
    const int64_t p = order(), q = output_dim(), m = input_dim();
    // 2. the number of time points
    const int64_t K = priv_steps(time_step(), problem.t_final, "reach") + 1;
    // 3. the initial window of outputs
    const Zonotope &Y0 = *problem.initial_set;
    // 4. the set of the inputs
    const Zonotope U = aux_input_set(problem, Y0.center(), m);
    // 5. the model with the inputs [u; v] and the input set U x V
    const auto [sys, Uv] = aux_noisy_model(*this, problem, U, Y0.center());
    // 6. the nominal input of the centers
    const Tensor u = aux_nominal_input(problem, U, Y0.center(), K, m, q);
    // 7. the nominal run of the centers, with the generators of every time point at once
    const GeneralOutputModel G = sys.general_output_model(K, Y0.center().reshape(Shape{1, p, q}),
                                                          u.ndim() == 1 ? u : u.expand_dims(0));
    // 8. the zonotope of every time point
    return aux_time_points(G, Y0, Uv, K, p, time_step());
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
