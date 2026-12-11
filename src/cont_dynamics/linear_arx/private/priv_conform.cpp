// priv_conform - the suite and the data of conformance of the ARX models
//
// The state of an ARX model is the window of its last p outputs, so the initial state of a test
// case is the window of its first p measured outputs, and R0 is a set of windows (p q). The noise
// v(k) enters the output y(k), and through the window every later output, as an input with B_0 =
// I. A disturbance W is refused for ARX models.
//
// Syntax:
//           ConformSuite s = priv_arx_conform_suite(suite, problem, p, q, m, dt, like, op);
//           ConformData d = priv_arx_conform_data(sys, s);
//
// See also: linear_arx/conform.cpp, nonlinear_arx/conform.cpp
//
// References:
//    [1] L. Luetzow, M. Althoff. "Reachset-conformant system identification", IEEE TAC 71(5),
//        2026.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@linearARX/linearARX.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_arx/private/priv.h"
#include "cont_dynamics/linear_sys_dt/private/priv.h"
#include "cora/cont_dynamics/conformance.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_arx/linear_arx.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The input matrix B_bar with the noise V (q components) appended as an input of B_0 = I, if any.
Tensor aux_noise_input_matrix(const Tensor &B_bar, int64_t noise, int64_t p, int64_t q) {
    if (noise == 0) {
        return B_bar;
    }
    std::vector<Tensor> blocks;
    for (int64_t j = 0; j <= p; ++j) {
        blocks.push_back(j == 0 ? B_bar.eye_like(q) : B_bar.zeros_like(Shape{q, q}));
    }
    return Tensor::concat({B_bar, Tensor::stack(blocks, 0)}, 2);
}

/// The nominal input of the test cases, the sampled inputs moved by the center of U; none without
/// U.
std::optional<Tensor> aux_nominal_input(const ConformSuite &s) {
    if (!s.U) {
        return std::nullopt;
    }
    return s.u + s.U->center();
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConformSuite priv_arx_conform_suite(const Trajectory &suite, const ReachProblem<> &problem,
                                    int64_t p, int64_t q, int64_t m, double time_step,
                                    const Tensor &like, const char *op) {
    // 1. the name of the operation, for the messages
    const std::string name = op;
    // 2. a disturbance W is refused: the noise enters the output
    if (problem.disturbance_set) {
        CORA_FAIL(Error::not_supported, name + ": an ARX model has no disturbance W");
    }
    // 3. the test cases need the outputs of p time points for the initial window
    if (!suite.y() || suite.y()->shape()[2] < p) {
        CORA_FAIL(Error::wrong_value,
                  name + ": the test cases need the outputs of at least p time points");
    }
    // 4. the number of test cases
    const int64_t M = suite.num_trajectories();
    // 5. the window of the first p outputs of the first sample of every test case
    const Tensor window = suite.y()->slice(1, 0, 1).slice(2, 0, p).reshape(Shape{M, p * q});
    // 6. the dimensions: the state is the window, the noise has q components
    const ConformDims dims{.n = p * q, .p = q, .m = m, .r = 0, .s = q, .time_step = time_step};
    // 7. the suite with that initial window
    return priv_conform_suite(suite, problem, dims, like, op, window);
}

ConformData priv_arx_conform_data(const LinearARX &sys, const ConformSuite &s) {
    // 1. the order, the number of outputs and of inputs
    const int64_t p = sys.order(), q = sys.output_dim(), m = sys.input_dim();
    // 2. the model with the noise as an input of B_0 = I
    const LinearARX model(sys.A_bar(), aux_noise_input_matrix(sys.B_bar(), s.s, p, q),
                          sys.time_step());
    // 3. the nominal input at the center of U, if there is one
    const std::optional<Tensor> u_nom = aux_nominal_input(s);
    // 4. the initial outputs at the center of the initial set, as windows
    const Tensor y0 = (s.x0 + s.X0.center()).reshape(Shape{s.x0.shape()[0], p, q});
    // 5. the general output model along the nominal run
    const GeneralOutputModel G =
        model.general_output_model(s.K, y0, m + s.s > 0 ? u_nom : std::nullopt);
    // 6. the feedthrough, if there is an input set
    const std::optional<Tensor> D = s.U ? std::optional<Tensor>(G.D.expand_dims(0)) : std::nullopt;
    // 7. the data of the model
    return priv_conform_data(s, G.C.expand_dims(0), D, *G.y, true);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
