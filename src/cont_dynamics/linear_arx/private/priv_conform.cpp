// priv_conform - the suite and the data of conformance of the ARX models
//
// The state of an ARX model is the window of its last p outputs, so the initial state of a test
// case is the window of its first p measured outputs, and R0 is a set of windows (p q). The noise
// v(k) enters the output y(k), and through the window every later output, as an input with B_0 =
// I (CORA's augment_u_with_v); CORA refuses a disturbance W for ARX models, and so does this.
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


// ===========================================  MAIN  =========================================== //

ConformSuite priv_arx_conform_suite(const Trajectory &suite, const ReachProblem<> &problem,
                                    int64_t p, int64_t q, int64_t m, double time_step,
                                    const Tensor &like, const char *op) {
    const std::string name = op;
    if (problem.disturbance_set) {
        CORA_FAIL(Error::not_supported, name + ": an ARX model has no disturbance W (CORA)");
    }
    if (!suite.y() || suite.y()->shape()[2] < p) {
        CORA_FAIL(Error::wrong_value,
                  name + ": the test cases need the outputs of at least p time points");
    }
    // the window of the first p outputs of the first sample of every test case
    const int64_t M = suite.num_trajectories();
    const Tensor window = suite.y()->slice(1, 0, 1).slice(2, 0, p).reshape(Shape{M, p * q});
    const ConformDims dims{.n = p * q, .p = q, .m = m, .r = 0, .s = q, .time_step = time_step};
    return priv_conform_suite(suite, problem, dims, like, op, window);
}

ConformData priv_arx_conform_data(const LinearARX &sys, const ConformSuite &s) {
    const int64_t p = sys.order(), q = sys.output_dim(), m = sys.input_dim();
    const int64_t M = s.x0.shape()[0];
    // the model with the noise as an input of B_0 = I
    Tensor B_bar = sys.B_bar();
    if (s.s > 0) {
        std::vector<Tensor> blocks;
        for (int64_t j = 0; j <= p; ++j) {
            blocks.push_back(j == 0 ? B_bar.eye_like(q) : B_bar.zeros_like(Shape{q, q}));
        }
        B_bar = Tensor::concat({B_bar, Tensor::stack(blocks, 0)}, 2);
    }
    const LinearARX model(sys.A_bar(), B_bar, sys.time_step());
    // the GO model at the centers of the sets
    std::optional<Tensor> u_nom;
    if (s.U) {
        u_nom = s.u + s.U->center();
    }
    const Tensor y0 = (s.x0 + s.X0.center()).reshape(Shape{M, p, q});
    const GOModel G = model.compute_go(s.K, y0, m + s.s > 0 ? u_nom : std::nullopt);
    std::optional<Tensor> D;
    if (s.U) {
        D = G.D.expand_dims(0);
    }
    return priv_conform_data(s, G.C.expand_dims(0), D, *G.y, true);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
