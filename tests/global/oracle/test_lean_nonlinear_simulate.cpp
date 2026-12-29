// test_lean_nonlinear_simulate - the Runge-Kutta runs of nonlinear systems against CORALean
//
// NonlinearSys::simulate and NonlinParamSys::simulate (runge_kutta4) against
// nonlinearSys.simulateRk4 (NonlinearSys.simulateRk4Float) on the grid of CORA.cpp, bit for bit
// at nearest: for a linear field one step is the series of e^{hA} to the fourth order
// (NonlinearSys.simulateRk4Float_linear). The runs approximate the trajectories and enclose
// nothing.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@nonlinearSys/simulate.m [reals]
// ORACLE: contDynamics/@nonlinParamSys/simulate.m [reals]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/runge_kutta4.h"
#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/linear_sys/private/priv.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using tensor::Expr;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vars = std::vector<Expr>;

Vars aux_field(const Vars &x, const Vars &u) {
    return {x[1] - 0.1 * x[0] * x[0], sin(x[0]) * u[0] - x[1]};
}

Vars aux_parametric(const Vars &x, const Vars &u, const Vars &p) {
    return {p[0] * x[1] + u[0], x[0] * x[1] - p[0] * x[0]};
}

Vars aux_vars(int64_t from, int64_t count) {
    Vars out;
    for (int64_t i = 0; i < count; ++i) {
        out.push_back(Expr::var(int(from + i)));
    }
    return out;
}

/// The oracle's run of the trees from x0 under u on the grid, against the points of the trajectory.
void aux_compare(const std::string &what, const Vars &f, const Tensor &x0, const Tensor &u,
                 const SimulationGrid &grid, const Trajectory &mine, int64_t run) {
    // the request: the trees, the start, the input and the grid
    const int64_t n = x0.shape()[0], m = u.shape()[0];
    Json trees = Json::array();
    for (const Expr &e : f) {
        trees.push(
            Json::parse(e.to_json(int(n), [](double v) { return lean::Tensor::encode(v); })));
    }
    const lean::Reply reply =
        lean::ask("nonlinearSys.simulateRk4", {{"n", n},
                                               {"m", m},
                                               {"f", lean::Wire(trees, lean::dtype())},
                                               {"p", 20},
                                               {"x0", lean::Tensor(x0.expand_dims(-1))},
                                               {"u", lean::Tensor(u.expand_dims(-1))},
                                               {"h", grid.h},
                                               {"substeps", grid.substeps},
                                               {"steps", grid.steps}});
    // bit for bit at every point
    const std::vector<lean::Tensor> states = reply.get<std::vector<lean::Tensor>>("x");
    test::check(states.size() == std::size_t(mine.num_steps()), what + ": the number of points");
    for (std::size_t k = 0; k < states.size() && int64_t(k) < mine.num_steps(); ++k) {
        const Tensor x = mine.points_at(int64_t(k)).slice(0, run, run + 1).reshape({n});
        test::check(x.data() == states[k].gather().data(),
                    what + ": the state at point " + std::to_string(k));
    }
}

void aux_nonlinear(oracle::Random &rnd) {
    const NonlinearSys sys(aux_field, 2, 1);
    const Vars f = aux_field(aux_vars(0, 2), aux_vars(2, 1));
    for (const auto &[step, max_step] : {std::pair{0.0, 0.01}, {0.05, 0.02}}) {
        const Tensor x0 = rnd.matrix(3, 2), u = rnd.point(1);
        const alg::RungeKutta4 options{.time_step = step, .max_step = max_step};
        const Trajectory traj =
            sys.simulate({.initial_state = x0, .input = u, .t_final = 0.2}, options);
        for (int64_t run = 0; run < 3; ++run) {
            aux_compare("nonlinearSys", f, x0.slice(0, run, run + 1).reshape({2}), u,
                        priv_simulation_grid(0.2, step, max_step), traj, run);
        }
    }
}

void aux_parameters(oracle::Random &rnd) {
    const NonlinParamSys sys(aux_parametric, 2, 1, 1);
    // the parameter is a further input of the trees
    const Vars f = aux_parametric(aux_vars(0, 2), aux_vars(2, 1), aux_vars(3, 1));
    const Tensor x0 = rnd.matrix(2, 2), u = rnd.point(1), p = rnd.point(1);
    const Trajectory traj =
        sys.simulate({.initial_state = x0, .input = u, .t_final = 0.02, .parameter = p});
    const alg::RungeKutta4 options;
    for (int64_t run = 0; run < 2; ++run) {
        aux_compare("nonlinParamSys", f, x0.slice(0, run, run + 1).reshape({2}),
                    Tensor::concat({u, p}, 0),
                    priv_simulation_grid(0.02, options.time_step, options.max_step), traj, run);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("nonlinearSys.simulateRk4")) {
        return test::finish("lean nonlinear simulate");
    }
    oracle::run("nonlinearSys.simulateRk4", [](oracle::Random &rnd) {
        aux_nonlinear(rnd);
        aux_parameters(rnd);
    });
    return test::finish("lean nonlinear simulate");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
