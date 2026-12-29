// test_lean_nncs_simulate - the closed-loop simulation of a neural network against CORALean
//
// NeurNetContrSys::simulate against neurNetContrSys.simulateRk4 (NeurNetContrSys.simulateRk4Float)
// on the periods and integration steps of CORA.cpp, bit for bit at nearest, with a controller of
// one linear layer: for a linear plant one step is the series of the period's solution to the
// fourth order (NeurNetContrSys.simulateRk4Float_linear). The runs approximate the trajectories
// and enclose nothing.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@neurNetContrSys/simulate.m [reals]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/neural_network/neural_network.h"
#include "dynamics/linear_sys/private/priv.h"
#include "dynamics/neur_net_contr_sys/private/priv_time_grid.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::nn;
using tensor::Expr;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vars = std::vector<Expr>;

Vars aux_field(const Vars &x, const Vars &u) { return {x[1], u[0] - sin(x[0]) - 0.2 * x[1]}; }

Json aux_trees(const Vars &f, int64_t n) {
    Json trees = Json::array();
    for (const Expr &e : f) {
        trees.push(
            Json::parse(e.to_json(int(n), [](double v) { return lean::Tensor::encode(v); })));
    }
    return trees;
}

void aux_loop(oracle::Random &rnd) {
    // a controller of one linear layer, a horizon that cuts the last period and inner step
    const Tensor W = rnd.matrix(1, 2), b = rnd.point(1);
    const NeuralNetwork nn({Linear(W, b)});
    const double dt = 0.1, t_final = 0.25, time_step = 0.04;
    const NeurNetContrSys sys(NonlinearSys(aux_field, 2, 1), nn, dt);
    const Tensor x0 = rnd.matrix(1, 2);
    const Trajectory mine = sys.simulate(x0, std::nullopt, t_final, time_step);

    // the trees: the plant over (x, u), the controller W x + b over the states
    const Vars x{Expr::var(0), Expr::var(1)};
    const Vars control{x[0] * W.data()[0] + x[1] * W.data()[1] + b.data()[0]};
    // the periods of CORA.cpp and the integration steps of their inner steps
    Json lengths = Json::array(), substeps = Json::array();
    std::vector<double> h;
    const std::vector<double> periods = priv_time_grid(0.0, t_final, dt);
    for (std::size_t p = 0; p + 1 < periods.size(); ++p) {
        const std::vector<double> inner = priv_time_grid(periods[p], periods[p + 1], time_step);
        lengths.push(int64_t(inner.size()) - 1);
        for (std::size_t i = 0; i + 1 < inner.size(); ++i) {
            const double length = inner[i + 1] - inner[i];
            const SimulationGrid grid = priv_simulation_grid(
                length, length, alg::RungeKutta4{.time_step = length}.max_step);
            h.push_back(grid.h);
            substeps.push(int64_t(grid.substeps));
        }
    }
    // the run of the oracle over these periods
    const lean::Reply reply =
        lean::ask("neurNetContrSys.simulateRk4",
                  {{"n", 2},
                   {"m", 1},
                   {"f", lean::Wire(aux_trees(aux_field(x, {Expr::var(2)}), 2), lean::dtype())},
                   {"ctrl", lean::Wire(aux_trees(control, 2), lean::dtype())},
                   {"p", 20},
                   {"x0", lean::Tensor(x0.matrix_transpose())},
                   {"lengths", lean::Wire(lengths, lean::dtype())},
                   {"h", lean::Tensor(Tensor::from_data(h, {int64_t(h.size()), 1}))},
                   {"substeps", lean::Wire(substeps, lean::dtype())}});
    const std::vector<lean::Tensor> states = reply.get<std::vector<lean::Tensor>>("x");
    test::check(states.size() == std::size_t(mine.num_steps()), "the number of points");
    for (std::size_t k = 0; k < states.size() && int64_t(k) < mine.num_steps(); ++k) {
        test::check(mine.points_at(int64_t(k)).reshape({2}).data() == states[k].gather().data(),
                    "the state at point " + std::to_string(k));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("neurNetContrSys.simulateRk4")) {
        return test::finish("lean nncs simulate");
    }
    oracle::run("neurNetContrSys.simulateRk4", aux_loop);
    return test::finish("lean nncs simulate");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
