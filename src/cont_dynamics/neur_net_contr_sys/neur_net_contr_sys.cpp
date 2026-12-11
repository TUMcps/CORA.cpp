// neur_net_contr_sys - the constructor of the neural network controlled system
//
//           x' = f(x, u_nn, u_ext),   u_nn(t) = N(x(k dt)) for k dt <= t < (k+1) dt
//
// The closed loop is the plant extended by the held network outputs: f_ext(x, u_nn, u_ext) = (f(x,
// u_nn, u_ext), 0). The plant's inputs are ordered (u_nn, u_ext), so the variables of the plant's
// expressions are already those of the extended system, x_ext = (x, u_nn) and u_ext after them, and
// the extended system is built from the plant's expressions without substituting anything. Raises
// Error::wrong_input_in_constructor if dt is not positive and finite, the network does not take the
// n states of the plant, or the plant has fewer inputs than the network has outputs.
//
// Syntax:
//           NeurNetContrSys sys(plant, nn, dt);
//
// Inputs:
//           plant - the nonlinear system x' = f(x, u) of the plant; its first nn.output_dim()
//             inputs are controlled by the network, the others are external inputs
//           nn - the neural network, from the n states of the plant to the controlled inputs
//           dt - the control period, positive and finite
//
// Outputs:
//           sys - the plant controlled by the network, which is sampled every dt and whose output
//             is held constant over a period
//
// See also: neur_net_contr_sys.h, reach.cpp

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: contDynamics/@neurNetContrSys/neurNetContrSys.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/cont_dynamics/dynamics.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/nn/neural_network/neural_network.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora::nn;
using namespace cora::tensor;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises if the inputs of aux_closed_loop are wrong.
void aux_check_inputs(double dt, const NeuralNetwork &nn, const NonlinearSys &plant) {
    // the sampling time, and the sizes of the network and the plant
    if (!(dt > 0 && dt < 1e300)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "NeurNetContrSys: the sampling time must be positive, got " + std::to_string(dt));
    }
    if (!(nn.input_dim() == plant.dim())) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "NeurNetContrSys: the network takes " + std::to_string(nn.input_dim()) +
                      " inputs, the plant has " + std::to_string(plant.dim()) + " states");
    }
    if (!(plant.input_dim() >= nn.output_dim())) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "NeurNetContrSys: the network gives " + std::to_string(nn.output_dim()) +
                      " outputs, the plant takes " + std::to_string(plant.input_dim()) + " inputs");
    }
}

/// The checks of the constructor, then the plant with the m controlled inputs as states of zero
/// derivative; the external inputs stay.
NonlinearSys aux_closed_loop(const NonlinearSys &plant, const NeuralNetwork &nn, double dt) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dt, nn, plant);
    }

    // the plant's expressions already index the extended system, so only the zeros are added
    const int64_t m = nn.output_dim();
    return {[&](const std::vector<Expr> &, const std::vector<Expr> &) {
                std::vector<Expr> f = plant.expressions();
                for (int64_t j = 0; j < m; ++j) {
                    f.emplace_back(0.0);
                }
                return f;
            },
            plant.dim() + m, plant.input_dim() - m};
}

} // namespace


// ===========================================  MAIN  =========================================== //

NeurNetContrSys::NeurNetContrSys(NonlinearSys plant, NeuralNetwork nn, double dt)
    : Dynamics("NeurNetContrSys"), plant_(std::move(plant)), nn_(std::move(nn)), dt_(dt),
      closed_loop_(aux_closed_loop(plant_, nn_, dt_)) {}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
