// neur_net_contr_sys_fixture - the system the neurNetContrSys tests share
//
// A van der Pol oscillator whose second input is driven by a tanh network and whose first input is
// external, a start set, an input set, and the options of reach.
//
// Syntax:
//           const NeurNetContrSys sys(fixture::plant(), fixture::network(), 0.05);
//
// See also: test_neur_net_contr_sys_reach.cpp

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/nonlinear/tanh.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/activation.h"
#include "cora/sets/zonotope/zonotope.h"

#include <vector>

namespace fixture {


/// x' = (x2 + u_ext, (1 - x1^2) x2 - x1 + u_nn): the network drives the first input.
inline cora::dynamics::NonlinearSys plant() {
    return cora::dynamics::NonlinearSys(
        [](const std::vector<cora::tensor::Expr> &x, const std::vector<cora::tensor::Expr> &u) {
            return std::vector<cora::tensor::Expr>{x[1] + u[1],
                                                   (1 - x[0] * x[0]) * x[1] - x[0] + u[0]};
        },
        2, 2);
}

/// Two tanh layers with 3 hidden neurons and one output.
inline cora::nn::NeuralNetwork network() {
    return cora::nn::NeuralNetwork(
        {{cora::Tensor({{0.8, -0.5}, {0.3, 0.9}, {-0.6, 0.4}}), cora::Tensor({0.1, -0.2, 0.0})},
         cora::nn::Tanh(),
         {cora::Tensor({{0.7, -0.4, 0.5}}), cora::Tensor({0.05})},
         cora::nn::Tanh()});
}

inline cora::sets::Zonotope X0() {
    return cora::sets::Zonotope(cora::Tensor({1.4, 2.3}), cora::Tensor({{0.05, 0.0}, {0.0, 0.04}}));
}
inline cora::sets::Zonotope U() {
    return cora::sets::Zonotope(cora::Tensor({0.0}), cora::Tensor({{0.01}}));
}

/// The plant's algorithm: 0.025 steps, four Taylor terms, order 20.
inline cora::dynamics::ClosedLoopOptions options() {
    cora::dynamics::ClosedLoopOptions o;
    o.plant = {.time_step = 0.025, .taylor_terms = 4, .zonotope_order = 20};
    return o;
}

} // namespace fixture

// ---------------------------------------  END OF CODE  ---------------------------------------- //
