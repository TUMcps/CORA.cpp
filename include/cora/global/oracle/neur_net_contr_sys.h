// neur_net_contr_sys - lean::NeurNetContrSys, the closed loop of a nonlinear plant by CORALean
//
// Syntax:
//           lean::NeurNetContrSys loop(plant, layers, 1, dt);
//           auto sets = loop.reach(X0, U, t_final, alg, "singh");
//
// Outputs:
//           sets - the state sets at the ends of the control periods, computed by the float
//             definition of the oracle at the dtype of its unguaranteed operations (nearest)
//
// Per period:
//           the network's image appended to the state set (CORA's aux_appendU2X), the steps of
//           alg lin with its error loop on the plant extended by the network's output, each end
//           set reduced, and the projection to the plant's states
//
// See also: lean/nonlinear_sys.h, lean/neural_network.h, cont_dynamics/neur_net_contr_sys

// Authors:       Claude Sonnet 5.5
// Written:       13-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms/linearization.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/oracle/json.h"
#include "cora/global/oracle/neural_network.h"
#include "cora/global/oracle/zonotope.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::lean {

/// The closed loop of a nonlinear plant and a neural network controller, computed by CORALean.
class NeurNetContrSys {
  public:
    /// The plant, its first `controls` inputs driven by the network of `layers`, sampled every dt.
    NeurNetContrSys(const cora::dynamics::NonlinearSys &plant, std::vector<NnLayer> layers,
                    int64_t controls, double dt);

    /// The state sets at the ends of the periods 1 ... t_final / dt from X0 and the external input
    /// set U (none: no input), the plant by alg (the error loop) and the network at poly_method;
    /// none if the oracle refuses the run.
    std::optional<std::vector<Zonotope>> reach(const Zonotope &X0, const std::optional<Zonotope> &U,
                                               double t_final,
                                               const dynamics::alg::Linearization &alg,
                                               const std::string &poly_method = "singh") const;

  private:
    int64_t n_, m_, external_;
    double dt_;
    Json f_;
    std::vector<NnLayer> layers_;
};

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
