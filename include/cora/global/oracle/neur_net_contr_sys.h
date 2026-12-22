// neur_net_contr_sys - lean::NeurNetContrSys, the closed loop of a nonlinear plant by CORALean
//
// verify_closed_loop decides as NeurNetContrSys::verify from the given verdicts of its parts.
//
// Syntax:
//           lean::NeurNetContrSys loop(plant, layers, 1, dt);
//           auto sets = loop.reach(X0, U, t_final, alg, "singh");
//           run = lean::verify_closed_loop(lo, hi, "sensitivity", depth, violates, verdicts, sens);
//
// Outputs:
//           sets - the state sets of every period and step, computed by the float
//             definition of the oracle at the dtype of its unguaranteed operations (nearest)
//           run - the verdict of verify, its counts and the boxes of its pieces
//
// Per period:
//           the network's image appended to the state set (CORA's aux_appendU2X), the steps of
//           alg lin with its error loop on the plant extended by the network's output, each end
//           set reduced, and the projection to the plant's states
//
// See also: lean/nonlinear_sys.h, lean/neural_network.h, dynamics/neur_net_contr_sys

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       13-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/json.h"
#include "cora/global/oracle/neural_network.h"
#include "cora/global/oracle/zonotope.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::lean {

/// The sets of a closed loop: at the end of every control period, and over and at the end of every
/// step, in the states of the plant.
struct ClosedLoopReach {
    std::vector<Zonotope> time_point;    ///< at the end of each period
    std::vector<Zonotope> time_interval; ///< over each step
    std::vector<Zonotope> step_point;    ///< at the end of each step
};

/// The closed loop of a nonlinear plant and a neural network controller, computed by CORALean.
class NeurNetContrSys {
  public:
    /// The plant, its first `controls` inputs driven by the network of `layers`, sampled every dt.
    NeurNetContrSys(const cora::dynamics::NonlinearSys &plant, std::vector<NnLayer> layers,
                    int64_t controls, double dt);

    /// The sets of the periods 1 ... t_final / dt from X0 and the external input set U (none: no
    /// input), the plant by alg (the error loop) and the network at poly_method; none if the oracle
    /// refuses the run.
    std::optional<ClosedLoopReach> reach(const Zonotope &X0, const std::optional<Zonotope> &U,
                                         double t_final, const dynamics::alg::Linearization &alg,
                                         const std::string &poly_method = "singh") const;

  private:
    int64_t n_, m_, external_;
    double dt_;
    Json f_;
    std::vector<NnLayer> layers_;
};

/// The verdict of verify: the violating run (sample, step) if any, the verdict (neither: unknown),
/// the counts, and the boxes (lo, hi) of the pieces, of the verified leaves and the cut dimensions.
struct ClosedLoopVerifyRun {
    /// The violating run (sample, step), empty if none.
    std::vector<int64_t> violation;
    /// Whether verify falsified the specification.
    bool falsified = false;
    /// Whether verify verified it (neither: unknown).
    bool verified = false;
    /// The number of pieces reached.
    int64_t reached = 0;
    /// The number of pieces verified.
    int64_t verified_pieces = 0;
    /// The most splits of a piece.
    int64_t max_splits = 0;
    /// The boxes (lo, hi) of the pieces, in the order they are reached.
    std::vector<std::pair<cora::Tensor, cora::Tensor>> pieces;
    /// The boxes (lo, hi) of the verified leaves.
    std::vector<std::pair<cora::Tensor, cora::Tensor>> leaves;
    /// The dimension each split cuts.
    std::vector<int64_t> cuts;
};

// violates: per step, specification and sample; verdicts: the reaches in order; sens: per box
/// neurNetContrSys.verify (nearest only): CORA.cpp's verify on the box [lo, hi], by the rule
/// "sensitivity" or "widest" and depth levels, from the given verdicts of its parts.
ClosedLoopVerifyRun verify_closed_loop(const cora::Tensor &lo, const cora::Tensor &hi,
                                       const std::string &rule, int64_t depth,
                                       const std::vector<std::vector<std::vector<bool>>> &violates,
                                       const std::vector<bool> &verdicts,
                                       const std::vector<cora::Tensor> &sens);

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
