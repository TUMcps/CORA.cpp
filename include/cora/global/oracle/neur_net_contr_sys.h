// neur_net_contr_sys - lean::NeurNetContrSys, the closed loop of a nonlinear plant by CORALean
//
// verify_closed_loop decides as NeurNetContrSys::verify from the given verdicts of its parts.
// NeurNetContrSys::verify and verify_poly compute the verdicts themselves, with the reach and the
// checks of CORALean.
//
// Syntax:
//           lean::NeurNetContrSys loop(plant, layers, 1, dt);
//           auto sets = loop.reach(X0, U, t_final, alg, "singh");
//           auto poly = loop.reach_poly(X0_poly, U, t_final, alg);
//           auto switched = lean::reach_switched(switched_loop, X0_poly, 0, steps);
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
// Last update:   23-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/json.h"
#include "cora/global/oracle/neural_network.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/zonotope.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::lean {
// The runs of a loop ------------------------------------------------------------------------------

/// The sets of a closed loop: at the end of every control period, and over and at the end of every
/// step, in the states of the plant.
struct ClosedLoopReach {
    std::vector<Zonotope> time_point;    ///< at the end of each period
    std::vector<Zonotope> time_interval; ///< over each step
    std::vector<Zonotope> step_point;    ///< at the end of each step
};

/// The sets of a closed loop on polynomial zonotopes: over and at the end of every step, in the
/// states of the plant.
struct ClosedLoopPolyReach {
    std::vector<cora::lean::PolyZonotope> time_interval; ///< over each step
    std::vector<cora::lean::PolyZonotope> time_point;    ///< at the end of each step
};

/// A specification of a closed loop: the polytope A x <= b of the kind safeSet, unsafeSet or
/// invariant, checked at the times of its window (none: always).
struct ClosedLoopSpec {
    cora::Tensor A;                                  ///< the halfspaces (p, n)
    cora::Tensor b;                                  ///< their offsets (p)
    std::string kind;                                ///< safeSet, unsafeSet or invariant
    std::optional<std::pair<double, double>> window; ///< the closed time window
};

/// The verdict of verifyReach: whether every specification is proven, the boxes reached and the
/// boxes (lo, hi) of the verified leaves of the splits.
struct ClosedLoopReachVerdict {
    bool verified = false; ///< every run of the loop meets every specification
    int64_t reached = 0;   ///< the sets reached: the whole one and the pieces
    std::vector<std::pair<cora::Tensor, cora::Tensor>> leaves; ///< the boxes of the leaves
};

/// The answer of falsifyReach: whether a step end shows a violation, and its exact time as
/// "num/den" (empty without one).
struct ClosedLoopFalsification {
    bool falsified = false; ///< a run from x0 violates a specification at `time`
    std::string time;       ///< the sum of the step sizes up to that step end
};


// The loop ----------------------------------------------------------------------------------------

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

    /// The closed loop on polynomial zonotopes (neurNetContrSys.reachPoly) up to t_final, from X0
    /// with the external input set U, the plant by the orders of alg; none if the oracle refuses
    /// the run.
    std::optional<ClosedLoopPolyReach> reach_poly(const PolyZonotope &X0,
                                                  const std::optional<Zonotope> &U, double t_final,
                                                  const dynamics::alg::Linearization &alg,
                                                  const std::string &poly_method = "singh",
                                                  const std::string &regression_error = "") const;

    /// verify's verdict from X0 with nothing supplied (neurNetContrSys.verifyReach): steps of
    /// about alg.time_step over periods of dt up to t_final, the pieces cut at `cuts`, one per cut
    /// box depth first, up to `depth` levels.
    ClosedLoopReachVerdict verify(const Zonotope &X0, const std::optional<Zonotope> &U,
                                  double t_final, const dynamics::alg::Linearization &alg,
                                  const std::vector<ClosedLoopSpec> &specs, int64_t depth,
                                  const std::vector<int64_t> &cuts,
                                  const std::string &poly_method = "singh") const;

    /// The proof of a violating run from the state x0 of the initial box [lo, hi] under the
    /// constant external input u (neurNetContrSys.falsifyReach): the zonotope steps of about
    /// alg.time_step, the first step end whose set lies wholly in violation of a specification.
    ClosedLoopFalsification falsify(const cora::Tensor &lo, const cora::Tensor &hi,
                                    const cora::Tensor &x0, const std::optional<cora::Tensor> &u,
                                    double t_final, const dynamics::alg::Linearization &alg,
                                    const std::vector<ClosedLoopSpec> &specs,
                                    const std::string &poly_method = "singh") const;

    /// verify's verdict from the polynomial zonotope X0 (neurNetContrSys.verifyReachPoly).
    ClosedLoopReachVerdict verify_poly(const PolyZonotope &X0, const std::optional<Zonotope> &U,
                                       double t_final, const dynamics::alg::Linearization &alg,
                                       const std::vector<ClosedLoopSpec> &specs, int64_t depth,
                                       const std::vector<int64_t> &cuts,
                                       const std::string &poly_method = "singh",
                                       const std::string &regression_error = "") const;

  private:
    /// The operands that verifyReach and verifyReachPoly share.
    std::vector<Operand> verify_request(const std::optional<Zonotope> &U,
                                        const std::vector<ClosedLoopSpec> &specs, int64_t depth,
                                        const std::vector<int64_t> &cuts,
                                        const std::string &poly_method, const Json &layers,
                                        const std::string &dtype) const;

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

/// A discrete-time loop x+ = A x + a d + b whose network and actuation a an advisory chooses.
struct SwitchedLoop {
    std::vector<std::vector<NnLayer>> nets; ///< one network per advisory
    cora::Tensor A, d, b;                   ///< the step
    cora::Tensor act;                       ///< the actuation of each advisory
    /// The bounds of the watched coordinate at which an advisory is complied with: none, or
    /// (lo, hi), an infinite side left open.
    std::vector<std::optional<std::pair<double, double>>> comply;
    int64_t watch = 0; ///< the coordinate of the bounds
};

/// The run of a switched loop: the sets and the advisories (from 0) after every step.
struct SwitchedReach {
    std::vector<PolyZonotope> time_point; ///< the set after every step
    std::vector<int64_t> advisories;      ///< the advisory taken at every step
};

/// neurNetContrSys.reachSwitched: `steps` steps of the loop from X0 at the advisory `advisory`;
/// none if no advisory has the largest score on all of a set.
std::optional<SwitchedReach> reach_switched(const SwitchedLoop &loop, const PolyZonotope &X0,
                                            int64_t advisory, int steps,
                                            const std::string &poly_method = "singh");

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
