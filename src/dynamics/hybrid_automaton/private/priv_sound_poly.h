// priv_sound_poly - the proven hybrid reach over polynomial zonotopes, level sets and poly steps
//
// Every branch is a stay in a location from a polynomial zonotope and an uncertain start time to
// the horizon or out of the invariant, with the jumps through the guards its sets meet. A step is
// that of alg::Linearization on polynomial zonotopes (error loop, closed form) or of
// alg::Polynomialization; a guard or an invariant is a polytope or a level set. It covers automata
// of NonlinearSys flows that have a level set or a polynomial step or start set; the reason why a
// problem is not one of them is given as text. No step checks the flow at a guard and no crossing
// is pinned to a time point.
//
// Syntax:
//           if (priv_takes_sound_poly(locations, problem, a)) {
//               SoundPolyReach run(locations, problem, a);
//               LocationResult visit = run.visit(location, set, time, specs);
//           }
//
// Inputs:
//           locations - the locations of the automaton
//           problem - the problem of reach
//           a - its options
//           location - the index of the location of the stay
//           set - its start set
//           time - its uncertain start time
//           specs - the specifications of the location
//
// Outputs:
//           visit - the sets, the jumps and whether the specifications hold
//
// See also: priv_sound_reach, priv_sound_region, priv_reach_queue

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's steps and guard intersections have no bound of the rounding errors
// CORA.cpp: coracpp/hybridAutomaton/reach_sound
// CORALean: HybridDynamics/Operations/PolyTubeFloat.lean
// CORALean: HybridDynamics/Operations/RegionReachFloat.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_standard.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/sets/set.h"
#include "cora/specification/specification.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::dynamics {

/// Why the theorems do not cover the problem with the options; empty if they do.
std::string priv_sound_poly_refusal(const std::vector<Location> &locations,
                                    const alg::HybridStandard &a);

/// Whether the reach takes these steps: a covered automaton of nonlinear flows with a level set, an
/// alg::Polynomialization or a polynomial start set.
bool priv_takes_sound_poly(const std::vector<Location> &locations,
                           const HybridReachProblem &problem, const alg::HybridStandard &a);

/// The visits of one run. The automaton, the problem and the options must outlive it.
class SoundPolyReach {
  public:
    SoundPolyReach(const std::vector<Location> &locations, const HybridReachProblem &problem,
                   const alg::HybridStandard &a)
        : locations_(&locations), problem_(&problem), alg_(&a) {}

    /// The stay in the location from the set at the times `time`: until the horizon, a violated
    /// specification or out of the invariant, then the jumps.
    LocationResult visit(int64_t location, const sets::Set &X0, const TimeRange &time,
                         const std::vector<specification::Specification> &specs) const;

  private:
    const std::vector<Location> *locations_;
    const HybridReachProblem *problem_;
    const alg::HybridStandard *alg_;
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
