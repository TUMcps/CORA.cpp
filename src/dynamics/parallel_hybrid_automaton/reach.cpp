// reach - the reachable sets of a parallel hybrid automaton
//
// The machinery of HybridAutomaton::reach on the location products: the queue of the sets that
// enter a location tuple, each analysed in its product (built when first reached) until its sets
// leave the merged invariant or reach t_final, its jumps (to location indices) at the end of the
// queue; instant transitions fire at once. The input set is one set of the global inputs. The
// branches carry location indices (location_tuple gives the tuple); a specification names location
// indices. Every run from the initial set with inputs in the input set is in the sets of its
// branches, as for HybridAutomaton::reach on each product.
//
// Raises Error::wrong_value if the problem has not exactly one initial set of dimension N, the
// start locations are no tuple, the horizon is not finite with t_final > t_start, the algorithm
// has more than one step size or flow, a final location is no tuple or a specification names no
// location index; Error::dimension_mismatch if the input set has not the G global inputs.
//
// Syntax:
//           R = PHA.reach(problem, alg);
//           R = PHA.reach(problem, alg, specs);
//
// Inputs:
//           PHA - a parallel hybrid automaton with N joint states and G global inputs
//           problem - initial_set (or initial_poly_set), start_locations, t_start, t_final,
//             input_set (of the G global inputs), final_locations (tuples)
//           alg - the algorithm (alg::HybridStandard) with one time_step for all products
//           specs - specifications, each with location indices; optional, default: none
//
// Outputs:
//           R - the branches and whether every specification held
//
// Guarantee: outer
//
// See also: HybridAutomaton::reach, location_product, simulate

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: hybridDynamics/@parallelHybridAutomaton/reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_reach.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_standard.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/settings.h"
#include "dynamics/hybrid_automaton/private/priv.h"
#include "dynamics/parallel_hybrid_automaton/private/priv.h"
#include "global/horizon_step.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if a specification names no location index.
void aux_check_index(int64_t index, int64_t count) {
    if (!(index >= 0 && index < count)) {
        CORA_FAIL(Error::wrong_value, "a specification names the location index " +
                                          std::to_string(index) + ", the automaton has " +
                                          std::to_string(count));
    }
}

/// Raises if the inputs of ParallelHybridAutomaton::reach are wrong.
void aux_check_inputs(const ParallelHybridAutomaton &PHA, const ParallelReachProblem &p,
                      const alg::HybridStandard &a, const std::vector<HybridSpecification> &specs) {
    validate_options(a);
    // one initial set of the joint states
    const int64_t n = PHA.dim();
    const bool one = p.initial_set.has_value() != p.initial_poly_set.has_value();
    if (!(one && (p.initial_set ? p.initial_set->dim() : p.initial_poly_set->dim()) == n)) {
        CORA_FAIL(Error::wrong_value,
                  "the problem needs exactly one initial set of the dimension " +
                      std::to_string(n));
    }
    if (!(std::isfinite(p.t_start) && std::isfinite(p.t_final) && p.t_final > p.t_start)) {
        CORA_FAIL(Error::wrong_value, std::string("t_final must be finite and after t_start"));
    }
    if (!(!p.input_set || p.input_set->dim() == PHA.input_dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the input set must have the " +
                                                 std::to_string(PHA.input_dim()) +
                                                 " global inputs");
    }
    // one step size and flow algorithm for all products
    if (!(a.time_step.size() == 1 && a.flow.size() <= 1)) {
        CORA_FAIL(Error::wrong_value, std::string("a parallel hybrid automaton takes one time_step "
                                                  "and at most one flow for all location tuples"));
    }
    // the tuples, and the specifications name location indices
    priv_check_tuple(PHA, p.start_locations);
    for (const std::vector<int64_t> &f : p.final_locations) {
        priv_check_tuple(PHA, f);
    }
    for (const HybridSpecification &s : specs) {
        for (const int64_t loc : s.locations) {
            aux_check_index(loc, PHA.number_of_locations());
        }
    }
}

/// The problem of the location products: the tuples as location indices.
HybridReachProblem aux_problem(const ParallelHybridAutomaton &PHA, const ParallelReachProblem &p) {
    HybridReachProblem out{.initial_set = p.initial_set,
                           .initial_poly_set = p.initial_poly_set,
                           .start_location = PHA.location_index(p.start_locations),
                           .t_start = p.t_start,
                           .t_final = p.t_final};
    if (p.input_set) {
        out.input_set = {*p.input_set};
    }
    for (const std::vector<int64_t> &f : p.final_locations) {
        out.final_locations.push_back(PHA.location_index(f));
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

HybridReachSet ParallelHybridAutomaton::reach(const ParallelReachProblem &problem,
                                              const alg::HybridReach &alg,
                                              const std::vector<HybridSpecification> &specs) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem, std::get<alg::HybridStandard>(alg), specs);
    }

    // 1. the problem of the products (it checks the tuples)
    const HybridReachProblem p = aux_problem(*this, problem);
    // 2. the products, built when the queue first reaches them
    ProductCache cache;
    // 3. the queue of HybridAutomaton::reach on them, its steps reaching t_final
    const alg::HybridStandard a =
        on_horizon(std::get<alg::HybridStandard>(alg), p.t_final, p.t_start);
    return priv_reach_queue(priv_location_at(*this, cache), p, a, specs);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
