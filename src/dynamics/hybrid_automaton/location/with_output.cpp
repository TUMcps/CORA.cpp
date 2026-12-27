// with_output - a location with the outputs y = g(x, u)
//
// The output of a linear flow is C x, that of a nonlinear one its states. A component of a parallel
// hybrid automaton whose neighbours read something else, a nonlinear function of its states, an
// offset or a feedthrough of its inputs, says so in its locations.
//
// Raises Error::wrong_value if there is no expression or one uses more variables than states and
// inputs.
//
// Syntax:
//           out = L.with_output(g);
//
// Inputs:
//           L - a location with n states and m inputs
//           g - the outputs as expressions of the variables 0..n-1 (the states) and n..n+m-1 (the
//             inputs), at least one
//
// Outputs:
//           out - the same location with these outputs
//
// See also: ParallelHybridAutomaton::merge_flows

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA keeps the output equation in the system of the location

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "dynamics/hybrid_automaton/private/priv_binds.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises if the inputs of Location::with_output are wrong.
void aux_check_inputs(const std::vector<tensor::Expr> &g, int64_t variables) {
    if (g.empty()) {
        CORA_FAIL(Error::wrong_value, "g needs at least one output");
    }
    for (const tensor::Expr &e : g) {
        if (!(priv_max_var(e) < variables)) {
            CORA_FAIL(Error::wrong_value,
                      "an output may use the " + std::to_string(variables) +
                          " states and inputs of the location, got the variable " +
                          std::to_string(priv_max_var(e)));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Location Location::with_output(std::vector<tensor::Expr> g) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(g, dim() + input_dim());
    }

    // 1. the same location
    Location out = *this;
    // 2. its outputs
    out.output_ = std::move(g);
    return out;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
