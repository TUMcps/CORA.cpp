// location - the constructors of a location
//
//           x' = f(x, u) while x is in the invariant
//
// Every constructor checks that the invariant, the guards and the resets of the transitions have
// the dimension of the flow. Error::wrong_input_in_constructor is raised if they do not, if a
// linear flow has an output map C or is a batch of systems, or if c is no vector (n) (with input
// checks on).
//
// Syntax:
//           Location loc(name, invariant, transitions, flow);
//           Location loc(name, invariant, transitions, flow, c);
//           Location loc(name, invariant, transitions, param_flow);
//           Location loc(name, invariant, transitions, nonlinear_flow);
//
// Inputs:
//           name - the name of the location, any string
//           invariant - the region the state stays in: a polytope or a level set of the dimension
//             of the flow
//           transitions - the jumps out of the location, each with a guard and a reset of that
//             dimension
//           flow - the linear system x' = A x + B u, a LinearSys without an output map C
//           c - the constant input of the flow (n); default: zero
//           param_flow - the linear parametric system x' = A x + B u + c, a LinParamSys with its
//             own c
//           nonlinear_flow - the nonlinear system x' = f(x, u), a NonlinearSys; c is zero
//
// Outputs:
//           loc - the location with the flow x' = A x + B u + c, or x' = f(x, u), inside the
//             invariant
//
// See also: location.h, Transition, HybridAutomaton

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: hybridDynamics/@location/location.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/hybrid_dynamics/location/location.h"
#include "cora/cont_dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/hybrid_dynamics/region.h"
#include "cora/hybrid_dynamics/transition/transition.h"
#include "global/format.h"

#include <cstdint>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The zero constant input of a nonlinear flow, a column of n entries.
CORA_FROM_NUMBERS Tensor aux_zero_vector(int64_t n) { return Tensor::zeros({n}); }

/// Raises if the inputs of aux_validate are wrong.
void aux_check_inputs(const Location &loc) {
    const int64_t n = loc.dim();
    if (!(region_dim(loc.invariant()) == n)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "Location: the invariant has the dimension " +
                      std::to_string(region_dim(loc.invariant())) + ", the flow " +
                      std::to_string(n));
    }
    for (const Transition &t : loc.transitions()) {
        if (!(region_dim(t.guard()) == n && t.reset().post_state_dim() == n)) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      "Location: every guard and reset must have the dimension " +
                          std::to_string(n) + " of the flow");
        }
    }
}

/// The invariant and every guard and reset of the dimension of the flow.
void aux_validate(const Location &loc) {
    // check inputs
    Validation checks;
    if (checks.on()) {
        aux_check_inputs(loc);
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Location::Location are wrong.
void aux_check_inputs(const LinearSys &sys, const std::optional<Tensor> &c) {
    const int64_t n = sys.dim();
    if (!(sys.A().ndim() == 2 && !sys.C())) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("Location: the flow must be one system without an output map C"));
    }
    if (!(!c || c->shape() == std::vector<int64_t>({n}))) {
        CORA_FAIL(Error::wrong_input_in_constructor, "Location: c must be a vector (" +
                                                         std::to_string(n) + "), got the shape " +
                                                         shape_text(c->shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Location::Location(std::string name, Region invariant, std::vector<Transition> transitions,
                   LinearSys flow, std::optional<Tensor> c)
    : name_(std::move(name)), invariant_(std::move(invariant)),
      transitions_(std::move(transitions)), flow_(std::move(flow)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(std::get<LinearSys>(flow_), c);
    }

    // 1. one flow without an output map
    const auto &sys = std::get<LinearSys>(flow_);
    // 2. the offset c of its states: given or zero
    c_ = c ? std::move(*c) : sys.A().zeros_like({sys.dim()});
    // 3. the invariant and the guards fit the flow
    aux_validate(*this);
}

Location::Location(std::string name, Region invariant, std::vector<Transition> transitions,
                   LinParamSys flow)
    : name_(std::move(name)), invariant_(std::move(invariant)),
      transitions_(std::move(transitions)), flow_(std::move(flow)),
      c_(std::get<LinParamSys>(flow_).c()) {
    // check inputs
    InputChecks checks;

    // 1. the system checked its c; the invariant and the guards remain
    aux_validate(*this);
}

Location::Location(std::string name, Region invariant, std::vector<Transition> transitions,
                   NonlinearSys flow)
    : name_(std::move(name)), invariant_(std::move(invariant)),
      transitions_(std::move(transitions)), flow_(std::move(flow)),
      c_(aux_zero_vector(std::get<NonlinearSys>(flow_).dim())) {
    // check inputs
    InputChecks checks;

    // 1. the invariant and the guards fit the flow
    aux_validate(*this);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
