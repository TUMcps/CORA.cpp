// location - the constructors of a location
//
//           x' = f(x, u) while x is in the invariant
//
// Every constructor checks that the invariant, the guards and the resets of the transitions have
// the dimension of the flow. Raises Error::wrong_input_in_constructor if they do not, if a linear
// flow is a batch of systems, or if c is no vector (n) or given twice. The outputs of a linear flow
// are those of a component of a ParallelHybridAutomaton, C x or, with D or k, the expressions of
// C x + D u + k; the sets of the location are those of its states. A flow with a disturbance or a
// noise is refused with Error::not_supported: make them inputs, with the matrix [B E].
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
//           flow - the linear system x' = A x + B u + c, a LinearSys (its output y = C x + D u + k)
//           c - the offset of a flow without one (n); optional, default: that of the flow, or zero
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
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: hybridDynamics/@location/location.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/nonlinear_reset/nonlinear_reset.h"
#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/dynamics/private/priv_linear_terms.h"
#include "global/format.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The flow and its outputs ------------------------------------------------------------------------

/// The flow with the offset c, if one is given apart; with D, an input matrix also where the
/// input does not enter the state, so that the location has the input.
LinearSys aux_flow(LinearSys sys, const std::optional<Tensor> &c) {
    if (!c && !(sys.D() && !sys.B())) {
        return sys;
    }
    const std::optional<Tensor> &offset = c ? c : sys.c();
    if (sys.A_sparse()) {
        return LinearSys(*sys.A_sparse(), *sys.B(), offset, sys.C(), sys.D(), sys.k());
    }
    const std::optional<Tensor> B =
        sys.B() || !sys.D() ? sys.B() : sys.A().zeros_like(Shape{sys.dim(), sys.input_dim()});
    return LinearSys(sys.A(), B, offset, sys.C(), sys.D(), sys.k());
}

/// The outputs C x + D u + k of a flow as expressions; none if they are C x.
std::vector<tensor::Expr> aux_output(const LinearSys &sys) {
    if (!sys.D() && !sys.k()) {
        return {};
    }
    const Tensor C = sys.C() ? *sys.C() : sys.A().eye_like();
    return LinearReset(C, sys.D(), sys.k()).nonlinear_reset().expressions();
}

/// The zero constant input of a nonlinear flow, a column of n entries.
CORA_FROM_NUMBERS Tensor aux_zero_vector(int64_t n) { return Tensor::zeros({n}); }

/// Raises if the inputs of aux_validate are wrong.
void aux_check_inputs(const Location &loc) {
    const int64_t n = loc.dim();
    if (!(region_dim(loc.invariant()) == n)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "the invariant has the dimension " + std::to_string(region_dim(loc.invariant())) +
                      ", the flow " + std::to_string(n));
    }
    for (const Transition &t : loc.transitions()) {
        if (!(region_dim(t.guard()) == n && reset_post_state_dim(t.reset()) == n)) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      "every guard and reset must have the dimension " + std::to_string(n) +
                          " of the flow");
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
    if (sys.A().ndim() != 2) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("the flow must be one system, not a batch"));
    }
    if (!priv_zero_term(sys.E()) || !priv_zero_term(sys.F())) {
        CORA_FAIL(
            Error::not_supported,
            "a location has no disturbance (E) and no noise (F); make them inputs of the flow, "
            "with the input matrix [B E] and the feedthrough [D F]");
    }
    if (c && sys.c()) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "the offset c is given twice, in the flow and beside it");
    }
    if (!(!c || c->shape() == std::vector<int64_t>({n}))) {
        CORA_FAIL(Error::wrong_input_in_constructor, "c must be a vector (" + std::to_string(n) +
                                                         "), got the shape " +
                                                         shape_text(c->shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Location::Location(std::string name, Region invariant, std::vector<Transition> transitions,
                   LinearSys flow, const std::optional<Tensor> &c)
    : name_(std::move(name)), invariant_(std::move(invariant)),
      transitions_(std::move(transitions)), flow_(std::move(flow)) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(std::get<LinearSys>(flow_), c);
    }

    // 1. the flow holds the offset c, given with it or apart
    const LinearSys sys = aux_flow(std::get<LinearSys>(flow_), c);
    flow_ = sys;
    // 2. the offset for the readers of c(), zero without one
    c_ = sys.c() ? *sys.c() : sys.A().zeros_like({sys.dim()});
    // 3. the outputs that are not C x
    output_ = aux_output(sys);
    // 4. the invariant and the guards fit the flow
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
