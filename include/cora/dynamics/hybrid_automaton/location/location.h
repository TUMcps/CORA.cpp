// location - the class of locations of a hybrid automaton
//
//           x' = f(x, u) while x is in the invariant
//
// The flow is x' = A x + B u + c (a LinearSys and its constant input c, or a LinParamSys with its
// own c) or x' = f(x, u) (a NonlinearSys). The state flows while it is in the invariant, and it may
// leave by the transitions whose guards it reaches. A LinearSys has no constant input, so the
// location holds c (docs/cora-differences.md).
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
//           flow - the linear system x' = A x + B u, a LinearSys (its output y = C x)
//           c - the constant input of the flow (n); optional, default: zero
//           param_flow - the linear parametric system x' = A x + B u + c, a LinParamSys with its
//             own c
//           nonlinear_flow - the nonlinear system x' = f(x, u), a NonlinearSys; c is zero
//
// Outputs:
//           loc - the location with the flow x' = A x + B u + c, or x' = f(x, u), inside the
//             invariant
//
// See also: hybrid_automaton.h, transition.h

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   17-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: hybridDynamics/@location/location.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/dynamics.h"
#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/display.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/set.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

namespace cora::dynamics {

/// The continuous dynamics of a location.
using Flow = std::variant<LinearSys, LinParamSys, NonlinearSys>;

namespace detail {
/// Whether every alternative of a variant is a ContDynamics.
template <class V>
struct AllContDynamics : std::false_type {};
template <class... Systems>
struct AllContDynamics<std::variant<Systems...>>
    : std::bool_constant<(std::is_base_of_v<ContDynamics, Systems> && ...)> {};
} // namespace detail

static_assert(detail::AllContDynamics<Flow>::value,
              "every flow of a location is a continuous-time system");

/// A location of a hybrid automaton: an invariant, the transitions that leave it and a flow.
class Location {
  private:
    // Data ----------------------------------------------------------------------------------------

    std::string name_;                    ///< the name of the location
    Region invariant_;                    ///< the region in which the system may stay
    std::vector<Transition> transitions_; ///< the transitions that leave the location
    Flow flow_;                           ///< the continuous dynamics
    Tensor c_;                            ///< the constant offset of the flow (n)
    std::vector<tensor::Expr> output_;    ///< the outputs g(x, u); none: C of the flow, else x

  public:
    // Construction --------------------------------------------------------------------------------

    /// The flow x' = A x + B u + c of `flow` (its C x + D u + k the output of a component) inside
    /// `invariant`, left by `transitions`; c (n) gives the offset of a flow without one.
    Location(std::string name, Region invariant, std::vector<Transition> transitions,
             LinearSys flow, const std::optional<Tensor> &c = std::nullopt);

    /// The flow x' = A x + B u + c of a linear parametric system, with its own c.
    Location(std::string name, Region invariant, std::vector<Transition> transitions,
             LinParamSys flow);

    /// The nonlinear flow x' = f(x, u); c is zero.
    Location(std::string name, Region invariant, std::vector<Transition> transitions,
             NonlinearSys flow);


    // Basic ---------------------------------------------------------------------------------------

    /// The name of the location.
    const std::string &name() const noexcept { return name_; }

    /// The invariant of the location.
    const Region &invariant() const noexcept { return invariant_; }

    /// The transitions that leave the location.
    const std::vector<Transition> &transitions() const noexcept { return transitions_; }

    /// The flow of the location.
    const Flow &flow() const noexcept { return flow_; }

    /// The flow as a continuous-time system, whatever its class.
    const ContDynamics &system() const noexcept {
        return std::visit([](const auto &f) -> const ContDynamics & { return f; }, flow_);
    }

    /// The constant offset c of the flow.
    const Tensor &c() const noexcept { return c_; }

    /// The outputs y = g(x, u) on the variables x and then u; empty if they are C x of a linear
    /// flow, or the states.
    const std::vector<tensor::Expr> &output() const noexcept { return output_; }

    /// The number of states.
    int64_t dim() const {
        return std::visit([](const auto &f) { return f.dim(); }, flow_);
    }

    /// The number of inputs of the flow (the columns of B, 0 without B; the inputs of f).
    int64_t input_dim() const;


    // Operators -----------------------------------------------------------------------------------

    /// isequal at the default tolerance.
    bool operator==(const Location &other) const { return isequal(other); }

    /// The negation of operator==.
    bool operator!=(const Location &other) const { return !isequal(other); }


    // Operations ----------------------------------------------------------------------------------

    /// The input matrix B of a linear flow, if it has one (a nonlinear flow has none).
    const std::optional<Tensor> &B() const;

    /// The record of display, repr and to_json, see the file display.cpp.
    Record record() const;

    /// Whether the two are equal up to tol (the default tolerance), see the file isequal.cpp.
    bool isequal(const Location &other, Tol tol = std::nullopt) const;

    /// The reachable sets cut to the invariant, see pot_out.cpp.
    std::vector<sets::Set> pot_out(std::vector<sets::Set> R,
                                   const std::vector<std::array<int64_t, 2>> &ranges) const;

    /// The same location with the outputs y = g(x, u), which the inputs of other components of a
    /// parallel hybrid automaton read: the expressions g on the variables x and then u.
    Location with_output(std::vector<tensor::Expr> g) const;
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
