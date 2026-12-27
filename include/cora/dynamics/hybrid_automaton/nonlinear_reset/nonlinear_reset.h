// nonlinear_reset - the class of nonlinear resets of a transition
//
//           x+ = f(x, u)
//
// The state before the jump x (n) and the input u (m) map to the state after it (q) through f,
// written on the symbolic variables x[0..n-1] and u[0..m-1] and called once. evaluate maps points
// exactly and a set to a zonotope that encloses its image: f linearized at the center, with the
// Lagrange remainder of order 2 over the box of the set (as the output set of a discrete-time
// system, NonlinearSysDT::output_set).
//
// Syntax:
//           NonlinearReset reset(f, n, m, q);
//           NonlinearReset reset(exprs, n, m);
//
// Inputs:
//           f - the map f(x, u), one expression per state after the jump
//           exprs - the q expressions of f on the variables 0..n-1 (x) and n..n+m-1 (u)
//           n - the number of states before the jump
//           m - the number of inputs (0: none)
//           q - the number of states after the jump
//
// Outputs:
//           reset - the reset x+ = f(x, u)
//
// See also: LinearReset, Transition, NonlinearSysDT

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: hybridDynamics/@nonlinearReset/nonlinearReset.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/input_bind.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/global/display.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace cora::dynamics {

class LinearReset; // linear_reset.h

/// A nonlinear reset x+ = f(x, u) of a transition.
class NonlinearReset {
  private:
    // Data ----------------------------------------------------------------------------------------

    std::vector<tensor::Expr> f_;               ///< the components of f on the variables x, then u
    int64_t n_;                                 ///< the number of states before the jump
    int64_t m_;                                 ///< the number of inputs
    std::shared_ptr<const NonlinearSysDT> sys_; ///< f as the output equation, for sets

  public:
    // Construction --------------------------------------------------------------------------------

    /// x+ = f(x, u) with n states before the jump, m inputs and q states after it.
    NonlinearReset(const InputVectorField &f, int64_t n, int64_t m, int64_t q);

    /// The reset of the expressions f on the variables 0..n-1 (x) and n..n+m-1 (u).
    NonlinearReset(std::vector<tensor::Expr> f, int64_t n, int64_t m);


    // Basic ---------------------------------------------------------------------------------------

    /// The components of f, on the variables x[0..n-1] and then u[0..m-1].
    const std::vector<tensor::Expr> &expressions() const noexcept { return f_; }

    /// The number of states before the jump.
    int64_t pre_state_dim() const noexcept { return n_; }

    /// The number of states after the jump.
    int64_t post_state_dim() const noexcept { return int64_t(f_.size()); }

    /// The number of inputs of the reset.
    int64_t input_dim() const noexcept { return m_; }


    // Operators -----------------------------------------------------------------------------------

    /// isequal at the default tolerance.
    bool operator==(const NonlinearReset &other) const { return isequal(other); }

    /// The negation of operator==.
    bool operator!=(const NonlinearReset &other) const { return !isequal(other); }


    // Operations ----------------------------------------------------------------------------------

    /// The record of display, repr and to_json, see the file display.cpp.
    Record record() const;

    /// The images f(x, u) of the points x (..., n), with the inputs u (..., m) or one (m).
    Tensor evaluate(const Tensor &x, const std::optional<Tensor> &u = std::nullopt) const;

    /// A zonotope that encloses f(X, U): the linearization at the centers with the remainder of
    /// order 2 over the boxes; X any set (its zonotope enclosure is used), U none: the input 0.
    sets::Zonotope evaluate(const sets::ContSet &X,
                            const std::optional<sets::Zonotope> &U = std::nullopt) const;

    /// Whether the two are equal up to tol (the default tolerance), see the file isequal.cpp.
    bool isequal(const NonlinearReset &other, Tol tol = std::nullopt) const;

    /// The same against a linear reset, as functions.
    bool isequal(const LinearReset &other, Tol tol = std::nullopt) const;

    /// The Jacobians of f at the point x (n) and the input u (m): x holds df/dx, u holds df/du.
    Jacobians jacobian(const Tensor &x, const std::optional<Tensor> &u = std::nullopt) const;

    /// The reset of n states in N states: f on the states state_bind (n) and the inputs
    /// input_bind (m) of M; the other states keep their values with `identity`, else 0.
    NonlinearReset lift(int64_t N, int64_t M, const std::vector<int64_t> &state_bind,
                        const std::vector<int64_t> &input_bind, bool identity) const;

    /// The reset with the local inputs bound: outputs[k] the outputs of component k on the joint
    /// state (variables 0..N-1), input_binds[i] the binds of component i's inputs.
    NonlinearReset resolve(const std::vector<std::vector<tensor::Expr>> &outputs,
                           const std::vector<std::vector<InputBind>> &input_binds) const;

    /// The sum of the resets of one shape, the identity added on the states id_states.
    static NonlinearReset synchronize(const std::vector<NonlinearReset> &resets,
                                      const std::vector<int64_t> &id_states = {});
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
