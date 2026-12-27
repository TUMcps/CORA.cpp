// linear_reset - the class of resets of a transition
//
//           x+ = A x + B u + c
//
// The state before the jump x (n) and the input u (m) map to the state after it (q). Without B the
// input does not enter; without c there is no offset. evaluate maps a set (a zonotope, a polynomial
// zonotope or a zonotope bundle, with the input set) or points.
//
// Syntax:
//           LinearReset reset(A);
//           LinearReset reset(A, B);
//           LinearReset reset(A, B, c);
//
// Inputs:
//           A - the state map (q, n), from the n states before the jump to the q states after it
//           B - the input map (q, m); optional, default: none, the input does not enter
//           c - the offset (q); optional, default: none, no offset
//
// Outputs:
//           reset - the reset x+ = A x + B u + c
//
// See also: cora/dynamics/hybrid_automaton/transition/transition.h

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   ---
// Reviewed:      08-December-2026 (Tobias Ladner)

// CORA authors: Mark Wetzlinger
// CORA: hybridDynamics/@linearReset/linearReset.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/input_bind.h"
#include "cora/dynamics/hybrid_automaton/nonlinear_reset/nonlinear_reset.h"
#include "cora/global/display.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace cora::dynamics {

/// The reset x+ = A x + B u + c of a transition.
class LinearReset {
  private:
    // Data ----------------------------------------------------------------------------------------

    Tensor A_;                ///< the state matrix of the reset x+ = A x + B u + c
    std::optional<Tensor> B_; ///< the input matrix; none without inputs
    std::optional<Tensor> c_; ///< the constant offset; none: zero

  public:
    // Construction --------------------------------------------------------------------------------

    /// x+ = A x + B u + c; A (n+, n), B (n+, m) and c (n+) are optional single matrices.
    explicit LinearReset(Tensor A, std::optional<Tensor> B = std::nullopt,
                         std::optional<Tensor> c = std::nullopt);


    // Basic ---------------------------------------------------------------------------------------

    /// The matrix A of the reset.
    const Tensor &A() const noexcept { return A_; }

    /// The input matrix B of the reset, if it has one.
    const std::optional<Tensor> &B() const noexcept { return B_; }

    /// The offset c of the reset, if it has one.
    const std::optional<Tensor> &c() const noexcept { return c_; }

    /// The dimensions of the state before the jump, after it, and of the input (0 without B).
    int64_t pre_state_dim() const { return A_.shape().back(); }

    /// The dimension of the state after the reset.
    int64_t post_state_dim() const { return A_.shape()[0]; }

    /// The number of inputs of the reset.
    int64_t input_dim() const { return B_ ? B_->shape().back() : 0; }


    // Operators -----------------------------------------------------------------------------------

    /// isequal at the default tolerance.
    bool operator==(const LinearReset &other) const { return isequal(other); }

    /// The negation of operator==.
    bool operator!=(const LinearReset &other) const { return !isequal(other); }


    // Operations ----------------------------------------------------------------------------------

    /// The record of display, repr and to_json, see the file display.cpp.
    Record record() const;

    /// The image A X + B U + c of a zonotope or a zonotope bundle X; U (a zonotope of the input)
    /// enters only with B.
    sets::Set evaluate(const sets::ContSet &X,
                       const std::optional<sets::Zonotope> &U = std::nullopt) const;

    /// The images A x + B u + c of the points x (..., n), with the inputs u (..., m) or one (m).
    Tensor evaluate(const Tensor &x, const std::optional<Tensor> &u = std::nullopt) const;

    /// The identity reset x+ = x of n states with m inputs (B zero, c zero).
    static LinearReset eye(int64_t n, int64_t m = 1);

    /// Whether the two are equal up to tol (the default tolerance), see the file isequal.cpp.
    bool isequal(const LinearReset &other, Tol tol = std::nullopt) const;

    /// The same against a nonlinear reset, as functions.
    bool isequal(const NonlinearReset &other, Tol tol = std::nullopt) const;

    /// The reset of n states in N states: rows and columns state_bind (n) carry A, the inputs
    /// input_bind (m) of M carry B; the other states keep their values with `identity`, else 0.
    LinearReset lift(int64_t N, int64_t M, const std::vector<int64_t> &state_bind,
                     const std::vector<int64_t> &input_bind, bool identity) const;

    /// The same reset as a nonlinear reset f(x, u) = A x + B u + c.
    NonlinearReset nonlinear_reset() const;

    /// The reset of the joint state with the local inputs bound: outputs[k] (p_k, N) the output
    /// of component k on the joint state, input_binds[i] the binds of component i's inputs.
    LinearReset resolve(const std::vector<Tensor> &outputs,
                        const std::vector<std::vector<InputBind>> &input_binds) const;

    /// The sum of the resets of one shape, the identity added on the states id_states: the jump
    /// of resets that each map some states and set the rest to 0.
    static LinearReset synchronize(const std::vector<LinearReset> &resets,
                                   const std::vector<int64_t> &id_states = {});
};

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
