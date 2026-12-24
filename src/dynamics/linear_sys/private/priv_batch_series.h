// priv_batch_series - the series of a step of linear systems on tensors, one per member of a batch
//
// e^{A dt} as a matrix D and a radius, the correction matrices F and G of the states and the
// inputs, and the solution of an input, for the system matrices A (..., n, n). The formulas are
// those of priv_verify_exp_ball and priv_verify_correction, in the same order: on the lean backend
// a member has the bits of the single system. Where these choose an order, every member has its
// own: the series runs to the largest one, and a member that has stopped gets no further terms. The
// orders, the halvings and the remainders are choices: computed in float64 without a gradient, on
// the device of A, or on the CPU for a device that may have no float64. The masks `failed`
// (..., 1, 1) are 1 for a member without an enclosure, whose values mean nothing.
//
// Syntax:
//           Tensor s = priv_batch_scales(A);
//           BatchBall ball = priv_batch_exp_ball(A, s, dt);
//           BatchPowers powers(A);
//           BatchCorrection F = priv_batch_correction_state(powers, s, dt);
//           BatchCorrection G = priv_batch_correction_input(powers, s, dt);
//           BatchInput input = priv_batch_input_solution(powers, s, dt, u);
//
// Inputs:
//           A - (..., n, n) system matrices
//           s - (..., n, 1) positive scales, powers of two
//           dt - step size, positive
//           u - (..., n, 1 + p) the constant input u0 and the generators M of the varying one
//
// Outputs:
//           ball - e^{A dt} within D plus a radius r in the scales
//           powers - the powers A^i / i!, computed once
//           F - the bounds of the correction matrix of the states
//           G - the bounds of the correction matrix of the inputs
//           input - the input's solution over a step
//
// See also: priv_batch_step, priv_verify_exp_ball, priv_verify_correction

// Authors:       Claude Opus 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the float series of the sound steps for a batch
// CORA.cpp: coracpp/linearSys/reach_standard_sound
// CORALean: ContDynamics/LinearSys/MatExp/Operations/ExpBallFloat.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <deque>
#include <vector>

namespace cora::dynamics {
// The results -------------------------------------------------------------------------------------

/// e^{A dt}: within r of D in the norm of the scales.
struct BatchBall {
    Tensor D;      ///< (..., n, n)
    Tensor r;      ///< (..., 1, 1)
    Tensor failed; ///< (..., 1, 1), no halving count or order was found
};

/// The powers A^i / i!, each from the one before.
class BatchPowers {
  public:
    explicit BatchPowers(Tensor A) : powers_{std::move(A)} {}

    const Tensor &A() const { return powers_.front(); }

    /// A^i / i! for i >= 1.
    const Tensor &power(int i);

  private:
    std::deque<Tensor> powers_; // entry i - 1 is A^i / i!; its references stay valid
};

/// The bounds of an interval matrix (..., n, n) per member.
struct BatchCorrection {
    Tensor inf, sup;
    Tensor failed; ///< (..., 1, 1), the sum does not stop by order 74 or has no remainder
};

/// The solution of the input over a step: the constant input's in [w_lo, w_hi] (..., n, 1), the
/// orders V_i (..., n, p) of the varying one and its remainder rho (..., n, 1).
struct BatchInput {
    Tensor w_lo, w_hi;
    std::vector<Tensor> V; ///< zero where a member needs no such order; empty: no varying input
    Tensor rho;
    Tensor failed; ///< (..., 1, 1), the series does not stop by order 74 or has no remainder
    Tensor V_lo;   ///< from substeps the lower ends of the first order, V[0] the upper; else none
};


// Interval matrices -------------------------------------------------------------------------------

/// Matrices with entries in [lo, hi].
struct BatchBox {
    Tensor lo, hi;
};

/// The product entry by entry, from its four corners.
BatchBox priv_batch_box_times(const BatchBox &X, const BatchBox &Y);

/// The matrix product, each entry the sum of its interval products from the last one on.
BatchBox priv_batch_box_matmul(const BatchBox &X, const BatchBox &Y);


// The scales and the norm -------------------------------------------------------------------------

/// The values for a choice: in float64 without a gradient, on the CPU if t is neither there nor on
/// CUDA, as another device ("mps") may have no float64.
Tensor priv_batch_exact(const Tensor &t);

/// The values of a choice on the device and in the type of `like`.
Tensor priv_batch_like(const Tensor &t, const Tensor &like);

/// The scales (..., n, 1) of priv_verify_balance_scales, one system after the other on the host: a
/// choice, for which any positive scales are sound.
Tensor priv_batch_scales(const Tensor &A);

/// max(0, max_j sum_k (|m_jk| s_k) / s_j) of M (..., n, n) as (..., 1, 1).
Tensor priv_batch_scaled_norm(const Tensor &M, const Tensor &s);

/// Whether an entry of the mask is not zero; a NaN counts.
bool priv_batch_any(const Tensor &mask);


// The series --------------------------------------------------------------------------------------

/// priv_verify_exp_ball per member.
BatchBall priv_batch_exp_ball(const Tensor &A, const Tensor &s, double dt);

/// priv_verify_correction_state per member.
BatchCorrection priv_batch_correction_state(BatchPowers &P, const Tensor &s, double dt);

/// priv_verify_correction_input per member.
BatchCorrection priv_batch_correction_input(BatchPowers &P, const Tensor &s, double dt);

/// priv_verify_input_solution (tight) per member, u = [u0, M].
BatchInput priv_batch_input_solution(BatchPowers &P, const Tensor &s, double dt, const Tensor &u);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
