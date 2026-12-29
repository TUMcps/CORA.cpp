// priv_sampled_distance - how far computed matrices of a step are from the exact ones, proven
//
// CORALean's LinearSys.sampledDistanceFloat with directed rounding, the operations of
// global/directed_rounding.h in the order of the definition, so that d is that of the oracle bit for
// bit. The exponential of [A M; 0 0] dt is enclosed by MatExp.expBallFloat at directed rounding:
// the balance scales, the Taylor sum of A dt / 2^sigma over interval matrices, its squarings and a
// balanced radius. While programs are checked (linprog_checked, "auto": on lean), the matrices that
// CORA.cpp computed with a matrix exponential or logarithm are refused unless d is of rounding size.
//
// Syntax:
//           std::optional<double> d = priv_sampled_distance(A, M, dt, S);
//           priv_check_sampled(A, M, dt, S, "linear_sys_dt");
//
// Inputs:
//           A - (n, n) continuous state matrix
//           M - (n, q) continuous terms
//           dt - the time step, at least 0
//           S - (n, n + q) computed [e^{A dt}, T M], T the integral of e^{A t} over [0, dt]
//
// Outputs:
//           d - at least every |S - [e^{A dt}, T M]|, empty if the enclosure fails
//
// See also: priv_verify_exp_ball, linear_sys_dt, simulate

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA takes the computed matrices as they are
// CORALean: ContDynamics/LinearSys/Operations/SampledDistanceFloat.lean
// CORA.cpp: coracpp/linearSys/sampled_distance

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <optional>

namespace cora::dynamics {

/// CORALean's LinearSys.sampledDistanceFloat at directed rounding; empty if it returns none or a
/// value is not finite.
std::optional<double> priv_sampled_distance(const Tensor &A, const Tensor &M, double dt,
                                            const Tensor &S);

/// While programs are checked, raises unless priv_sampled_distance is at most 1e-7 (1 + max |S|).
void priv_check_sampled(const Tensor &A, const Tensor &M, double dt, const Tensor &S,
                        const char *what);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
