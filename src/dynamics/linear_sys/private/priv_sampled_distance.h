// priv_sampled_distance - how far computed matrices of a step are from the exact ones, proven
//
// The exponential of [A M; 0 0] dt is enclosed with directed rounding (global/directed_rounding.h):
// the balance scales (of the matrix with 2^-40 of its largest entry for the zeros), the Taylor sum
// of A dt / 2^sigma over interval matrices, its squarings and a balanced radius; d is the farthest
// entry of S from that enclosure. While programs are checked (linprog_checked, "auto": on lean),
// matrices computed with a matrix exponential or logarithm are refused unless d is of rounding
// size.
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

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <optional>

namespace cora::dynamics {

/// The bound d; empty if the enclosure fails or a value is not finite.
std::optional<double> priv_sampled_distance(const Tensor &A, const Tensor &M, double dt,
                                            const Tensor &S);

/// While programs are checked, raises unless priv_sampled_distance is at most 8 sqrt(eps)
/// (1 + max |S|), 1.2e-7 in doubles.
void priv_check_sampled(const Tensor &A, const Tensor &M, double dt, const Tensor &S,
                        const char *what);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
