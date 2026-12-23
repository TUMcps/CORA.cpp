// priv_krylov_scaling - a linear system in the states S^-1 x for the Krylov algorithms
//
// With an invertible diagonal S, x~ = S^-1 x solves x~' = S^-1 A S x~ + S^-1 B u from S^-1 X0, and
// C S x~ = C x are the outputs of the original. The sound Krylov algorithms on the scaled data thus
// enclose the original outputs. S holds powers of two, so that the scaled data is exact: every
// entry is scaled back and compared, and a single one that differs leaves the system as it was.
//
// The choice of S is tuning, so it must not refuse a run: where the scaled one is not_converged (a
// krylov_error near eps |S^-1 x|), the callers go on with S = I. The error bounds of a subspace
// grow with the quadratic form of A, which is large where the states have unbalanced units: x'' =
// -w^2 x has (w^2 - 1) / 2, and w in the states (w x, x').
//
// Syntax:
//           std::vector<int> e = priv_krylov_scale(A, vectors, C, horizon);
//
// Inputs:
//           A - the products with the state matrix
//           vectors - the start vectors v of e^{tA} v (the initial set, the columns of B)
//           C - the rows whose products with e^{tA} v are wanted
//           horizon - the time the vectors are followed for
//
// Outputs:
//           e - the exponents of S = diag(2^e): the inputs then hold the scaled data; empty:
//             nothing changed
//
// See also: krylov.cpp, priv_krylov_reach.h, priv_krylov_windows.cpp

// Authors:       Claude Opus 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA runs the Krylov algorithms in the given states
// CORALean: ContDynamics/LinearSys/Theorems/IsTrajectoryDiagScaling.lean
// CORALean: ContDynamics/LinearSys/Theorems/InputReachDiagScaling.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_krylov.h"
#include "dynamics/linear_sys/private/priv_krylov_reach.h"

#include <vector>

namespace cora::dynamics {

/// Moves A, the vectors and C to the states S^-1 x, all of them exactly or none; returns the
/// exponents of S = diag(2^e), empty where S = I: no gain, or an entry that is not exact.
std::vector<int> priv_krylov_scale(HostMatVec &A, std::vector<std::vector<double>> &vectors,
                                   KrylovOutputs &C, double horizon);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
