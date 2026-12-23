// priv_growth_weight - a Lyapunov weight for a linear system that may grow
//
// A weight of A bounds e^{tA} for a stable A only. A - growth I is stable for every growth above
// the spectral abscissa of A, the largest real part of an eigenvalue; its weight bounds e^{tA} by a
// constant times e^{growth t}. With growth = max(0, abscissa) + 1 / T the errors that the steps
// carry in the weight grow over the horizon T like the system itself and one factor e.
//
// Syntax:
//           std::optional<GrowthWeight> w = priv_growth_weight(A, horizon);
//
// Inputs:
//           A - system matrix (n, n)
//           horizon - the time T that the weight is used for
//
// Outputs:
//           w - the weight that the certificate check accepts, none if it accepts none
//
// See also: priv_krylov, priv_verify_zonotope_step

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the choice of a weight, which the certificate check proves
// CORA.cpp: coracpp/linearSys/lyapunov_weight
// CORALean: ContDynamics/LinearSys/Krylov/Operations/LyapunovCertificateFloat.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "dynamics/linear_sys/private/priv_krylov.h"

#include <optional>

namespace cora::dynamics {

/// A weight of A - growth I.
struct GrowthWeight {
    LyapunovWeight weight;
    double growth = 0;
};

/// The first weight of A - growth I that the certificate check accepts.
std::optional<GrowthWeight> priv_growth_weight(const Tensor &A, double horizon);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
