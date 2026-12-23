// priv_verify_growth - a growth rate with its weight for the verification by supports
//
// See also: priv_verify_growth.cpp

// Authors:       Claude Opus 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the rate and the weight that are proposed to the proven check
// CORA.cpp: coracpp/linearSys/verify_energy

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <cstdint>
#include <optional>
#include <vector>

namespace cora::dynamics {

/// A checked growth bound ||S^-1 e^{tA} S|| <= kappa e^{rate t}, with the row-major (n, n) weight P
/// it was checked with.
struct VerifyGrowth {
    double rate = 0;
    std::vector<double> P;
    double kappa = 1;
};

/// The rate max(0, spectral abscissa) + 1 / t_final with a Lyapunov weight of the row-major (n, n)
/// matrix a that the check accepts in the scales s; none if no proposal is accepted or
/// e^{rate t_final} overflows.
std::optional<VerifyGrowth> priv_verify_growth(const std::vector<double> &a,
                                               const std::vector<double> &s, int64_t n,
                                               double t_final);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
