// priv_verify_substeps - the enclosures of a step size that are refused at once, from substeps
//
// Where the series of a step size dt do not pass their tests (||A|| dt large), CORALean takes the
// substep h = 2^-k dt with balanced norm of A h at most 1, the matrices e^{A j h} and
// int_0^{j h} e^{As} ds at the N = 2^k nodes by doubling, and composes the enclosures of dt from
// them (verifyZonoLevelSubstepsFloat). Bit for bit at nearest.
//
// Syntax:
//           auto L = priv_verify_substeps(powers, A, s, input, dt, full);
//
// Inputs:
//           powers - the powers of A
//           A - system matrix (n, n)
//           s - balance scales of A
//           input - [B uc], [B GU] and whether they are nonzero
//           dt - step size
//           full - whether the curvatures F and G are bounded
//
// Outputs:
//           L - the enclosures of dt, empty if there is no k <= 16 or a part is refused
//
// See also: priv_verify_zonotope_step.h
//
// References: none (the composition from substeps is not from a paper)

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORALean: ContDynamics/LinearSys/Operations/VerifyZonoLevelSubstepsFloat.lean
// CORALean: ContDynamics/LinearSys/Operations/SubstepNodesFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#pragma once

#include "dynamics/linear_sys/private/priv_verify_zonotope_step.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace cora::dynamics {

/// [B uc] (n) and [B GU] (n, p), row-major, and whether they are nonzero.
struct VerifySubstepInput {
    const std::vector<double> &u0, &MU;
    int64_t p = 0;
    bool has_u = false;
};

/// LinearSys.verifyZonoLevelSubstepsFloat.
std::optional<VerifyZonoStepCache> priv_verify_substeps(VerifyPowers &P, const Tensor &A,
                                                        const std::vector<double> &s,
                                                        const VerifySubstepInput &input, double dt,
                                                        bool full);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
