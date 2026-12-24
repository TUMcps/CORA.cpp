// priv_batch_substeps - the enclosures of the members whose step is too large, from substeps
//
// Where the series of a step size dt do not pass their tests (||A|| dt large), the member takes the
// substep h = 2^-k dt with a balanced norm of A h of at most 1, the matrices e^{A j h} and
// int_0^{j h} e^{As} ds at the 2^k nodes by doubling, and composes the enclosures of dt from them.
// The formulas are those of priv_verify_substeps in the same order: on the lean backend a member
// has the bits of the single system. The members of one k go together, the nodes on an axis of
// their own. A member that is not refused keeps every bit.
//
// Syntax:
//           priv_batch_substeps(A, u, dt, usable, L);
//
// Inputs:
//           A - (..., n, n) system matrices
//           u - (..., n, 1 + p) the constant input u0 and the generators M of the varying one
//           dt - step size, positive
//           usable - (..., 1, 1), 1 for a member with scales
//           L - the enclosures of dt; those with L.failed are refused
//
// Outputs:
//           L - with the enclosures from substeps for the refused members; L.failed stays 1 where
//             there is no k <= 16 or a part is refused
//
// See also: priv_batch_step, priv_batch_series, priv_verify_substeps
//
// References: none (the composition from substeps is not from a paper)

// Authors:       Claude Opus 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the substeps of the sound steps for a batch
// CORA.cpp: coracpp/linearSys/reach_standard_sound
// CORALean: ContDynamics/LinearSys/Operations/VerifyZonoLevelSubstepsFloat.lean
// CORALean: ContDynamics/LinearSys/Operations/SubstepNodesFloat.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "dynamics/linear_sys/private/priv_batch_step.h"

namespace cora::dynamics {

/// LinearSys.verifyZonoLevelSubstepsFloat for the refused members.
void priv_batch_substeps(const Tensor &A, const Tensor &u, double dt, const Tensor &usable,
                         BatchLevel &L);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
