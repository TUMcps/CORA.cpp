// priv - the matrices of a linear matrix inequality: rows, blocks and more variables
//
// An inequality A_0 + sum beta_j A_j >= 0 is the tensor (m + 1, k, k) of its matrices.
//
// Syntax:
//           Tensor A = priv_rows(b, R);
//           Tensor A = priv_equalities(b, R);
//           Tensor A = priv_blocks({A1, A2});
//           Tensor A = priv_with_variables(A1, before, after);
//           priv_refuse(operation);
//
// Inputs:
//           b - the right-hand sides (r)
//           R - the coefficients (r, m)
//           A1 - the matrices of an inequality in m variables
//           A2 - those of another one in the same variables
//           before - the number of new variables before those of A1
//           after - the number of new variables after them
//           operation - the name of an operation that needs a semidefinite program
//
// Outputs:
//           A - the matrices: of R beta <= b, of R beta = b, of both inequalities, and of A1 in the
//             larger space
//
// See also: cora/sets/spectra_shadow/spectra_shadow.h

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/private/priv_getCoeffMatrices.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

/// The matrices of R beta <= b: diagonal, one entry per row; [1] without a row.
Tensor priv_rows(const Tensor &b, const Tensor &R);

/// The matrices of R beta = b: b - R beta >= 0 and then its negation.
Tensor priv_equalities(const Tensor &b, const Tensor &R);

/// The block diagonal matrices of several inequalities in the same variables.
Tensor priv_blocks(const std::vector<Tensor> &parts);

/// The matrices with zero matrices for `before` variables before and `after` variables after.
Tensor priv_with_variables(const Tensor &A, int64_t before, int64_t after);

/// Raises Error::not_supported: the operation of that name needs a semidefinite program.
[[noreturn]] void priv_refuse(const std::string &operation);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
