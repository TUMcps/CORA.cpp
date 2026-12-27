// priv_linear_terms - the terms beside A of a linear system, which both of its classes share
//
//           A x + B u + c + E w,   y = C x + D u + k + F v
//
// Every term is optional. An offset is held as a vector, whatever form it is given in, and the
// sizes are checked once, by the constructors of LinearSys and LinearSysDT.
//
// Syntax:
//           v = priv_offset(v);
//           priv_check_linear_terms(n, terms);
//           bool zero = priv_zero_term(M);
//
// Inputs:
//           v - an offset, (n) or (n, 1); none: zero
//           n - the number of states
//           terms - the matrices and offsets of the system
//           M - one of them
//
// Outputs:
//           v - the offset (n)
//           zero - whether the term is absent or zero
//
// See also: cora/dynamics/linear_sys/linear_sys.h, cora/dynamics/linear_sys_dt/linear_sys_dt.h

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the checks that linearSys.m and linearSysDT.m each write out

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <optional>

namespace cora::dynamics {

/// The terms of x' = A x + B u + c + E w, y = C x + D u + k + F v beside A.
struct LinearTerms {
    const std::optional<Tensor> &B; ///< the input matrix (n, m)
    const std::optional<Tensor> &c; ///< the offset of the state (n)
    const std::optional<Tensor> &C; ///< the output matrix (p, n); none: the identity
    const std::optional<Tensor> &D; ///< the feedthrough matrix (p, m)
    const std::optional<Tensor> &k; ///< the offset of the output (p)
    const std::optional<Tensor> &E; ///< the disturbance matrix (n, r)
    const std::optional<Tensor> &F; ///< the noise matrix (p, s)
};

/// An offset as a vector: (n) or (n, 1) become (n).
std::optional<Tensor> priv_offset(std::optional<Tensor> v);

/// Raises Error::wrong_input_in_constructor if a term does not fit the n states.
void priv_check_linear_terms(int64_t n, const LinearTerms &terms);

/// The matrix [A B c E] of the state equation, the terms that are there side by side.
Tensor priv_state_matrix(const Tensor &A, const LinearTerms &terms);

/// The terms A, B, c and E of a matrix with the columns of [A B c E]; c is a column (n, 1).
struct StateTerms {
    Tensor A;                ///< the first n columns
    std::optional<Tensor> B; ///< the input matrix; none without one in the terms
    std::optional<Tensor> c; ///< the offset; none without one in the terms
    std::optional<Tensor> E; ///< the disturbance matrix; none without one in the terms
};

/// Splits the columns of S as priv_state_matrix joins them for these terms.
StateTerms priv_split_state_matrix(const Tensor &S, const LinearTerms &terms);

/// Whether a term is absent or zero, so that the system is the one without it.
bool priv_zero_term(const std::optional<Tensor> &M);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
