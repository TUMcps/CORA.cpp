// priv_expm_one_param_terms - the powers and the input terms of expm_one_param
//
// The theorem of the series states the enclosure and the remainder only; the powers (r M)^k and the
// terms of an input u(b) = c + b g in the same parameter are computed apart.
//
// Syntax:
//           std::vector<Zonotope> P = priv_expm_one_param_powers(A, T, r);
//           std::optional<Zonotope> u = priv_expm_one_param_input(T, r, u_trans);
//
// Inputs:
//           A - the matrix zonotope with one generator
//           T - T[k][i], the coefficient of b^i in (C + b G)^k, k = 0 to N
//           r - the step
//           u_trans - the input zonotope, or a null pointer
//
// Outputs:
//           P - the powers (r M)^k as matrix zonotopes, a generator per power of b
//           u - the zonotope of the input terms, or none
//
// See also: expm_one_param

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp: coracpp/matZonotope/expm_one_param_terms

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"

#include <optional>
#include <vector>

namespace cora::dynamics {

/// T[k][i] for k = 0 to N and i = 0 to k: the coefficient of b^i in (C + b G)^k
/// (CORALean's MatExp.oneParamPowers).
std::vector<std::vector<Tensor>> priv_expm_one_param_coefficients(const Tensor &C, const Tensor &G,
                                                                  int64_t N);

/// The powers (r M)^k as matrix zonotopes, a generator per power of b.
std::vector<sets::Zonotope> priv_expm_one_param_powers(const sets::Zonotope &A,
                                                       const std::vector<std::vector<Tensor>> &T,
                                                       double r);

/// The zonotope of sum_{k=1}^{N} r^k M(b)^(k-1) u(b) / k!, or none without an input.
std::optional<sets::Zonotope> priv_expm_one_param_input(const std::vector<std::vector<Tensor>> &T,
                                                        double r, const sets::Zonotope *u);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
