// priv_search - the order search of the Saad and Wang tests
//
// The order k of the subspace of v grows by `step` from `first` (at most n) until the estimate of
// the error of |v| V e^{H t} e_1 at the final time is at most the tolerance, or the order is n or
// the iteration breaks down happily (h(k+1, k) <= eps: the subspace is invariant, the estimate 0).
// The estimate is a function of the Hessenberg matrix and h(k+1, k) of the order, given by the
// test.
//
// Syntax:
//           KrylovBasis B = priv_search(sys, v, first, step, tol, estimate, like);
//
// Inputs:
//           sys - the system (the products with A)
//           v - the start vector (n)
//           first - the first order tried
//           step - how much the order grows per try
//           tol - the tolerance of the estimate
//           estimate - |v| times the error estimate from H (k, k, row-major), h(k+1, k) and the
//             products with A
//           like - a tensor (...) with the backend, device and dtype of the result
//
// Outputs:
//           B - the subspace of the order found, its error estimate and whether it is within tol
//
// See also: saad.cpp, wang.cpp

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: global/functions/helper/dynamics/contDynamics/linearSys/arnoldi.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/krylov_subspace.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_krylov.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

namespace cora::dynamics::krylov_subspace {

/// The estimate of the error of the subspace: |v|, H (k, k) row-major, h(k+1, k), k and the matrix.
using Estimate =
    std::function<double(double, const std::vector<double> &, double, int64_t, const HostMatVec &)>;

/// The subspace of v by the order search with the estimate (see the file).
KrylovBasis priv_search(const HostMatVec &A, const std::vector<double> &v, int64_t first,
                        int64_t step, double tol, const Estimate &estimate, const Tensor &like);

/// Raises Error::wrong_value if the options are not valid.
void priv_check_options(const Options &o);

/// The center and the generators of a zonotope as host vectors, none for a zero vector.
std::vector<std::optional<std::vector<double>>> priv_vectors(const sets::Zonotope &Z, int64_t n);

/// The values of a vector tensor on the host, and a check that it is one vector of the system.
std::vector<double> priv_host_vector(const Tensor &v, int64_t n);

} // namespace cora::dynamics::krylov_subspace

// ---------------------------------------  END OF CODE  ---------------------------------------- //
