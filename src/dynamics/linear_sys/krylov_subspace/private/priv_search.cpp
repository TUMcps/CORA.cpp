// priv_search - the order search of the Saad and Wang tests
//
// The order k of the subspace of v grows by `step` from `first` (at most n) until the estimate of
// the error of |v| V e^{H t} e_1 at the final time is at most the tolerance, or the order is n or
// the iteration breaks down happily (h(k+1, k) <= eps: the subspace is invariant).
//
// Syntax:
//           KrylovBasis B = priv_search(A, v, first, step, tol, estimate, like);
//
// Inputs:
//           A - the products with the matrix
//           v - the start vector (n)
//           first - the first order tried
//           step - how much the order grows per try
//           tol - the tolerance of the estimate
//           estimate - the estimate of the error of an order from |v|, H, h(k+1, k) and A
//           like - a tensor (...) with the backend, device and dtype of the result
//
// Outputs:
//           B - the subspace of the order found, its error estimate and whether it is within tol
//
// See also: priv_search.h, saad.cpp, wang.cpp
//
// References: none (the method is Arnoldi's iteration with an order search)

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: global/functions/helper/dynamics/contDynamics/linearSys/arnoldi.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/krylov_subspace/private/priv_search.h"

#include "cora/dynamics/linear_sys/krylov_subspace.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_krylov.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics::krylov_subspace {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The search --------------------------------------------------------------------------------------

/// The iteration and the order found by the search.
struct Found {
    ArnoldiFloat state;
    int64_t order = 0;
    double bound = 0;
    bool ok = false;
};

/// The orders k, k + step, ... until the estimate is within the tolerance, the iteration breaks
/// down happily, or the order is n.
Found aux_search(const HostMatVec &A, const std::vector<double> &v, int64_t first, int64_t step,
                 double tol, const Estimate &estimate) {
    Found out{priv_arnoldi_start(v), std::min<int64_t>(std::max<int64_t>(first, 1), A.n), 0, false};
    while (true) {
        // 1. the iteration extended to the order, the Hessenberg matrix and its last entry
        priv_arnoldi_extend(out.state, A, out.order, machine_eps());
        const std::vector<double> H = priv_krylov_basis(out.state, A.n, out.order).second;
        const double h_last = out.state.H[size_t(out.order - 1)][size_t(out.order)];
        // 2. a happy breakdown is exact, else the estimate of the order
        const bool breakdown = h_last <= machine_eps();
        out.bound = breakdown ? 0.0 : estimate(out.state.nu, H, h_last, out.order, A);
        out.ok = (std::isfinite(out.bound) && out.bound <= tol) || breakdown;
        // 3. the search ends, or the order grows
        if (out.ok || out.order >= A.n) {
            return out;
        }
        out.order = std::min<int64_t>(out.order + std::max<int64_t>(step, 1), A.n);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //


KrylovBasis priv_search(const HostMatVec &A, const std::vector<double> &v, int64_t first,
                        int64_t step, double tol, const Estimate &estimate, const Tensor &like) {
    // 1. the order search from the first order
    const Found found = aux_search(A, v, first, step, tol, estimate);
    // 2. the basis and Hessenberg matrix of the order found
    const auto [V, H] = priv_krylov_basis(found.state, A.n, found.order);
    // 3. the subspace
    return {Tensor::like(like, V, {A.n, found.order}),
            Tensor::like(like, H, {found.order, found.order}),
            found.state.nu,
            found.order,
            found.bound,
            found.ok};
}

void priv_check_options(const Options &o) {
    // 1. a positive time step and horizon
    if (!(o.time_step > 0 && std::isfinite(o.time_step)) ||
        !(o.t_final > 0 && std::isfinite(o.t_final))) {
        CORA_FAIL(Error::wrong_value, "time_step and t_final must be positive and finite");
    }
    // 2. a nonnegative tolerance and a positive growth
    if (!(o.krylov_error >= 0) || !(o.krylov_step >= 1)) {
        CORA_FAIL(Error::wrong_value, "krylov_error must be >= 0 and krylov_step >= 1");
    }
}

std::vector<std::optional<std::vector<double>>> priv_vectors(const Zonotope &Z, int64_t n) {
    // 1. the center and the generators on the host
    const std::vector<double> c = priv_host_vector(Z.center(), n), G = Z.generators().data();
    std::vector<std::optional<std::vector<double>>> out;
    // 2. the center (j = -1), then the generators; a zero vector is none
    for (int64_t j = -1; j < Z.nr_generators(); ++j) {
        std::vector<double> v(static_cast<size_t>(n));
        for (int64_t r = 0; r < n; ++r) {
            v[size_t(r)] = j < 0 ? c[size_t(r)] : G[size_t(j * n + r)];
        }
        const bool zero = std::all_of(v.begin(), v.end(), [](double x) { return x == 0.0; });
        out.emplace_back(zero ? std::nullopt : std::optional<std::vector<double>>(std::move(v)));
    }
    // 3. the vectors
    return out;
}

std::vector<double> priv_host_vector(const Tensor &v, int64_t n) {
    // 1. one vector of the dimension of the system
    if (!(v.shape() == Shape{n})) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the start vector must have the shape (" + std::to_string(n) + ")");
    }
    // 2. its values
    return v.data();
}

} // namespace cora::dynamics::krylov_subspace

// ---------------------------------------  END OF CODE  ---------------------------------------- //
