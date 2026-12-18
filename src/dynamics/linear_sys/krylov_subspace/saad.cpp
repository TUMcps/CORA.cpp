// saad - the Krylov subspace of a vector, or of a zonotope, by the error estimate of Saad
//
// The error of |v| V e^{H t} e_1 against e^{A t} v at the final time t_f is estimated, for the
// order k of the subspace, by |v| h(k+1, k) max_t |e_k' e^{H t} e_1| phi, the maximum over the time
// grid of the step 100 time_step (at most t_f), with e^{H tau} of a grid cell tau in [0, delta]
// enclosed by the Taylor series of order 3 of the interval matrix [0, H delta] [2], and
// phi = (e^{mu t_f} - 1) / (mu t_f) for the growth rate mu = lambda_max((A + A')/2) from above (1
// for mu <= 0). The order grows by krylov_step from max(1, first_order - 2 krylov_step) until the
// estimate is at most krylov_error; the set version carries the order found for one vector to the
// next. A vector of norm zero has no subspace. The arithmetic is in double precision. Raises
// Error::dimension_mismatch if v does not fit the system, Error::wrong_value if krylov_step < 1,
// krylov_error < 0, or time_step or t_final is not positive.
//
// Syntax:
//           KrylovBasis B = krylov_subspace::saad(sys, v, first_order, options);
//           KrylovSubspaces S = krylov_subspace::saad_set(sys, Z, options);
//
// Inputs:
//           sys - the system, whose A is only multiplied
//           v - the vector (n)
//           Z - the zonotope (n)
//           first_order - the order where the search starts (counting back two steps)
//           options - the time grid and the growth:
//             time_step - the step of the grid, positive
//             t_final - the final time, positive
//             krylov_error - the tolerance of the estimate; default: numerics::kKrylovError
//             krylov_step - how much the order grows per try, at least 1; default: 20
//
// Outputs:
//           B - the basis, Hessenberg matrix, |v|, order, estimate, and whether it is within the
//             tolerance
//           S - the subspaces of the center and of every generator
//
// See also: wang, exponential, alg::Krylov
//
// References:
//    [1] Y. Saad. "Analysis of some Krylov subspace approximations to the matrix exponential
//        operator", SIAM Journal on Numerical Analysis 29(1), 1992, pp. 209-228.
//    [2] M. Althoff, B. Krogh. "Avoiding geometric intersection operations in reachability
//        analysis of hybrid systems", HSCC 2012.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSys/private/priv_subspace_Krylov_Saad.m
// CORA: contDynamics/@linearSys/private/priv_subspace_Krylov_individual_Saad.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/krylov_subspace.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/krylov_subspace/private/priv_search.h"
#include "dynamics/linear_sys/private/priv_krylov.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics::krylov_subspace {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The estimate ------------------------------------------------------------------------------------

/// The matrix set of e^{H tau} over a cell: center, generators, remainder bounds (row-major).
struct MatrixSet {
    std::vector<double> c, G, lo, hi;
    int64_t gens = 0;
};

/// The magnitude of the entry (k, 1) of e^{tH} [P], the largest end of its interval.
double aux_entry_magnitude(const std::vector<double> &E, const MatrixSet &P, int64_t k) {
    // 1. the row k of e^{tH} times the first column of the center, generators and remainder
    double center = 0, lo = 0, hi = 0;
    std::vector<double> gen(size_t(P.gens), 0.0);
    for (int64_t j = 0; j < k; ++j) {
        const double e = E[size_t((k - 1) * k + j)];
        center += e * P.c[size_t(j * k)];
        for (int64_t g = 0; g < P.gens; ++g) {
            gen[size_t(g)] += e * P.G[size_t((g * k + j) * k)];
        }
        const double a = e * P.lo[size_t(j * k)], b = e * P.hi[size_t(j * k)];
        lo += std::min(a, b);
        hi += std::max(a, b);
    }
    // 2. the interval of the zonotope entry plus the remainder entry, its magnitude
    double radius = 0;
    for (const double g : gen) {
        radius += std::abs(g);
    }
    return std::max(std::abs(center - radius + lo), std::abs(center + radius + hi));
}

/// Whether every value is finite.
bool aux_finite(const std::vector<double> &x) {
    return std::all_of(x.begin(), x.end(), [](double v) { return std::isfinite(v); });
}

/// The estimate of Saad for the order k (see the file); infinite if the exponential overflows.
CORA_FROM_NUMBERS double aux_estimate(double nu, const std::vector<double> &H, double h_last,
                                      int64_t k, const HostMatVec &A, const Options &o) {
    // 1. the cell of the time grid and the number of cells
    const double delta = std::min(100 * o.time_step, o.t_final);
    const auto cells = int64_t(std::ceil(o.t_final / delta));
    // 2. the interval matrix [0, H delta] as the matrix zonotope of center and generator H delta/2
    const Tensor Hd = Tensor::from_data(H, Shape{k, k});
    const Tensor half = Hd * (0.5 * delta);
    const auto tau =
        mat_exp::expm_one_param(Zonotope::matrix(half, half.reshape(Shape{1, k, k})), 1.0, 3);
    // 3. the enclosure of e^{H tau} over the cell
    const MatrixSet P{tau.enclosure.center().data(), tau.enclosure.generators().data(),
                      tau.remainder.inf().data(), tau.remainder.sup().data(),
                      tau.enclosure.nr_generators()};
    if (!aux_finite(P.lo) || !aux_finite(P.hi)) {
        return std::numeric_limits<double>::infinity();
    }
    // 4. the largest magnitude over the grid
    double h_max = 0;
    for (int64_t i = 0; i < cells; ++i) {
        const std::vector<double> E = priv_krylov_expm(Hd * (double(i) * delta)).data();
        if (!aux_finite(E)) {
            return std::numeric_limits<double>::infinity();
        }
        h_max = std::max(h_max, aux_entry_magnitude(E, P, k));
    }
    // 5. the growth of the system over the horizon
    const double mu = A.quad_bound();
    const double phi = mu > 0 ? std::expm1(mu * o.t_final) / (mu * o.t_final) : 1.0;
    // 6. the estimate
    return nu * h_last * h_max * phi;
}


// The subspaces -----------------------------------------------------------------------------------

/// The subspace of v, searched from the order `first`.
KrylovBasis aux_subspace(const LinearSys &sys, const std::vector<double> &v, int64_t first,
                         const Options &o, const Tensor &like) {
    // 1. the order starts two steps back, the estimate is the one of Saad
    const int64_t start = std::max<int64_t>(first - 2 * o.krylov_step, 1);
    const Estimate estimate = [&](double nu, const std::vector<double> &H, double h_last, int64_t k,
                                  const HostMatVec &A) {
        return aux_estimate(nu, H, h_last, k, A, o);
    };
    // 2. the search
    return priv_search(priv_state_matvec(sys), v, start, o.krylov_step, o.krylov_error, estimate,
                       like);
}

/// The subspaces of the vectors (the center first), the order found for one starting the next.
KrylovSubspaces aux_subspaces(const LinearSys &sys,
                              const std::vector<std::optional<std::vector<double>>> &vectors,
                              const Options &o, const Tensor &like) {
    KrylovSubspaces out;
    int64_t order = 1;
    for (size_t j = 0; j < vectors.size(); ++j) {
        std::optional<KrylovBasis> basis;
        if (vectors[j]) {
            basis = aux_subspace(sys, *vectors[j], order, o, like);
            order = basis->order;
        }
        if (j == 0) {
            out.center = std::move(basis);
        } else {
            out.generators.push_back(std::move(basis));
        }
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

KrylovBasis saad(const LinearSys &sys, const Tensor &v, int64_t first_order,
                 const Options &options) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_options(options);
    }

    // 1. the vector on the host
    const std::vector<double> host = priv_host_vector(v, sys.dim());
    // 2. its subspace
    return aux_subspace(sys, host, first_order, options, v);
}

KrylovSubspaces saad_set(const LinearSys &sys, const Zonotope &Z, const Options &options) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_options(options);
    }

    // 1. the center and generators as vectors
    const auto vectors = priv_vectors(Z, sys.dim());
    // 2. the subspace of each nonzero vector, the order found starting the next
    return aux_subspaces(sys, vectors, options, Z.center());
}

} // namespace cora::dynamics::krylov_subspace

// ---------------------------------------  END OF CODE  ---------------------------------------- //
