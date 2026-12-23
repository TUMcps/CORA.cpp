// priv_error_radius_float - the radius of the solution of the abstraction error
//
// The error V enters x' = A x + v, v in V, from 0: the boxes [A^i dt^(i+1) / (i+1)!] of the orders
// 0 to eta applied to V and added in turn, then the remainder [-dt E, dt E] applied to V, E the
// bound of the tail of the series of e^{A dt} by its norm (no static input). The remainder is not
// evaluated with expm, which no enclosure bounds. lin-adaptive reads only the radius of this set
// (its tuning), so only the generators are formed, and the box generators that are 0 are left
// out of the sums (adding 0 leaves a sum as it is): the sum of |G| of each row from the last
// entry.
//
// Syntax:
//           Vec r = priv_error_radius_float(A, dt, eta, V);
//
// Inputs:
//           A - the matrix (n, n)
//           dt - the step size
//           eta - the order
//           V - the error set
//
// Outputs:
//           r - the sum of the absolute generators of the solution, per coordinate
//
// See also: priv_lin_reach_adaptive_pass.cpp, PolySeries::input_solution
//
// References: none (a tail bound of the exponential series)

// Authors:       Claude Opus 5.5
// Written:       16-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@nonlinearSys/linReach_adaptive.m
// CORALean: ContDynamics/NonlinearSys/Operations/LinReachAdaptivePassFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_float_scalars.h"
#include "dynamics/nonlinear_sys/private/priv_adaptive.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The generators of the images of V by interval matrices, by rows: those of the midpoint matrix
/// applied to V, then the box of the residual (the other box generators of a row are 0).
struct Images {
    std::size_t n, h;
    Vec G, reach;
    std::vector<Vec> rows;

    /// What a coordinate of V reaches: |c_j| + the row sum of |G|.
    Images(std::size_t n_, const Zonotope &V)
        : n(n_), h(std::size_t(V.nr_generators())), G(V.generators().data()), reach(n_), rows(n_) {
        const Vec c = V.center().data();
        for (std::size_t j = 0; j < n; ++j) {
            double sum = 0;
            for (std::size_t l = h; l-- > 0;) {
                sum = std::abs(G[l * n + j]) + sum;
            }
            reach[j] = std::abs(c[j]) + sum;
        }
    }

    /// The generators of [lo, hi] V: those of mid V, then the residual's box.
    void add(const Vec &lo, const Vec &hi) {
        Vec C(n * n), R(n * n);
        for (std::size_t e = 0; e < n * n; ++e) {
            C[e] = (lo[e] + hi[e]) * 0.5;
            R[e] = std::max(std::abs(lo[e] - C[e]), std::abs(hi[e] - C[e]));
        }
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t l = 0; l < h; ++l) {
                double dot = 0;
                for (std::size_t k = n; k-- > 0;) {
                    dot = priv_float_mul(C[i * n + k], G[l * n + k]) + dot;
                }
                rows[i].push_back(std::abs(dot));
            }
            double box = 0;
            for (std::size_t k = n; k-- > 0;) {
                box = priv_float_mul(R[i * n + k], reach[k]) + box;
            }
            rows[i].push_back(box);
        }
    }
};

/// The orders 0 to eta, the powers of A by left multiplication.
void aux_add_orders(Images &img, const Vec &a, double dt, int eta) {
    const std::size_t n = img.n;
    Vec power = priv_float_dense_identity(n);
    for (int i = 0; i <= eta; ++i) {
        if (i > 0) {
            power = priv_float_dense_matmul(a, power, n);
        }
        const auto [lo, hi] = priv_float_taylor_coeff(dt, i + 1);
        const auto [inf, sup] = priv_float_dense_box_scale(lo, hi, power);
        img.add(inf, sup);
    }
}

/// The sums of the rows, from the last entry.
Vec aux_row_sums(const std::vector<Vec> &rows) {
    Vec radius(rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i) {
        radius[i] = priv_sum_up(rows[i]);
    }
    return radius;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Vec priv_error_radius_float(const Tensor &A, double dt, int eta, const Zonotope &V) {
    // 1. the number of states, and the matrix on the host
    const auto n = static_cast<std::size_t>(A.size(-1));
    const Vec a = A.data();
    // 2. the images of V, what a coordinate reaches
    Images img(n, V);
    // 3. the orders 0 to eta, the powers of A by left multiplication
    aux_add_orders(img, a, dt, eta);
    // 4. the remainder of the series by the norm of A dt
    const double E =
        priv_float_remainder_bound(priv_float_dense_norm(priv_float_dense_scale(dt, a), n), eta);
    // 5. its box [-dt E, dt E] applied to V
    img.add(Vec(n * n, -(dt * E)), Vec(n * n, dt * E));
    // 6. the sums of the rows, from the last entry
    return aux_row_sums(img.rows);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
