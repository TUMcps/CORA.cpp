// compute_go - the GO model of a linear ARX model, as CORA's linearARX.computeGO
//
// The output at time point k as a linear function of the first p outputs and of the inputs:
// y(k) = C_k [y(0); ..; y(p-1)] + sum_j D_kj u(j). For k < p, C_k selects y(k) and D_kj = 0; then
// the model's recursion runs on the coefficients themselves, C_k = sum_i A_i C_{k-i} and
// D_k = sum_i A_i D_{k-i} + B_{k-j} (all j at once), which is CORA's sum of powers of the
// companion matrix, written without the powers. A_k and B_k stack the coefficients of the window
// of the last p outputs. Given the first outputs and the inputs, the nominal outputs (simulate).
//
// Syntax:
//           G = sys.compute_go(steps);
//           G = sys.compute_go(steps, y0);
//           G = sys.compute_go(steps, y0, u);
//
// Inputs:
//           steps - the number K of time points, y0 (M, p, q), u (M, K, m)
//           y0 - a tensor; optional
//
// Outputs:
//           G - A (K, p q, p q), B (K, K, p q, m), C (K, q, p q), D (K, K, q, m), y (M, K, q)
//
// See also: reach, simulate
//
// References:
//    [1] L. Luetzow, M. Althoff. "Reachability analysis of ARMAX models", CDC 2023,
//        pp. 7027-7034.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@linearARX/computeGO.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/conformance.h"
#include "cora/cont_dynamics/linear_arx/linear_arx.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The steps ---------------------------------------------------------------------------------------

/// The coefficients C and D of the outputs of every time point: the recursion of the model on the
/// coefficients, all inputs j at once.
GOModel aux_output_coefficients(const Tensor &A_bar, const Tensor &B_bar, int64_t K, int64_t p,
                                int64_t q, int64_t m) {
    // B_0 .. B_p and a zero for the lags without a matrix
    const Tensor Bpad = Tensor::concat({B_bar, B_bar.zeros_like(Shape{1, q, m})}, 0);
    const Tensor eye = A_bar.eye_like(p * q);
    std::vector<Tensor> C, D;
    for (int64_t k = 0; k < K; ++k) {
        if (k < p) {
            C.push_back(eye.slice(0, k * q, (k + 1) * q));
            D.push_back(A_bar.zeros_like(Shape{K, q, m}));
            continue;
        }
        // the recursion of the model on the coefficients, all inputs j at once
        std::vector<int64_t> lag;
        lag.reserve(std::size_t(K));
        for (int64_t j = 0; j < K; ++j) {
            lag.push_back(k - j >= 0 && k - j <= p ? k - j : p + 1);
        }
        Tensor Ck = A_bar.slice(0, 0, 1).squeeze(0).matmul(C[std::size_t(k - 1)]);
        Tensor Dk =
            Bpad.take(lag, 0) + A_bar.slice(0, 0, 1).squeeze(0).matmul(D[std::size_t(k - 1)]);
        for (int64_t i = 2; i <= p; ++i) {
            const Tensor Ai = A_bar.slice(0, i - 1, i).squeeze(0);
            Ck = Ck + Ai.matmul(C[std::size_t(k - i)]);
            Dk = Dk + Ai.matmul(D[std::size_t(k - i)]);
        }
        C.push_back(Ck);
        D.push_back(Dk);
    }
    GOModel G;
    G.C = Tensor::stack(C, 0);
    G.D = Tensor::stack(D, 0);
    return G;
}

/// The window of the last p outputs, from time point p - 1 on: the matrices A and B of the model.
void aux_window(GOModel &G, const Tensor &A_bar, int64_t K, int64_t p, int64_t q, int64_t m) {
    const Tensor eye = A_bar.eye_like(p * q);
    std::vector<Tensor> A, B;
    for (int64_t k = 0; k < K; ++k) {
        if (k + 1 < p) {
            A.push_back(eye.zeros_like());
            B.push_back(A_bar.zeros_like(Shape{K, p * q, m}));
            continue;
        }
        A.push_back(G.C.slice(0, k + 1 - p, k + 1).reshape(Shape{p * q, p * q}));
        B.push_back(
            G.D.slice(0, k + 1 - p, k + 1).permute_dims({1, 0, 2, 3}).reshape(Shape{K, p * q, m}));
    }
    G.A = Tensor::stack(A, 0);
    G.B = Tensor::stack(B, 0);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearARX::compute_go are wrong.
void aux_check_inputs(int64_t K, int64_t p) {
    if (!(K >= p)) {
        CORA_FAIL(Error::wrong_value,
                  "compute_go: needs at least the " + std::to_string(p) + " given time points");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

GOModel LinearARX::compute_go(int64_t steps, const std::optional<Tensor> &y0,
                              const std::optional<Tensor> &u) const {
    // check inputs
    InputChecks checks;

    if (checks.on()) {
        aux_check_inputs(steps, order());
    }

    // 1. the sizes: order, outputs, inputs, time points
    const int64_t p = order(), q = output_dim(), m = input_dim(), K = steps;

    // 2. the coefficients of the outputs
    GOModel G = aux_output_coefficients(A_bar_, B_bar_, K, p, q, m);
    // 3. and of the window of the last p outputs
    aux_window(G, A_bar_, K, p, q, m);

    // 4. without an initial output, no nominal trajectory
    if (!y0) {
        return G;
    }
    // 5. the nominal trajectory of the initial output
    const Trajectory run = simulate(*y0, double(K - 1) * time_step_, u);
    // 6. its outputs
    G.y = run.y()->squeeze(1);
    // 7. the model
    return G;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
