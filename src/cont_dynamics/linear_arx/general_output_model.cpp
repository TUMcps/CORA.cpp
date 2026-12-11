// general_output_model - the general output (GO) model of a linear ARX model
//
//           y(k) = C_k [y(0); ..; y(p-1)] + sum_j D_kj u(j)
//
// For k < p, C_k selects y(k) and D_kj = 0. For k >= p the recursion of the model runs on the
// coefficients themselves, C_k = sum_i A_i C_(k-i) and D_k = sum_i A_i D_(k-i) + B_(k-j) for all j
// at once. A_k and B_k are the same for the window of the last p outputs. Given the first outputs
// y0 and the inputs u, the nominal outputs are simulated. Raises Error::wrong_value if steps < p.
//
// Syntax:
//           GeneralOutputModel G = sys.general_output_model(steps);
//           GeneralOutputModel G = sys.general_output_model(steps, y0);
//           GeneralOutputModel G = sys.general_output_model(steps, y0, u);
//
// Inputs:
//           sys - a linear ARX model of order p
//           steps - the number K of time points, at least p
//           y0 - the first p outputs of M runs (M, p, q); optional, default: none, no nominal run
//           u - the inputs (M, K, m); optional, default: none
//
// Outputs:
//           G.A - the map of the window of the last p outputs (K, p q, p q)
//           G.B - the map of the inputs to that window (K, K, p q, m)
//           G.C - the map of the first p outputs to the outputs (K, q, p q)
//           G.D - the map of the inputs to the outputs (K, K, q, m)
//           G.y - with y0, the nominal outputs of the runs (M, K, q)
//
// See also: reach, simulate
//
// References:
//    [1] L. Luetzow, M. Althoff. "Reachability analysis of ARMAX models", CDC 2023,
//        pp. 7027-7034.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   08-December-2026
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
GeneralOutputModel aux_output_coefficients(const Tensor &A_bar, const Tensor &B_bar, int64_t K,
                                           int64_t p, int64_t q, int64_t m) {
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
    GeneralOutputModel G;
    G.C = Tensor::stack(C, 0);
    G.D = Tensor::stack(D, 0);
    return G;
}

/// The window of the last p outputs, from time point p - 1 on: the matrices A and B of the model.
void aux_window(GeneralOutputModel &G, const Tensor &A_bar, int64_t K, int64_t p, int64_t q,
                int64_t m) {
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

/// Raises if the inputs of LinearARX::general_output_model are wrong.
void aux_check_inputs(int64_t K, int64_t p) {
    if (!(K >= p)) {
        CORA_FAIL(Error::wrong_value, "general_output_model: needs at least the " +
                                          std::to_string(p) + " given time points");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

GeneralOutputModel LinearARX::general_output_model(int64_t steps, const std::optional<Tensor> &y0,
                                                   const std::optional<Tensor> &u) const {
    // check inputs
    InputChecks checks;

    if (checks.on()) {
        aux_check_inputs(steps, order());
    }

    // 1. the sizes: order, outputs, inputs, time points
    const int64_t p = order(), q = output_dim(), m = input_dim(), K = steps;

    // 2. the coefficients of the outputs
    GeneralOutputModel G = aux_output_coefficients(A_bar_, B_bar_, K, p, q, m);
    // 3. and of the window of the last p outputs
    aux_window(G, A_bar_, K, p, q, m);

    // 4. the nominal outputs, if the first outputs are given
    if (y0) {
        const Trajectory run = simulate(*y0, double(K - 1) * time_step(), u);
        G.y = run.y()->squeeze(1);
    }

    // 5. the general output model
    return G;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
