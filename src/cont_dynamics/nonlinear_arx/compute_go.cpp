// compute_go - the linearized GO model of a nonlinear ARX model, as CORA's computeGO
//
// Along the nominal run from y0 under u, f is linearized at every step k >= p: the window moves by
// W_k = A~_k W_(k-1) + sum_i B~_ki u(k-p+i) + F~ l(k), A~_k = [shift; df/dW], B~_k = [0; df/du],
// F~ = [0; I], l(k) the linearization error. The coefficients of the first window, of the inputs
// and of the errors follow by the same recursion (CORA writes them as products of the A~), and the
// outputs read the last block: C_k, D_kj, E_kj; for k < p, C_k selects y(k).
//
// Syntax:
//           G = sys.compute_go(K, y0, u);
//
// Inputs:
//           steps - K, y0 - the first p outputs (p, q), u - the inputs (K, m)
//
// Outputs:
//           G - A, B, C, D as LinearARX::compute_go, F (K, K, p q, q), E (K, K, q, q), y (1, K, q)
//
// See also: reach
//
// References:
//    [1] L. Luetzow, M. Althoff. "Reachset-conformant system identification", IEEE TAC 71(5),
//        2026.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@nonlinearARX/computeGO.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_arx/private/priv.h"
#include "cora/cont_dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/global/error.h"

#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinearARX::compute_go are wrong.
void aux_check_inputs(int64_t K, int64_t p) {
    if (!(K >= p))
        CORA_FAIL(Error::wrong_value,
                  "compute_go: needs at least the " + std::to_string(p) + " given time points");
}

/// Raises if the inputs of NonlinearARX::compute_go are wrong.
void aux_check_late(const Tensor &Y0) {
    if (!(Y0.shape()[0] == 1))
        CORA_FAIL(Error::dimension_mismatch, std::string("compute_go: one run: y0 must be (p, q)"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

GOModel NonlinearARX::compute_go(int64_t steps, const Tensor &y0,
                                 const std::optional<Tensor> &u) const {
    // check inputs
    InputChecks checks;

    const int64_t p = p_, q = output_dim(), m = m_, K = steps, n = p * q;

    if (checks.on()) aux_check_inputs(K, p);

    const Tensor Y0 = priv_arx_initial(y0, p, q);

    if (checks.on()) aux_check_late(Y0);

    const std::optional<Tensor> U =
        m > 0 ? std::optional<Tensor>(priv_arx_inputs(u, Y0, 1, K, m, false)) : std::nullopt;
    const Tensor I = Y0.eye_like(n);

    // The Recursion along the Run -------------------------------------------------------------

    // the shift of the window and the selectors of its last block
    const Tensor shift = I.slice(0, q, n);
    const Tensor last = I.slice(0, n - q, n);
    const Tensor Fsel = last.matrix_transpose(); // (n, q)
    Tensor window = Y0.reshape(Shape{n});
    Tensor Acoef = I;
    Tensor Bcoef = m > 0 ? I.zeros_like(Shape{K, n, m}) : Tensor();
    Tensor Fcoef = I.zeros_like(Shape{K, n, q});
    std::vector<Tensor> ys, As, Bs, Fs, Cs, Ds, Es;
    for (int64_t k = 0; k < K; ++k) {
        if (k < p) {
            ys.push_back(Y0.slice(1, k, k + 1).reshape(Shape{q}));
            Cs.push_back(I.slice(0, k * q, (k + 1) * q));
            if (m > 0) Ds.push_back(I.zeros_like(Shape{K, q, m}));
            Es.push_back(I.zeros_like(Shape{K, q, q}));
            As.push_back(k + 1 < p ? I.zeros_like() : I);
            if (m > 0) Bs.push_back(I.zeros_like(Shape{K, n, m}));
            Fs.push_back(I.zeros_like(Shape{K, n, q}));
            continue;
        }
        // the linearization at the nominal window and inputs
        std::optional<Tensor> us;
        if (U) us = priv_arx_window(*U, k, p).reshape(Shape{(p + 1) * m});
        const Tensor y = f_.dynamics(window, us);
        const Jacobians J = f_.jacobian(window, us);
        const Tensor At = Tensor::concat({shift, J.A}, 0);
        Acoef = At.matmul(Acoef);
        if (m > 0) {
            // the blocks of u(k-p) .. u(k) at the input times j, zero elsewhere
            const Tensor Bt = Tensor::concat({I.zeros_like(Shape{n - q, (p + 1) * m}), J.B}, 0)
                                  .reshape(Shape{n, p + 1, m})
                                  .permute_dims({1, 0, 2});
            const Tensor pad = Tensor::concat({Bt, Bt.zeros_like(Shape{1, n, m})}, 0);
            std::vector<int64_t> idx;
            for (int64_t j = 0; j < K; ++j) {
                const int64_t i = j - (k - p);
                idx.push_back(i >= 0 && i <= p ? i : p + 1);
            }
            Bcoef = At.matmul(Bcoef) + pad.take(idx, 0);
        }
        // the error l(k) enters the last block of the window
        std::vector<Tensor> fsel;
        fsel.reserve(std::size_t(K));
        for (int64_t j = 0; j < K; ++j) fsel.push_back(j == k ? Fsel : Fsel.zeros_like());
        Fcoef = At.matmul(Fcoef) + Tensor::stack(fsel, 0);
        // the next window, and the coefficients of the window and of the output
        ys.push_back(y);
        window = Tensor::concat({window.slice(0, q, n), y}, 0);
        // the window's coefficients, and the output's (its last block)
        As.push_back(Acoef);
        Fs.push_back(Fcoef);
        Cs.push_back(last.matmul(Acoef));
        Es.push_back(last.matmul(Fcoef));
        if (m > 0) {
            Bs.push_back(Bcoef);
            Ds.push_back(last.matmul(Bcoef));
        }
    }

    // The GO Model ----------------------------------------------------------------------------

    // the coefficients of every time point stacked
    GOModel G;
    G.A = Tensor::stack(As, 0);
    G.C = Tensor::stack(Cs, 0);
    G.F = Tensor::stack(Fs, 0);
    G.E = Tensor::stack(Es, 0);
    if (m > 0) {
        G.B = Tensor::stack(Bs, 0);
        G.D = Tensor::stack(Ds, 0);
    }
    G.y = Tensor::stack(ys, 0).expand_dims(0);
    return G;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
