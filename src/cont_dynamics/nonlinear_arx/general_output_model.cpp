// general_output_model - the general output (GO) model of a nonlinear ARX model
//
// Along the nominal run from y0 under u, f is linearized at every step k >= p: the window W moves
// by W_k = A~_k W_(k-1) + sum_i B~_ki u(k-p+i) + F~ l(k), with A~_k = [shift; df/dW], B~_k = [0;
// df/du], F~ = [0; I] and l(k) the linearization error. The coefficients of the first window, of
// the inputs and of the errors follow by the same recursion (written as products of the A~), and
// the outputs read the last block: C_k, D_kj, E_kj; for k < p, C_k selects y(k).
//
// Syntax:
//           G = sys.general_output_model(steps, y0, u);
//
// Inputs:
//           sys - a nonlinear ARX model of order p with q outputs and m inputs
//           steps - the number K of time points
//           y0 - the first p outputs (p, q)
//           u - the inputs (K, m); none for a model without inputs
//
// Outputs:
//           G.A - the map of the window of the last p outputs, as LinearARX (K, p q, p q)
//           G.B - the map of the inputs to that window (K, K, p q, m)
//           G.C - the map of the first p outputs to the outputs (K, q, p q)
//           G.D - the map of the inputs to the outputs (K, K, q, m)
//           G.F - the map of the linearization errors to the window (K, K, p q, q)
//           G.E - the map of the linearization errors to the outputs (K, K, q, q)
//           G.y - the nominal outputs (1, K, q)
//
// See also: reach, conform
//
// References:
//    [1] L. Luetzow, M. Althoff. "Reachset-conformant system identification", IEEE TAC 71(5),
//        2026.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@nonlinearARX/computeGO.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_arx/private/priv.h"
#include "cora/cont_dynamics/conformance.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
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
// The recursion along the run --------------------------------------------------------------------

/// The sizes of a run: the order p, the outputs q, the inputs m, the time points K, the window n.
struct Sizes {
    int64_t p, q, m, K, n;
};

/// The run so far: the constants of the window, the window with the coefficients that carry through
/// the recursion, and the coefficients of every time point.
struct Run {
    Tensor I, shift, last, Fsel;
    Tensor window, Acoef, Bcoef, Fcoef;
    std::vector<Tensor> ys, As, Bs, Fs, Cs, Ds, Es;
};

/// The start of the recursion: the shift of the window and the selectors of its last block.
Run aux_start(const Tensor &Y0, const Sizes &s) {
    Run r;
    r.I = Y0.eye_like(s.n);
    r.shift = r.I.slice(0, s.q, s.n);
    r.last = r.I.slice(0, s.n - s.q, s.n);
    r.Fsel = r.last.matrix_transpose(); // (n, q)
    r.window = Y0.reshape(Shape{s.n});
    r.Acoef = r.I;
    r.Bcoef = s.m > 0 ? r.I.zeros_like(Shape{s.K, s.n, s.m}) : Tensor();
    r.Fcoef = r.I.zeros_like(Shape{s.K, s.n, s.q});
    return r;
}

/// A time point of the given initial output: the output is given, the coefficients are 0 or 1.
void aux_given_point(Run &r, const Tensor &Y0, int64_t k, const Sizes &s) {
    const Tensor &I = r.I;
    r.ys.push_back(Y0.slice(1, k, k + 1).reshape(Shape{s.q}));
    r.Cs.push_back(I.slice(0, k * s.q, (k + 1) * s.q));
    if (s.m > 0) {
        r.Ds.push_back(I.zeros_like(Shape{s.K, s.q, s.m}));
    }
    r.Es.push_back(I.zeros_like(Shape{s.K, s.q, s.q}));
    r.As.push_back(k + 1 < s.p ? I.zeros_like() : I);
    if (s.m > 0) {
        r.Bs.push_back(I.zeros_like(Shape{s.K, s.n, s.m}));
    }
    r.Fs.push_back(I.zeros_like(Shape{s.K, s.n, s.q}));
}

/// The coefficient of the inputs after the step: the blocks of u(k-p) .. u(k) at the input times j,
/// zero elsewhere, enter through the Jacobian.
Tensor aux_input_coefficient(const Run &r, const Tensor &At, const Tensor &JB, int64_t k,
                             const Sizes &s) {
    const Tensor Bt = Tensor::concat({r.I.zeros_like(Shape{s.n - s.q, (s.p + 1) * s.m}), JB}, 0)
                          .reshape(Shape{s.n, s.p + 1, s.m})
                          .permute_dims({1, 0, 2});
    const Tensor pad = Tensor::concat({Bt, Bt.zeros_like(Shape{1, s.n, s.m})}, 0);
    std::vector<int64_t> idx;
    for (int64_t j = 0; j < s.K; ++j) {
        const int64_t i = j - (k - s.p);
        idx.push_back(i >= 0 && i <= s.p ? i : s.p + 1);
    }
    return At.matmul(r.Bcoef) + pad.take(idx, 0);
}

/// The coefficient of the error after the step: l(k) enters the last block of the window.
Tensor aux_error_coefficient(const Run &r, const Tensor &At, int64_t k, const Sizes &s) {
    std::vector<Tensor> fsel;
    fsel.reserve(std::size_t(s.K));
    for (int64_t j = 0; j < s.K; ++j) {
        fsel.push_back(j == k ? r.Fsel : r.Fsel.zeros_like());
    }
    return At.matmul(r.Fcoef) + Tensor::stack(fsel, 0);
}

/// A time point past the given ones: the linearization at the nominal window and inputs.
void aux_linearized_point(Run &r, const NonlinearSys &f, const std::optional<Tensor> &U, int64_t k,
                          const Sizes &s) {
    std::optional<Tensor> us;
    if (U) {
        us = priv_arx_window(*U, k, s.p).reshape(Shape{(s.p + 1) * s.m});
    }
    const Tensor y = f.dynamics(r.window, us);
    const Jacobians J = f.jacobian(r.window, us);
    const Tensor At = Tensor::concat({r.shift, J.x}, 0);
    r.Acoef = At.matmul(r.Acoef);
    if (s.m > 0) {
        r.Bcoef = aux_input_coefficient(r, At, J.u, k, s);
    }
    r.Fcoef = aux_error_coefficient(r, At, k, s);
    // the next window, and the coefficients of the window and of the output (its last block)
    r.ys.push_back(y);
    r.window = Tensor::concat({r.window.slice(0, s.q, s.n), y}, 0);
    r.As.push_back(r.Acoef);
    r.Fs.push_back(r.Fcoef);
    r.Cs.push_back(r.last.matmul(r.Acoef));
    r.Es.push_back(r.last.matmul(r.Fcoef));
    if (s.m > 0) {
        r.Bs.push_back(r.Bcoef);
        r.Ds.push_back(r.last.matmul(r.Bcoef));
    }
}

/// The general output model: the coefficients of every time point stacked.
GeneralOutputModel aux_model(const Run &r, const Sizes &s) {
    GeneralOutputModel G;
    G.A = Tensor::stack(r.As, 0);
    G.C = Tensor::stack(r.Cs, 0);
    G.F = Tensor::stack(r.Fs, 0);
    G.E = Tensor::stack(r.Es, 0);
    if (s.m > 0) {
        G.B = Tensor::stack(r.Bs, 0);
        G.D = Tensor::stack(r.Ds, 0);
    }
    G.y = Tensor::stack(r.ys, 0).expand_dims(0);
    return G;
}

/// The recursion along the run: the given points, then the linearized ones.
void aux_recursion(Run &r, const Tensor &Y0, const NonlinearSys &f, const std::optional<Tensor> &U,
                   const Sizes &s) {
    for (int64_t k = 0; k < s.K; ++k) {
        if (k < s.p) {
            aux_given_point(r, Y0, k, s);
        } else {
            aux_linearized_point(r, f, U, k, s);
        }
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinearARX::general_output_model are wrong.
void aux_check_inputs(int64_t K, int64_t p, int64_t q, const Tensor &y0) {
    if (!(K >= p)) {
        CORA_FAIL(Error::wrong_value, "general_output_model: needs at least the " +
                                          std::to_string(p) + " given time points");
    }
    // one run: the initial window is (p, q)
    if (!(priv_arx_initial(y0, p, q).shape()[0] == 1)) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("general_output_model: one run: y0 must be (p, q)"));
    }
}


} // namespace


// ===========================================  MAIN  =========================================== //

GeneralOutputModel NonlinearARX::general_output_model(int64_t steps, const Tensor &y0,
                                                      const std::optional<Tensor> &u) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(steps, p_, output_dim(), y0);
    }

    // 1. the sizes: order, outputs, inputs, time points, window
    const Sizes s{p_, output_dim(), m_, steps, p_ * output_dim()};
    // 2. the initial window of outputs
    const Tensor Y0 = priv_arx_initial(y0, s.p, s.q);
    // 3. the inputs along the run
    const std::optional<Tensor> U =
        s.m > 0 ? std::optional<Tensor>(priv_arx_inputs(u, Y0, 1, s.K, s.m, false)) : std::nullopt;
    // 4. the start of the run
    Run run = aux_start(Y0, s);
    // 5. the recursion along the run: linearized at the nominal window and inputs
    aux_recursion(run, Y0, f_, U, s);
    // 6. the general output model of the run
    return aux_model(run, s);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
