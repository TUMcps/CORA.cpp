// linear_arx - the ARX model of a discrete-time linear system, as CORA's linearSysDT.linearARX
//
// The input of the model is u' = [u; w; v] with B' = [B E 0], D' = [D 0 F]. "observer": with the
// observability matrix O_p of the least p of rank n (the observability index) and the Toeplitz
// matrix T_p of the inputs, the stacked outputs are Y = O_p x(k-p) + T_p U, so x(k-p) = O_p^+ (Y -
// T_p U) and y(k) = C A^p O_p^+ (Y - T_p U) + sum_j C A^(p-1-j) B' u'(k-p+j) + D' u'(k): an ARX
// model of order p, the one of a deadbeat observer [2], from one pseudo-inverse where CORA solves
// (A + M C)^k = 0 symbolically. "cayley_hamilton" [1]: the coefficients a_i of the characteristic
// polynomial (Faddeev-LeVerrier) give A_i = -a_i I and B_i = sum_j a_j C A^(i-j-1) B' (CORA).
//
// Syntax:
//           arx = sys.linear_arx();   arx = sys.linear_arx("cayley_hamilton");
//
// Inputs:
//           method - "observer" or "cayley_hamilton"
//
// Outputs:
//           arx - the model of the input [u; w; v]
//
// See also: LinearARX
//
// References:
//    [1] M. Aoki, A. Havenner. "State space modeling of multiple time series", Econometric
//        Reviews 10(1), 1991, pp. 1-59.
//    [2] M. Phan, L. G. Horta, J.-N. Juang, R. W. Longman. "Linear system identification via an
//        asymptotically stable observer", Journal of Optimization Theory and Applications 79(1),
//        1993, pp. 59-86.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@linearSysDT/linearARX.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/linear_arx/linear_arx.h"
#include "cora/global/error.h"

#include <cmath>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The coefficients 1, a_1, .., a_n of det(s I - A) (Faddeev-LeVerrier), those below CORA's
/// tolerance set to zero.
std::vector<double> aux_characteristic(const Tensor &A) {
    const int64_t n = A.shape()[0];
    const Tensor I = A.eye_like(n);
    std::vector<double> a{1.0};
    Tensor M = I;
    for (int64_t k = 1; k <= n; ++k) {
        if (k > 1) M = A.matmul(M) + I * a.back();
        a.push_back(-A.matmul(M).trace().item() / double(k));
    }
    for (double &c : a)
        if (std::abs(c) < numerics::kCharacteristicZero) c = 0;
    return a;
}

// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSysDT::linear_arx are wrong.
void aux_check_inputs(const std::string &method, const std::optional<Tensor> &c,
                      const std::optional<Tensor> &k) {
    if (!(method == "observer" || method == "cayley_hamilton"))
        CORA_FAIL(Error::wrong_value,
                  "linear_arx: method must be 'observer' or 'cayley_hamilton', got '" + method +
                      "'");
    const auto zero = [](const std::optional<Tensor> &v) {
        return !v || v->abs().max().item() == 0;
    };
    if (!(zero(c) && zero(k)))
        CORA_FAIL(Error::not_supported,
                  std::string("linear_arx: an ARX model has no offsets c and k"));
}

/// Raises if the inputs of LinearSysDT::linear_arx are wrong.
void aux_check_late(int64_t p) {
    if (!(p > 0))
        CORA_FAIL(Error::not_supported, std::string("linear_arx: the system is not observable"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

LinearARX LinearSysDT::linear_arx(const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(method, c_, k_);

    const int64_t n = dim(), q = output_dim(), m = input_dim();
    const Tensor C = C_ ? *C_ : A_.eye_like(n);
    // the input [u; w; v]: E and F the identity where the system has none
    const Tensor E = E_ ? *E_ : A_.eye_like(n), F = F_ ? *F_ : A_.eye_like(q);
    const int64_t r = E.shape()[1], s = F.shape()[1], mu = m + r + s;
    std::vector<Tensor> Bp{E, A_.zeros_like(Shape{n, s})}, Dp{A_.zeros_like(Shape{q, r}), F};
    if (m > 0) {
        Bp.insert(Bp.begin(), B_ ? *B_ : A_.zeros_like(Shape{n, m}));
        Dp.insert(Dp.begin(), D_ ? *D_ : A_.zeros_like(Shape{q, m}));
    }
    const Tensor B = Tensor::concat(Bp, 1), D = Tensor::concat(Dp, 1);

    // The Markov Parameters --------------------------------------------------------------------

    // C A^i B' for i = 0..n and C A^i for i = 0..n
    std::vector<Tensor> CA{C};
    CA.reserve(std::size_t(n + 1));
    for (int64_t i = 0; i < n; ++i) CA.push_back(CA.back().matmul(A_));
    std::vector<Tensor> CAB;
    CAB.reserve(CA.size());
    for (const Tensor &M : CA) CAB.push_back(M.matmul(B));

    // Cayley-Hamilton ------------------------------------------------------------------------

    if (method == "cayley_hamilton") {
        const std::vector<double> a = aux_characteristic(A_);
        std::vector<Tensor> Abar, Bbar;
        for (int64_t i = 1; i <= n; ++i) Abar.push_back(A_.eye_like(q) * -a[std::size_t(i)]);
        for (int64_t i = 0; i <= n; ++i) {
            // B_i = sum_j a_j CAB_(i-j), CAB_0 = D', CAB_l = C A^(l-1) B'
            Tensor Bi = A_.zeros_like(Shape{q, mu});
            for (int64_t j = 0; j <= i; ++j)
                Bi = Bi + (i - j == 0 ? D : CAB[std::size_t(i - j - 1)]) * a[std::size_t(j)];
            Bbar.push_back(Bi);
        }
        return LinearARX(Tensor::stack(Abar, 0), Tensor::stack(Bbar, 0), time_step_);
    }

    // The Deadbeat Observer --------------------------------------------------------------------

    // the observability index: the least p with O_p of rank n
    int64_t p = 0;
    for (int64_t k = 1; k <= n && p == 0; ++k)
        if (Tensor::concat(std::vector<Tensor>(CA.begin(), CA.begin() + k), 0)
                .detach()
                .matrix_rank() == n)
            p = k;

    if (checks.on()) aux_check_late(p);

    const Tensor O = Tensor::concat(std::vector<Tensor>(CA.begin(), CA.begin() + p), 0);
    // the Toeplitz matrix of the inputs: block (i, j) = C A^(i-1-j) B' below, D' on the diagonal
    std::vector<Tensor> rows;
    for (int64_t i = 0; i < p; ++i) {
        std::vector<Tensor> row;
        row.reserve(std::size_t(p));
        for (int64_t j = 0; j < p; ++j)
            row.push_back(j < i ? CAB[std::size_t(i - 1 - j)]
                                : (j == i ? D : A_.zeros_like(Shape{q, mu})));
        rows.push_back(Tensor::concat(row, 1));
    }
    const Tensor G = CA[std::size_t(p)].matmul(O.pinv()); // C A^p O_p^+, (q, p q)
    const Tensor GT = G.matmul(Tensor::concat(rows, 0));  // (q, p mu)
    std::vector<Tensor> Abar(static_cast<std::size_t>(p)), Bbar(static_cast<std::size_t>(p + 1));
    Bbar[0] = D;
    for (int64_t j = 0; j < p; ++j) {
        // the window block j is y(k-p+j), the lag p - j
        Abar[std::size_t(p - 1 - j)] = G.slice(1, j * q, (j + 1) * q);
        Bbar[std::size_t(p - j)] = CAB[std::size_t(p - 1 - j)] - GT.slice(1, j * mu, (j + 1) * mu);
    }
    return LinearARX(Tensor::stack(Abar, 0), Tensor::stack(Bbar, 0), time_step_);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
