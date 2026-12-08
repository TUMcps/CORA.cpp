// linear_arx - the linear ARX model of a discrete-time linear system with the input [u; w; v]
//
// The input of the model is u' = [u; w; v] with B' = [B E 0] and D' = [D 0 F]. "observer": with the
// observability matrix O_p of the least p of rank n (the observability index) and the Toeplitz
// matrix T_p of the inputs, the stacked outputs are Y = O_p x(k-p) + T_p U, so x(k-p) = O_p^+ (Y -
// T_p U) and y(k) = C A^p O_p^+ (Y - T_p U) + sum_j C A^(p-1-j) B' u'(k-p+j) + D' u'(k): an ARX
// model of order p, the one of a deadbeat observer [2], from one pseudo-inverse. "cayley_hamilton"
// [1]: the coefficients a_i of the characteristic polynomial (Faddeev-LeVerrier) give A_i = -a_i I
// and B_i = sum_j a_j C A^(i-j-1) B'.
//
// Syntax:
//           LinearARX arx = sys.linear_arx();
//           LinearARX arx = sys.linear_arx(method);
//
// Inputs:
//           sys - a linear discrete-time system without the offsets c and k
//           method - how the model is built:
//             "observer" (default)   of the least order p, the observability index
//             "cayley_hamilton"      of the order n, from the characteristic polynomial
//
// Outputs:
//           arx - the linear ARX model of the input [u; w; v]; E and F are the identity where the
//             system has none
//
// Errors:
//           Error::not_supported - the system has an offset c or k
//           Error::wrong_value - another method
//
// See also: LinearARX::LinearARX
//
// References:
//    [1] M. Aoki, A. Havenner. "State space modeling of multiple time series", Econometric
//        Reviews 10(1), 1991, pp. 1-59.
//    [2] M. Phan, L. G. Horta, J.-N. Juang, R. W. Longman. "Linear system identification via an
//        asymptotically stable observer", Journal of Optimization Theory and Applications 79(1),
//        1993, pp. 59-86.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@linearSysDT/linearARX.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/linear_arx/linear_arx.h"
#include "cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The coefficients 1, a_1, .., a_n of det(s I - A) (Faddeev-LeVerrier), those below the
/// tolerance numerics::kCharacteristicZero set to zero.
std::vector<double> aux_characteristic(const Tensor &A) {
    const int64_t n = A.shape()[0];
    const Tensor I = A.eye_like(n);
    std::vector<double> a{1.0};
    Tensor M = I;
    for (int64_t k = 1; k <= n; ++k) {
        if (k > 1) {
            M = A.matmul(M) + I * a.back();
        }
        a.push_back(-A.matmul(M).trace().item() / double(k));
    }
    for (double &c : a) {
        if (std::abs(c) < numerics::kCharacteristicZero) {
            c = 0;
        }
    }
    return a;
}


// The steps ---------------------------------------------------------------------------------------

/// The system with the input [u; w; v]: the matrices C, B' = [B E 0], D' = [D 0 F], and their
/// sizes.
struct Extended {
    Tensor C, B, D;
    int64_t n, q, mu;
};

/// The matrices of the system with the input [u; w; v]: E and F are the identity where the system
/// has none.
Extended aux_extended(const Tensor &A, const std::optional<Tensor> &B_,
                      const std::optional<Tensor> &C_, const std::optional<Tensor> &D_,
                      const std::optional<Tensor> &E_, const std::optional<Tensor> &F_, int64_t q,
                      int64_t m) {
    const int64_t n = A.shape()[0];
    const Tensor C = C_ ? *C_ : A.eye_like(n);
    const Tensor E = E_ ? *E_ : A.eye_like(n), F = F_ ? *F_ : A.eye_like(q);
    const int64_t r = E.shape()[1], s = F.shape()[1];
    std::vector<Tensor> Bp{E, A.zeros_like(Shape{n, s})}, Dp{A.zeros_like(Shape{q, r}), F};
    if (m > 0) {
        Bp.insert(Bp.begin(), B_ ? *B_ : A.zeros_like(Shape{n, m}));
        Dp.insert(Dp.begin(), D_ ? *D_ : A.zeros_like(Shape{q, m}));
    }
    return {C, Tensor::concat(Bp, 1), Tensor::concat(Dp, 1), n, q, m + r + s};
}

/// C A^i for i = 0..n.
std::vector<Tensor> aux_observability_rows(const Tensor &C, const Tensor &A, int64_t n) {
    std::vector<Tensor> CA{C};
    CA.reserve(std::size_t(n + 1));
    for (int64_t i = 0; i < n; ++i) {
        CA.push_back(CA.back().matmul(A));
    }
    return CA;
}

/// C A^i B' for i = 0..n.
std::vector<Tensor> aux_markov(const std::vector<Tensor> &CA, const Tensor &B) {
    std::vector<Tensor> CAB;
    CAB.reserve(CA.size());
    for (const Tensor &M : CA) {
        CAB.push_back(M.matmul(B));
    }
    return CAB;
}

/// The model by Cayley-Hamilton: the coefficients of the characteristic polynomial give the lags.
LinearARX aux_cayley_hamilton(const Tensor &A, const Extended &X, const std::vector<Tensor> &CAB,
                              double dt) {
    const int64_t n = X.n, q = X.q;
    const std::vector<double> a = aux_characteristic(A);
    std::vector<Tensor> Abar, Bbar;
    for (int64_t i = 1; i <= n; ++i) {
        Abar.push_back(A.eye_like(q) * -a[std::size_t(i)]);
    }
    for (int64_t i = 0; i <= n; ++i) {
        // B_i = sum_j a_j CAB_(i-j), CAB_0 = D', CAB_l = C A^(l-1) B'
        Tensor Bi = A.zeros_like(Shape{q, X.mu});
        for (int64_t j = 0; j <= i; ++j) {
            Bi = Bi + (i - j == 0 ? X.D : CAB[std::size_t(i - j - 1)]) * a[std::size_t(j)];
        }
        Bbar.push_back(Bi);
    }
    return LinearARX(Tensor::stack(Abar, 0), Tensor::stack(Bbar, 0), dt);
}

/// The observability index: the least p with O_p of rank n; fails if there is none, the system is
/// not observable.
int64_t aux_observability_index(const std::vector<Tensor> &CA, int64_t n) {
    int64_t p = 0;
    for (int64_t k = 1; k <= n && p == 0; ++k) {
        if (Tensor::concat(std::vector<Tensor>(CA.begin(), CA.begin() + k), 0)
                .detach()
                .matrix_rank() == n) {
            p = k;
        }
    }
    if (!(p > 0)) {
        CORA_FAIL(Error::not_supported, std::string("linear_arx: the system is not observable"));
    }
    return p;
}

/// The Toeplitz matrix of the inputs: block (i, j) = C A^(i-1-j) B' below, D' on the diagonal.
Tensor aux_toeplitz(const Tensor &A, const Extended &X, const std::vector<Tensor> &CAB, int64_t p) {
    std::vector<Tensor> rows;
    for (int64_t i = 0; i < p; ++i) {
        std::vector<Tensor> row;
        row.reserve(std::size_t(p));
        for (int64_t j = 0; j < p; ++j) {
            row.push_back(j < i ? CAB[std::size_t(i - 1 - j)]
                                : (j == i ? X.D : A.zeros_like(Shape{X.q, X.mu})));
        }
        rows.push_back(Tensor::concat(row, 1));
    }
    return Tensor::concat(rows, 0);
}

/// The model by the deadbeat observer of the observability index p.
LinearARX aux_deadbeat(const Tensor &A, const Extended &X, const std::vector<Tensor> &CA,
                       const std::vector<Tensor> &CAB, int64_t p, double dt) {
    const int64_t q = X.q, mu = X.mu;
    const Tensor O = Tensor::concat(std::vector<Tensor>(CA.begin(), CA.begin() + p), 0);
    const Tensor toeplitz = aux_toeplitz(A, X, CAB, p);
    const Tensor G = CA[std::size_t(p)].matmul(O.pinv()); // C A^p O_p^+, (q, p q)
    const Tensor GT = G.matmul(toeplitz);                 // (q, p mu)
    std::vector<Tensor> Abar(static_cast<std::size_t>(p)), Bbar(static_cast<std::size_t>(p + 1));
    Bbar[0] = X.D;
    for (int64_t j = 0; j < p; ++j) {
        // the window block j is y(k-p+j), the lag p - j
        Abar[std::size_t(p - 1 - j)] = G.slice(1, j * q, (j + 1) * q);
        Bbar[std::size_t(p - j)] = CAB[std::size_t(p - 1 - j)] - GT.slice(1, j * mu, (j + 1) * mu);
    }
    return LinearARX(Tensor::stack(Abar, 0), Tensor::stack(Bbar, 0), dt);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSysDT::linear_arx are wrong.
void aux_check_inputs(const std::string &method, const std::optional<Tensor> &c,
                      const std::optional<Tensor> &k) {
    if (!(method == "observer" || method == "cayley_hamilton")) {
        CORA_FAIL(Error::wrong_value,
                  "linear_arx: method must be 'observer' or 'cayley_hamilton', got '" + method +
                      "'");
    }
    const auto zero = [](const std::optional<Tensor> &v) {
        return !v || v->abs().max().item() == 0;
    };
    if (!(zero(c) && zero(k))) {
        CORA_FAIL(Error::not_supported,
                  std::string("linear_arx: an ARX model has no offsets c and k"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

LinearARX LinearSysDT::linear_arx(const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(method, c_, k_);
    }

    // 1. the system with the input [u; w; v]: E and F the identity where the system has none
    const Extended X = aux_extended(A_, B_, C_, D_, E_, F_, output_dim(), input_dim());

    // 2. the Markov parameters: C A^i for i = 0..n, and C A^i B'
    const std::vector<Tensor> CA = aux_observability_rows(X.C, A_, X.n);
    // 3. the Markov parameters
    const std::vector<Tensor> CAB = aux_markov(CA, X.B);

    // 4.a the model by Cayley-Hamilton
    if (method == "cayley_hamilton") {
        return aux_cayley_hamilton(A_, X, CAB, time_step_);
    }

    // 4.b the model by the deadbeat observer, of the observability index
    const int64_t p = aux_observability_index(CA, X.n);
    // 5. the model by deadbeat
    return aux_deadbeat(A_, X, CA, CAB, p, time_step_);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
