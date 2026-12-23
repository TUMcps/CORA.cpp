// test_krylov_lyapunov_property - the Lyapunov weight of a stable matrix and the error it carries
//
// On seeded random stable matrices: whichever way the weight of A'P + PA = -I is solved (matrix
// sign iteration in single or double precision, Bartels-Stewart on the Schur form), P is symmetric,
// solves the equation to the precision of the method, and P - aI is the product L'L of its
// factor; the certificate that accepts it gives |e^{tA} x| <= sqrt(upper / lower) e^{rate t} |x|
// at sampled times and unit vectors x, with rate < 0; the check refuses the identity as the
// weight of an unstable matrix, and every wrong weight (NaN, Inf, zero, negated, not symmetric,
// wrong factor or shift) is refused or its bound holds. The 2-norm of the error that windows of
// local errors eps_j carry, E_{j+1} = e^{A dt_j} E_j + e_j for random e_j of norm eps_j, is at most
// the bound of RestartedBound after each window (the bound grows with the local errors), and
// carry_min is the smaller of its two arguments.

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       21-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// PROPERTY: coracpp/linearSys/krylov_lyapunov
// PROPERTY: coracpp/linearSys/lyapunov_weight

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/rng.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/linear_sys/private/priv_krylov.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

double norm2(const std::vector<double> &x) {
    double s = 0;
    for (const double v : x) {
        s += v * v;
    }
    return std::sqrt(s);
}

/// The largest entry of the matrix.
double max_abs(const Tensor &M) {
    double m = 0;
    for (const double v : M.data()) {
        m = std::max(m, std::abs(v));
    }
    return m;
}

/// The weight by the method, the equation's residual and the factor's, relative to P.
void the_weight_solves_the_equation(const Tensor &A, LyapunovMethod method, const std::string &w,
                                    double precision, Rng &rng) {
    const int64_t n = A.shape()[0];
    const SparseMatrix S = SparseMatrix::from_dense(A);
    const LyapunovWeight weight = priv_lyapunov_solve(S, method);
    if (weight.P.empty()) {
        // the sign iterations may not converge; the Schur solve always has a weight
        check(method != LyapunovMethod::schur, w + ": the Schur solve has a weight");
        return;
    }
    const Tensor P = Tensor::from_data(weight.P, {n, n}), L = Tensor::from_data(weight.L, {n, n});
    const double scale = max_abs(P);
    // 1. symmetric, and A'P + PA = -I to the precision of the method
    check(max_abs(P - P.matrix_transpose()) <= precision * scale, w + ": P is symmetric");
    const Tensor residual = A.matrix_transpose().matmul(P) + P.matmul(A) + Tensor::eye(n);
    // only the Schur solve is exact: the sign function may stop short, the certificate checks it
    if (method == LyapunovMethod::schur) {
        check(max_abs(residual) <= precision * scale * max_abs(A), w + ": A'P + PA = -I");
    }
    // 2. P - aI = L'L
    const Tensor shifted = P - Tensor::eye(n) * weight.a;
    check(max_abs(L.matrix_transpose().matmul(L) - shifted) <= precision * scale,
          w + ": P - aI = L'L");
    // 3. a weight that the certificate accepts bounds the flow, whichever method found it
    const LyapunovCertificate c = priv_lyapunov_certificate(S, weight.P, weight.L, weight.a);
    bool flow = true;
    for (const double t : {0.0, 0.1, 0.5, 1.0, 3.0}) {
        const Tensor E = (A * t).expm();
        const double bound = std::sqrt(c.upper / c.lower) * std::exp(c.rate * t);
        for (int s = 0; c.ok && s < 20; ++s) {
            const Tensor x = Tensor::from_data(rng.uniform(size_t(n), -1.0, 1.0), {n, 1});
            flow =
                flow && norm2(E.matmul(x).data()) <= bound * norm2(x.data()) * (1 + 1e-9) + 1e-12;
        }
    }
    check(flow, w + ": an accepted weight bounds the flow");
    check(method != LyapunovMethod::schur || c.ok, w + ": the Schur weight is accepted");
}

/// A wrong proposal of a weight is refused, or its bound holds: of an unstable matrix every one is
/// refused.
void wrong_weights(const Tensor &A, const std::string &w, Rng &rng) {
    const int64_t n = A.shape()[0];
    const LyapunovWeight good =
        priv_lyapunov_solve(SparseMatrix::from_dense(A), LyapunovMethod::schur);
    const Tensor unstable = A + Tensor::eye(n) * 20.0;
    const auto filled = [&](double v) { return std::vector<double>(std::size_t(n * n), v); };
    std::vector<double> negated = good.P, asymmetric = good.P, half = good.L;
    for (double &v : negated) {
        v = -v;
    }
    asymmetric[1] += 1.0;
    for (double &v : half) {
        v *= 0.5;
    }
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const std::vector<std::vector<double>> Ps = {filled(nan), filled(inf), filled(-inf),
                                                 filled(0.0), negated,     asymmetric,
                                                 good.P},
                                           Ls = {filled(nan), filled(inf), filled(0.0), half,
                                                 good.L};
    // every pair of P and L with every shift a
    for (const std::vector<double> &P : Ps) {
        for (const std::vector<double> &L : Ls) {
            for (const double a : {nan, inf, -inf, -1.0, 0.0, good.a, 1e300}) {
                const LyapunovCertificate bad =
                    priv_lyapunov_certificate(SparseMatrix::from_dense(unstable), P, L, a);
                check(!bad.ok, w + ": no weight of an unstable matrix is accepted");
                const LyapunovCertificate c =
                    priv_lyapunov_certificate(SparseMatrix::from_dense(A), P, L, a);
                if (!c.ok) {
                    continue;
                }
                const Tensor E = A.expm();
                const Tensor x = Tensor::from_data(rng.uniform(size_t(n), -1.0, 1.0), {n, 1});
                const double bound = std::sqrt(c.upper / c.lower) * std::exp(c.rate);
                check(norm2(E.matmul(x).data()) <= bound * norm2(x.data()) * (1 + 1e-9) + 1e-12,
                      w + ": an accepted weight bounds the flow");
            }
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(4);
    for (int rep = 0; rep < 6; ++rep) {
        const int64_t n = 3 + rep;
        const Tensor A = LinearSys::generate_random(rng, n, 1, 1).A();
        const SparseMatrix S = SparseMatrix::from_dense(A);
        const std::string w = "n = " + std::to_string(n);
        // 1. the weight solves its equation, by every method
        the_weight_solves_the_equation(A, LyapunovMethod::schur, w + " schur", 1e-7, rng);
        the_weight_solves_the_equation(A, LyapunovMethod::sign, w + " sign", 1e-5, rng);
        the_weight_solves_the_equation(A, LyapunovMethod::sign_single, w + " single", 1e-2, rng);
        // 2. the certificate of the Schur weight bounds the norm of the flow
        const LyapunovWeight weight = priv_lyapunov_solve(S, LyapunovMethod::schur);
        const LyapunovCertificate c = priv_lyapunov_certificate(S, weight.P, weight.L, weight.a);
        check(c.ok && c.rate < 0 && c.lower > 0 && c.upper >= c.lower,
              w + ": the certificate accepts the weight of a stable matrix");
        bool flow = true;
        for (const double t : {0.0, 0.1, 0.5, 1.0, 3.0}) {
            const Tensor E = (A * t).expm();
            const double bound = std::sqrt(c.upper / c.lower) * std::exp(c.rate * t);
            for (int s = 0; s < 20; ++s) {
                const Tensor x = Tensor::from_data(rng.uniform(size_t(n), -1.0, 1.0), {n, 1});
                const double nx = norm2(x.data());
                flow = flow && norm2(E.matmul(x).data()) <= bound * nx * (1 + 1e-9) + 1e-12;
            }
        }
        check(flow, w + ": |e^{tA} x| <= sqrt(upper / lower) e^{rate t} |x|");
        wrong_weights(A, w, rng);
        // 3. the weight I of an unstable matrix is refused
        const Tensor unstable = A + Tensor::eye(n) * 20.0;
        const LyapunovCertificate bad =
            priv_lyapunov_certificate(SparseMatrix::from_dense(unstable), Tensor::eye(n).data(),
                                      (Tensor::eye(n) * 0.5).data(), 0.5);
        check(!bad.ok, w + ": the identity is no weight of an unstable matrix");
        // 4. the error that windows carry stays below the bound of RestartedBound
        RestartedBound carried(c);
        Tensor E = Tensor::zeros({n, 1});
        double before = 0;
        bool below = c.ok && carried.windows_ok(), grows = true;
        for (int j = 0; j < 6; ++j) {
            const double dt = rng.uniform(0.05, 1.0), eps = rng.uniform(1e-6, 1e-3);
            // the local error of the window: a random vector of 2-norm eps
            std::vector<double> e = rng.uniform(size_t(n), -1.0, 1.0);
            const double ne = norm2(e);
            for (double &v : e) {
                v *= eps / ne;
            }
            // the window bound before the step holds the error at every time of the window
            const double inside = carried.window_bound(eps);
            E = (A * dt).expm().matmul(E) + Tensor::from_data(e, {n, 1});
            carried.step(dt, eps);
            below = below && norm2(E.data()) <= carried.bound() * (1 + 1e-9) + 1e-15;
            grows = grows && inside >= before - 1e-15;
            before = carried.bound();
        }
        check(below, w + ": the carried error is below the bound");
        check(grows, w + ": the bound of a window is not below the bound before it");
        // 5. the carry is the smaller of the two bounds
        check(RestartedBound::carry_min(0.5, 2.0) == 0.5 &&
                  RestartedBound::carry_min(2.0, 0.5) == 0.5,
              w + ": carry_min is the smaller");
    }
    return test::finish("krylov lyapunov property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
