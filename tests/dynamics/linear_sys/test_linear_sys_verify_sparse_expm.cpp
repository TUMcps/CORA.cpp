// test_linear_sys_verify_sparse_expm - verify (support function) of sparse systems, large step
//
// The exponential of a sparse A is summed on rows of nonzeros and squared back up on a band (a
// narrow band of nonzeros) or on rows of nonzeros (a wide one). For A = -2 I + 0.5 T (T tridiagonal
// with ones beside the diagonal) and A = -2 I + 0.5 J (J the anti-diagonal), y = x_1 has, over the
// box R0, the largest value max_t e_1' e^{At} c + r |e_1' e^{At}|_1, by dense exponentials on a
// grid of times. A bound 25% above it is verified, one 25% below is falsified by a state of R0
// whose output exceeds the bound at its time.

// Authors:       Claude Sonnet 5.5
// Written:       21-December-2026
// Last update:   21-December-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "spec_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr int kN = 40;
constexpr double kHorizon = 5.0;
constexpr double kRadius = 0.1;
constexpr double kSkew =
    60.0; // the off-diagonal entries: the norm of A is 2 + 2 kSkew, the steps 0.05 scale it past 2

/// The system with the matrix A (row-major) and y = x_1.
LinearSys aux_system(const std::vector<double> &A) {
    std::vector<double> C(kN, 0.0);
    C[0] = 1;
    return {Tensor::from_data(A, {kN, kN}),
            Tensor::from_data(std::vector<double>(kN, 0.0), {kN, 1}),
            Tensor::from_data(C, {1, kN})};
}

/// R0: ones, with the generators r e_1 and r e_2 (a box in the first two states).
Zonotope aux_initial_set() {
    std::vector<double> G(2 * kN, 0.0);
    G[0] = kRadius;
    G[kN + 1] = kRadius;
    return {Tensor::from_data(std::vector<double>(kN, 1.0), {kN}), Tensor::from_data(G, {2, kN})};
}

/// y_max(t): the largest e_1' e^{At} x0 over x0 in R0.
double aux_peak(const LinearSys &sys) {
    double peak = 0;
    for (int k = 0; k <= 4000; ++k) {
        const double t = kHorizon * k / 4000.0;
        const std::vector<double> row = (sys.A() * t).expm().data(); // row-major
        double y = 0;
        for (int j = 0; j < kN; ++j) {
            y += row[j];
        }
        y += kRadius * (std::abs(row[0]) + std::abs(row[1]));
        peak = std::max(peak, y);
    }
    return peak;
}

/// The verdicts on a bound above and below the peak, and the counterexample of the second.
void check_system(const std::string &name, const std::vector<double> &A) {
    const LinearSys sys = aux_system(A);
    const double peak = aux_peak(sys);
    const Zonotope none(Tensor::from_data(std::vector<double>{0}, {1}),
                        Tensor::from_data(std::vector<double>{}, {1, 0}).matrix_transpose());
    // a bound above the peak is verified, one below it is falsified from a point of R0
    for (double factor : {1.25, 0.75}) {
        const double bound = factor * peak;
        const VerifyResult r =
            sys.verify({aux_initial_set(), none, kHorizon},
                       {Specification::safe_set(test::halfspace(test::column({1.0}), bound))},
                       alg::ReachAvoidSupportFunction{});
        const std::string w = name + ", bound " + std::to_string(factor) + " peak: ";
        check(r.verified == (factor > 1), w + "the verdict of the exponentials");
        if (!r.verified && r.falsification) {
            const Tensor x0 = r.falsification->x0;
            check(aux_initial_set()
                      .contains(x0.reshape({1, kN}), "exact", default_tol(DType::float64))
                      .all(),
                  w + "the counterexample starts in R0");
            const double y =
                (sys.A() * r.falsification->time).expm().matmul(x0.reshape({kN, 1})).data()[0];
            check(y > bound, w + "the output of the counterexample exceeds the bound");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    // a narrow band: tridiagonal
    std::vector<double> T(kN * kN, 0.0), J(kN * kN, 0.0);
    for (int i = 0; i < kN; ++i) {
        T[i * kN + i] = J[i * kN + i] = -2.0;
        J[i * kN + (kN - 1 - i)] += i < kN / 2 ? kSkew : -kSkew;
        if (i > 0) {
            T[i * kN + i - 1] = -kSkew;
        }
        if (i + 1 < kN) {
            T[i * kN + i + 1] = kSkew;
        }
    }
    check_system("tridiagonal", T);
    // a wide band: the anti-diagonal
    check_system("anti-diagonal", J);
    return test::finish("linear_sys verify sparse exponential");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
