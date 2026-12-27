// test_nonlinear_sys_derivatives_property - the Jacobians of random systems against differences

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@contDynamics/derivatives.m
// PROPERTY: contDynamics/@contDynamics/derivatives.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using cora::tensor::Expr;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vars = std::vector<Expr>;

/// Central differences of f written out, at random points and coefficients.
void jacobians(Rng &rng, const std::string &b) {
    const std::vector<double> a = rng.uniform(3, 0.2, 2.0);
    const NonlinearSys sys(
        [a](const Vars &x, const Vars &u) {
            return Vars{Expr(a[0]) * x[0] * x[1] + sin(u[0]),
                        exp(x[0] * a[1]) - x[1] * x[1] * a[2]};
        },
        2, 1);
    const auto f = [&](const std::vector<double> &z) {
        return std::vector<double>{a[0] * z[0] * z[1] + std::sin(z[2]),
                                   std::exp(z[0] * a[1]) - z[1] * z[1] * a[2]};
    };
    // every entry of the Jacobians at random points
    for (int k = 0; k < 10; ++k) {
        const std::vector<double> z = rng.uniform(3, -1.0, 1.0);
        const Jacobians J = sys.jacobian(test::vec({z[0], z[1]}), test::vec({z[2]}));
        const std::vector<double> A = J.x.data(), B = J.u.data();
        for (std::size_t j = 0; j < 3; ++j) {
            const double h = 1e-6;
            std::vector<double> up = z, down = z;
            up[j] += h;
            down[j] -= h;
            for (std::size_t i = 0; i < 2; ++i) {
                const double want = (f(up)[i] - f(down)[i]) / (2 * h);
                const double got = j < 2 ? A[2 * i + j] : B[i];
                check(test::close(got, want, 1e-7), b + ": the Jacobians of f");
            }
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        Rng rng(24);
        for (int k = 0; k < 3; ++k) {
            jacobians(rng, b);
        }
    });
    return test::finish("nonlinear sys derivatives property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
