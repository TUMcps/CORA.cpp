// test_nonlin_das_sys_getfcn - f and g of a differential-algebraic system at points (CORA's getfcn)
//
// x' = -x + y + u with 0 = y - x^2, at hand-checked points, one and two.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@nonlinDASys/getfcn.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::close;


// ===========================================  MAIN  =========================================== //

int main() {
    using E = std::vector<tensor::Expr>;
    test::for_each_backend([](const std::string &b) {
        const NonlinDASys sys(
            [](const E &x, const E &y, const E &u) { return E{-x[0] + y[0] + u[0]}; },
            [](const E &x, const E &y, const E &) { return E{y[0] - x[0] * x[0]}; }, 1, 1, 1);
        const Tensor x({2.0}), y({1.0}), u({0.5});
        check(close(sys.dynamics(x, y, u), Tensor({-0.5})) &&
                  close(sys.constraints(x, y, u), Tensor({-3.0})),
              b + ": one point");
        const Tensor X({{2.0}, {0.0}}), Y({{1.0}, {1.0}}), U({{0.5}, {0.0}});
        check(close(sys.dynamics(X, Y, U), Tensor({{-0.5}, {1.0}})), b + ": two points");
    });
    return test::finish("nonlinDASys getfcn");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
