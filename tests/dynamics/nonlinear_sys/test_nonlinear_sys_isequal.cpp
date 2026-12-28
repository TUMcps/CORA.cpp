// test_nonlinear_sys_isequal - isequal, == and != of nonlinear systems
//
// Equal functions written differently, other functions and dimensions, functions that are only
// defined on a part of the space, and a linear system.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Victor Gassmann
// CORA: contDynamics/@nonlinearSys/isequal.m
// CORA: contDynamics/@nonlinearSys/eq.m
// CORA: contDynamics/@nonlinearSys/ne.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <functional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using tensor::Expr;

/// The system of one state x' = f(x).
NonlinearSys system(const std::function<Expr(const Expr &)> &f) {
    return {[f](const std::vector<Expr> &x) { return std::vector<Expr>{f(x[0])}; }, 1};
}

/// Equal and unequal systems.
void compare() {
    const NonlinearSys sys = system([](const Expr &x) { return x * (x + Expr(1.0)); });
    const NonlinearSys &same = sys;
    check(sys == same && !(sys != same), "nonlinearSys: itself");
    check(sys == system([](const Expr &x) { return x * x + x; }),
          "nonlinearSys: the same function written differently");
    check(sys != system([](const Expr &x) { return x * x; }), "nonlinearSys: another function");
    const auto root = [](double c) {
        return system([c](const Expr &x) { return sqrt(x) + Expr(c); });
    };
    check(root(1) == root(1) && root(1) != root(2), "nonlinearSys: a part of the domain");
    check(system([](const Expr &x) { return log(x * Expr(2.0)); }) !=
              system([](const Expr &x) { return log(x); }),
          "nonlinearSys: another function where it is defined");
    check(sys.isequal(system([](const Expr &x) { return x * (x + Expr(1.5)); }), 2.0),
          "nonlinearSys: tol");
    // a linear system is its function
    const LinearSys linear(Tensor({{-2.0}}));
    check(system([](const Expr &x) { return Expr(-2.0) * x; }).isequal(linear),
          "nonlinearSys: equal to a linear system");
    check(!sys.isequal(linear), "nonlinearSys: unequal to a linear system");
    const NonlinearSys two([](const std::vector<Expr> &x) { return std::vector<Expr>{x[1], x[0]}; },
                           2);
    check(sys != two, "nonlinearSys: another dimension");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    compare();
    const NonlinearSys sys = system([](const Expr &x) { return x; });
    check(test::raises([&] { (void)sys.isequal(sys, -1.0); }, Error::wrong_value),
          "nonlinearSys: a negative tol");
    ChecksScope off(false);
    check(sys.isequal(sys), "nonlinearSys: isequal with the checks off");
    return test::finish("nonlinearSys isequal");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
