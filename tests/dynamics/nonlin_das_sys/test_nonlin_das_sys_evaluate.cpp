// test_nonlin_das_sys_evaluate - nonlinDASys: the equations and their derivatives
//
// x' = y, 0 = y - x^2 (index 1, F = 1): the values and the Jacobian blocks at a point, the Hessians
// over an interval (zero entries empty), and the checks of a wrong number of equations.

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@nonlinDASys/nonlinDASys.m
// CORA.cpp: coracpp/nonlinDASys/derivative_evaluation
// CORA.cpp: coracpp/nonlinDASys/hessian_enclosure

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::tensor;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vars = std::vector<Expr>;

/// x' = y, 0 = y - x^2: the algebraic variable is x^2.
NonlinDASys square_system() {
    return NonlinDASys(
        [](const Vars &, const Vars &y, const Vars &) { return Vars{y[0]}; },
        [](const Vars &x, const Vars &y, const Vars &) { return Vars{y[0] - x[0] * x[0]}; }, 1, 0,
        1);
}

Tensor col(double v) { return test::vec({v}); }

/// A 1 x 1 matrix.
Tensor mat(double v) { return test::column({v}); }

/// f and g at rows of points, and the blocks of the Jacobian at one.
void the_values_and_the_jacobian(const std::string &b) {
    const NonlinDASys sys = square_system();
    const Tensor x = Tensor({{1.0}, {2.0}}), y = Tensor({{3.0}, {3.0}}), u = Tensor::zeros({0});
    check(test::close(sys.dynamics(x, y, u), Tensor({{3.0}, {3.0}})), b + ": f = y");
    check(test::close(sys.constraints(x, y, u), Tensor({{2.0}, {-1.0}})), b + ": g = y - x^2");
    const auto [Jf, Jg] = sys.jacobian(col(2.0), col(3.0), Tensor::zeros({0}));
    check(test::close(Jf.x, mat(0.0)) && test::close(Jf.y, mat(1.0)), b + ": A = 0, C = 1");
    check(test::close(Jg.x, mat(-4.0)) && test::close(Jg.y, mat(1.0)), b + ": D = -2 x, F = 1");
    check(Jf.u.shape() == std::vector<int64_t>({1, 0}) &&
              Jg.u.shape() == std::vector<int64_t>({1, 0}),
          b + ": no input columns");
}

/// The Hessian of g over an interval is -2 in the (x, x) entry, the zeros are empty.
void the_hessian_over_a_box(const std::string &b) {
    const NonlinDASys sys = square_system();
    const Range x(mat(0.0), mat(1.0)), y(mat(0.0), mat(1.0)), u(Tensor::zeros({0, 1}));
    const auto [Hf, Hg] = sys.hessian_enclosure(x, y, u);
    // z = (x, y): row g, entry (x, x) = -2; every other entry and every entry of f is empty
    check(Hf.size() == 4 && Hg.size() == 4, b + ": one row of d x d = 4 entries each");
    for (const auto &h : Hf) {
        check(!h, b + ": f is linear");
    }
    check(Hg[0] && test::close(Hg[0]->lo, mat(-2.0)) && test::close(Hg[0]->hi, mat(-2.0)),
          b + ": d2g/dx2 = -2");
    check(!Hg[1] && !Hg[2] && !Hg[3], b + ": the other entries of g are 0");
}

/// Wrong arguments are described: a mismatch of sizes, a wrong number of equations.
void wrong_arguments_are_described(const std::string &b) {
    const NonlinDASys sys = square_system();
    check(
        test::raises([&] { sys.constraints(test::vec({1.0, 2.0}), col(0.0), Tensor::zeros({0})); },
                     Error::dimension_mismatch),
        b + ": a state of the wrong size");
    check(test::raises(
              [&] {
                  NonlinDASys(
                      [](const Vars &, const Vars &y, const Vars &) { return Vars{y[0], y[0]}; },
                      [](const Vars &, const Vars &y, const Vars &) { return Vars{y[0]}; }, 1, 0,
                      1);
              },
              Error::wrong_input_in_constructor),
          b + ": f with two rows for one state");
    // the Jacobian: y of the wrong length, and an input of the wrong length for a system with one
    check(test::raises([&] { sys.jacobian(col(2.0), test::vec({3.0, 4.0}), Tensor::zeros({0})); },
                       Error::dimension_mismatch),
          b + ": an algebraic variable of the wrong size");
    const NonlinDASys driven(
        [](const Vars &x, const Vars &y, const Vars &) { return Vars{-1 * x[0] + y[0]}; },
        [](const Vars &x, const Vars &y, const Vars &u) { return Vars{y[0] - 0.5 * x[0] - u[0]}; },
        1, 1, 1);
    check(test::raises([&] { driven.jacobian(col(1.0), col(0.0), test::vec({1.0, 2.0})); },
                       Error::dimension_mismatch),
          b + ": an input of the wrong size");
    check(test::raises([&] { NonlinDASys(nullptr, nullptr, 0, 0, 1); },
                       Error::wrong_input_in_constructor),
          b + ": no state");
    // with the checks off the values are the same
    const Tensor on = sys.constraints(col(2.0), col(3.0), Tensor::zeros({0}));
    ChecksScope off(false);
    check(test::close(sys.constraints(col(2.0), col(3.0), Tensor::zeros({0})), on, 0),
          b + ": the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_values_and_the_jacobian(b);
        the_hessian_over_a_box(b);
        wrong_arguments_are_described(b);
    });
    return test::finish("nonlinDASys evaluate");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
