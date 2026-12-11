// test_dynamics_dynamics - ContDynamics::dynamics: the vector field of the continuous systems
//
// f(x, u) of a linear system is A x + B u, that of a nonlinear one its own f, at one point or at
// rows of points; a wrong shape raises, and the systems without a single vector field refuse.

// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA has no common vector field of its systems

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/dynamics.h"
#include "cora/cont_dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::tensor;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void the_vector_field_of_a_linear_and_a_nonlinear_system(const std::string &b) {
    // x0' = -x0 + u, x1' = x0 - 2 x1 as a matrix and as an expression
    const LinearSys lin(Tensor({{-1.0, 0.0}, {1.0, -2.0}}), Tensor({{1.0}, {0.0}}));
    const NonlinearSys non(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{-x[0] + u[0], x[0] - 2 * x[1]};
        },
        2, 1);
    const Tensor x = test::vec({1.0, 2.0}), u = test::vec({0.5});
    // both are asked through the base class
    for (const ContDynamics *sys :
         {static_cast<const ContDynamics *>(&lin), static_cast<const ContDynamics *>(&non)}) {
        check(test::close(sys->dynamics(x, u), {-0.5, -3.0}), b + ": one point");
        // rows of points, with one input for all and one each
        const Tensor rows({{1.0, 2.0}, {0.0, 1.0}});
        check(test::close(sys->dynamics(rows, u), Tensor({{-0.5, -3.0}, {0.5, -2.0}})),
              b + ": rows of points, one input");
        check(test::close(sys->dynamics(rows, Tensor({{0.5}, {1.0}})),
                          Tensor({{-0.5, -3.0}, {1.0, -2.0}})),
              b + ": rows of points, one input each");
        // the wrong shapes are refused
        check(test::raises([&] { return sys->dynamics(test::vec({1.0}), u); },
                           Error::dimension_mismatch),
              b + ": a point of another dimension");
        check(test::raises([&] { return sys->dynamics(x); }, Error::dimension_mismatch),
              b + ": a missing input");
    }
}

void the_systems_without_a_vector_field_refuse(const std::string &b) {
    const sets::Zonotope A =
        sets::Zonotope::matrix(Tensor({{-1.0}}), Tensor({{0.1}}).expand_dims(0));
    const LinParamSys param(A);
    check(test::raises([&] { return param.dynamics(test::vec({1.0})); }, Error::not_supported),
          b + ": uncertain parameters");
    const NonlinDASys das(
        [](const std::vector<Expr> &x, const std::vector<Expr> &y, const std::vector<Expr> &) {
            return std::vector<Expr>{y[0] - x[0]};
        },
        [](const std::vector<Expr> &x, const std::vector<Expr> &y, const std::vector<Expr> &) {
            return std::vector<Expr>{y[0] - 2 * x[0]};
        },
        1, 0, 1);
    check(test::raises([&] { return das.dynamics(test::vec({1.0})); }, Error::not_supported),
          b + ": algebraic variables");
    // the vector field with the algebraic variables stays
    check(test::close(das.dynamics(test::vec({1.0}), test::vec({3.0}), Tensor::zeros({0})), {2.0}),
          b + ": f(x, y, u) of the differential-algebraic system");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_vector_field_of_a_linear_and_a_nonlinear_system(b);
        the_systems_without_a_vector_field_refuse(b);
    });
    return test::finish("dynamics dynamics");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
