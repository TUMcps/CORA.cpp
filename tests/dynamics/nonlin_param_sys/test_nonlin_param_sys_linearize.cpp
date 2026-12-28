// test_nonlin_param_sys_linearize - the linearization over all parameters
//
//   HAND       f = p x^2 (affine in p: no rest) and f = p^2 x + p u (with a rest)
//   STATED PROPERTY  the value and the Jacobians at every parameter lie in the sets
//   ERROR      a set of another dimension, no parameters, an unbounded one

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@nonlinParamSys/linearize.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "param_systems.h"
#include "testing.h"

#include <optional>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using cora::Rng;
using test::check;
using test::close;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    // f = p x^2, p in [1, 3], x = 2: x* = 2 + 0.05 (2 * 4) = 2.4, f0 = p x*^2, A = 2 p x*
    const Zonotope R(vec({2.0}), Tensor({{0.1}}));
    const Interval P(vec({1.0}), vec({3.0}));
    const ParamLinearized L = test::quadratic().linearize(R, std::nullopt, P, 0.1);
    check(close(L.x_star, {2.4}) && close(L.f0.center(), {11.52}) &&
              close(L.f0.generators(), {5.76}) && close(L.A.center(), {9.6}) &&
              close(L.A.generators(), {4.8}),
          "affine in p: one generator per parameter");
    // f = p^2 x + p u at x = 1, u = 0 with a step near 0: df/dA over P is 2 p in [2, 6]
    const NonlinParamSys sys(
        [](const test::Exprs &x, const test::Exprs &u, const test::Exprs &p) {
            return test::Exprs{p[0] * p[0] * x[0] + p[0] * u[0]};
        },
        1, 1, 1);
    const Zonotope one(vec({1.0}), Tensor({{0.1}})), U(vec({0.0}), Tensor({{0.5}}));
    const ParamLinearized M = sys.linearize(one, U, P, 1e-12);
    check(close(M.A.center(), {4.0}) && close(M.A.generators(), {4.0, 2.0, 0.0}) &&
              close(M.B.center(), {2.0}) && close(M.B.generators(), {1.0}) &&
              close(M.f0.generators(), {4.0, 0.0, 2.0}),
          "not affine in p: the rests of A and f0 are further generators");
    // the values at the parameters: p^2 in the set of A, p^2 x in that of f0
    Rng rng(4);
    for (int k = 0; k < 30; ++k) {
        const double p = rng.uniform(1, 1.0, 3.0)[0];
        const Interval A = M.A.interval(), f0 = M.f0.interval();
        check(A.inf().item() <= p * p && p * p <= A.sup().item() + 1e-9 &&
                  f0.inf().item() <= p * p + 1e-9 && p * p <= f0.sup().item() + 1e-9,
              "p^2 is inside");
    }
    // errors
    check(test::raises([&] { sys.linearize(one, std::nullopt, P, 0.1); },
                       Error::dimension_mismatch) &&
              test::raises([&] { sys.linearize(one, U, Interval::unbounded(1), 0.1); },
                           Error::wrong_value) &&
              test::raises([&] { sys.linearize(one, U, P, 0.0); }, Error::wrong_value),
          "refused: no input set, unbounded parameters, no step size");
    // the same without the checks
    ChecksScope off(false);
    check(close(sys.linearize(one, U, P, 1e-12).A.center(), {4.0}), "valid with checks off");
    return test::finish("nonlin_param_sys linearize");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
