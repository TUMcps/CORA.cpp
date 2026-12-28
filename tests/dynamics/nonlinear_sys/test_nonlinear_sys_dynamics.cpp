// test_nonlinear_sys_dynamics - nonlinearSys dynamics on batches, and the checks of its points
//
// Property: f on a batch of points is f at each point (an input given once serves every point),
// the enclosure of f over a box holds f at every point of the box, and a point or an input of the
// wrong dimension is refused, by the dynamics and by the enclosures over boxes.

// Authors:       Claude Sonnet 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: contDynamics/@nonlinearSys/nonlinearSys.m
// PROPERTY: coracpp/nonlinearSys/derivative_evaluation
// PROPERTY: coracpp/nonlinearSys/enclosure
// CORA: contDynamics/@nonlinearSys/getfcn.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/runge_kutta4.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::tensor;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// f(x, u) = (x0 x1 + u, sin x0).
NonlinearSys aux_system() {
    return NonlinearSys(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{x[0] * x[1] + u[0], sin(x[0])};
        },
        2, 1);
}

/// f on a batch of points, with the input of each point or one input for all, is f at each point.
void a_batch_is_its_points(const std::string &b) {
    const NonlinearSys sys = aux_system();
    const Tensor X = Tensor({{1.0, 2.0}, {-0.5, 0.3}, {0.2, -1.0}});
    const Tensor U = Tensor({{0.5}, {-1.0}, {0.25}});
    const Tensor all = sys.dynamics(X, U);
    check(all.shape() == Shape{3, 2}, b + ": a row per point");
    for (int64_t k = 0; k < 3; ++k) {
        const Tensor one =
            sys.dynamics(X.slice(0, k, k + 1).squeeze(0), U.slice(0, k, k + 1).squeeze(0));
        check(test::close(all.slice(0, k, k + 1).squeeze(0), one.data()),
              b + ": point " + std::to_string(k));
    }
    // the same input for every point
    const Tensor shared = sys.dynamics(X, test::vec({0.5}));
    const Tensor repeated = sys.dynamics(X, Tensor({{0.5}, {0.5}, {0.5}}));
    check(test::close(shared, repeated.data()), b + ": one input serves every point");
}

/// The enclosure over a box holds f at every sampled point of the box.
void the_enclosure_holds_f(const std::string &b) {
    const NonlinearSys sys = aux_system();
    const Range x(test::column({0.0, 1.0}), test::column({1.0, 2.0})),
        u(test::column({0.0}), test::column({1.0}));
    const Range e = sys.enclosure(x, u);
    Rng rng(5);
    std::vector<double> r(150);
    rng.uniform(r.data(), r.size(), 0.0, 1.0);
    bool holds = true;
    for (std::size_t s = 0; s < 50; ++s) {
        const double x0 = r[3 * s], x1 = 1.0 + r[3 * s + 1], u0 = r[3 * s + 2];
        const std::vector<double> f = sys.dynamics(test::vec({x0, x1}), test::vec({u0})).data();
        const std::vector<double> lo = e.lo.data(), hi = e.hi.data();
        for (int i = 0; i < 2; ++i) {
            holds = holds && f[std::size_t(i)] >= lo[std::size_t(i)] - 1e-12 &&
                    f[std::size_t(i)] <= hi[std::size_t(i)] + 1e-12;
        }
    }
    check(holds, b + ": the enclosure holds f at the sampled points");
}

/// A point or an input of the wrong dimension is refused.
void wrong_points_are_refused(const std::string &b) {
    const NonlinearSys sys = aux_system();
    const Tensor x = test::vec({1.0, 2.0}), u = test::vec({0.5});
    check(test::raises([&] { sys.dynamics(test::vec({1.0, 2.0, 3.0}), u); },
                       Error::dimension_mismatch),
          b + ": a point of the wrong dimension");
    check(test::raises([&] { sys.dynamics(x); }, Error::dimension_mismatch),
          b + ": the input missing");
    check(test::raises([&] { sys.dynamics(x, test::vec({0.5, 0.5})); }, Error::dimension_mismatch),
          b + ": an input of the wrong dimension");
    const Range box(test::column({0.0, 1.0}), test::column({1.0, 2.0}));
    check(test::raises([&] { sys.enclosure(box); }, Error::dimension_mismatch),
          b + ": the enclosure without its input");
    const Range wide(test::column({0.0, 1.0, 2.0}), test::column({1.0, 2.0, 3.0}));
    const Range input(test::column({0.0}), test::column({1.0}));
    check(test::raises([&] { sys.enclosure(wide, input); }, Error::dimension_mismatch),
          b + ": the enclosure over a box of the wrong dimension");
    // simulate, which evaluates f on columns, refuses a start of the wrong dimension
    check(test::raises(
              [&] {
                  sys.simulate({.initial_state = Tensor({{1.0, 2.0, 3.0}}), .t_final = 0.1},
                               alg::RungeKutta4{.time_step = 0.1});
              },
              Error::not_supported),
          b + ": simulate from a point of the wrong dimension");
    // with the checks off, the same call is not refused here
    ChecksScope off(false);
    check(test::close(sys.dynamics(x, u), {2.5, std::sin(1.0)}), b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        a_batch_is_its_points(b);
        the_enclosure_holds_f(b);
        wrong_points_are_refused(b);
    });
    return test::finish("nonlinearSys dynamics");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
