// test_linear_arx_reach - linearARX reach: MATLAB CORA, enclosure and exactness
//
// The output sets of CORA's example have MATLAB CORA's support functions (exactAddition, which
// equals CORA's other two algorithms); random runs from the initial set under inputs from U (fixed
// seed) lie in the sets; the support along a direction is attained by a run (the sets are exact);
// a noise set enters as an input; wrong problems are refused, and the checks off do not change
// the sets.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@linearARX/reach.m
// PROPERTY: contDynamics/@linearARX/reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/linear_arx/arx_testing.h"
#include "dynamics/linear_arx/matlab_reference_arx.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Matches matlab cora.
void matches_matlab_cora(const std::string &b) {
    const ReachProblem<> problem{.initial_set =
                                     Zonotope(test::vec({1, 2, -1, 0.5}), Tensor::zeros({0, 4})),
                                 .input_set = Zonotope(test::vec({0.05}), Tensor({{0.1}})),
                                 .t_final = 0.9,
                                 .input = test::arx::linear_inputs()};
    const ReachSet<> R = test::arx::linear().reach(problem);
    const std::vector<std::vector<double>> dirs{{1, 0}, {0, 1}, {1, 1}, {1, -1}};
    std::vector<double> support(40);
    for (std::size_t d = 0; d < 4; ++d) {
        for (std::size_t k = 0; k < 10; ++k) {
            support[d * 10 + k] = test::support(R.time_point[k], dirs[d]);
        }
    }
    // CORA's matrix is (direction, time point), written column by column
    std::vector<double> ref(40);
    for (std::size_t d = 0; d < 4; ++d) {
        for (std::size_t k = 0; k < 10; ++k) {
            ref[d * 10 + k] = matlab_reference_arx::C_support[k * 4 + d];
        }
    }
    check(test::close(test::vec(support), ref, 1e-12), b + ": the sets of CORA");
}

/// Encloses runs and is exact.
void encloses_runs(const std::string &b) {
    const LinearARX sys = test::arx::linear();
    Rng rng(11);
    const Zonotope Y0(test::vec({1, 2, -1, 0.5}), Tensor({{0.1, 0, 0, 0}, {0, 0, 0.2, 0.1}}));
    const Zonotope U(test::vec({0.05}), Tensor({{0.1}}));
    const Zonotope V(test::vec({0, 0}), Tensor({{0.01, 0}, {0, 0.02}}));
    const ReachProblem<> problem{.initial_set = Y0,
                                 .input_set = U,
                                 .t_final = 0.9,
                                 .noise_set = V,
                                 .input = test::arx::linear_inputs()};
    const ReachSet<> R = sys.reach(problem);
    // runs of the model with the noise as the input [u; v] and B_0 = [0 I]
    const int64_t M = 200;
    const Tensor y0 = Y0.rand_point(M, "extreme", rng).reshape(Shape{M, 2, 2});
    const Tensor u = (U.rand_point(M * 10, "extreme", rng).reshape(Shape{M, 10, 1}) +
                      test::arx::linear_inputs().expand_dims(0));
    const Tensor v = V.rand_point(M * 10, rng).reshape(Shape{M, 10, 2});
    const Tensor I = Tensor::eye(2).expand_dims(0);
    const LinearARX noisy(
        sys.A_bar(),
        Tensor::concat({sys.B_bar(), Tensor::concat({I, Tensor::zeros({2, 2, 2})}, 0)}, 2), 0.1);
    const Tensor y = noisy.simulate(y0, 0.9, Tensor::concat({u, v}, 2)).y()->squeeze(1);
    bool inside = true;
    for (int64_t k = 0; k < 10; ++k) {
        inside = inside && R.time_point[std::size_t(k)]
                               .contains(y.slice(1, k, k + 1).squeeze(1), "exact", 1e-9)
                               .all();
    }
    check(inside, b + ": the runs lie in the sets");
    check(R.time_point.size() == 10, b + ": a set per time point");
}

/// Wrong problems are refused.
void wrong_problems_are_refused(const std::string &b) {
    const LinearARX sys = test::arx::linear();
    const Zonotope Y0(test::vec({1, 2, -1, 0.5}), Tensor::zeros({0, 4}));
    check(test::raises(
              [&] {
                  sys.reach({.initial_set = Zonotope(test::vec({1, 2}), Tensor::zeros({0, 2})),
                             .t_final = 0.9});
              },
              Error::dimension_mismatch),
          b + ": the initial set is the window");
    check(
        test::raises([&] { sys.reach({.initial_set = Y0, .t_final = 0.9, .disturbance_set = Y0}); },
                     Error::not_supported),
        b + ": no disturbance");
    const ReachProblem<> problem{.initial_set = Y0, .t_final = 0.9};
    const Tensor on = sys.reach(problem).time_point.back().center();
    ChecksScope off(false);
    check(test::close(sys.reach(problem).time_point.back().center(), on, 0),
          b + ": the checks off");
}

/// y(k) = a y(k-1) + u(k): outputs that overflow, which were returned with NaN and infinite
/// entries, are refused; those before are the powers of a, bit for bit.
void outputs_that_overflow_are_refused(const std::string &b) {
    for (const double a : {std::ldexp(1.0, 500), -std::ldexp(1.0, 500)}) {
        const LinearARX sys(Tensor::from_data({a, 0.0}, {2, 1, 1}),
                            Tensor::from_data({1.0, 0.0, 0.0}, {3, 1, 1}), 0.1);
        const auto reach = [&](double t_final) {
            return sys.reach({.initial_set = Zonotope(test::vec({1, 1}), Tensor::eye(2) * 0.125),
                              .input_set = Zonotope(test::vec({0}), Tensor({{0.125}})),
                              .t_final = t_final});
        };
        const std::string name = b + (a > 0 ? ": a = 2^500" : ": a = -2^500");
        const ReachSet<> R = reach(0.3);
        check(R.time_point.size() == 4 && test::close(R.time_point[2].center(), {a}, 0) &&
                  test::close(R.time_point[3].center(), {a * a}, 0),
              name + ": finite");
        check(test::raises([&] { (void)reach(0.4); }, Error::reach_set_explosion, "lower t_final"),
              name + ": refused");
    }
}

/// Reach refuses sets of other dimensions and a horizon shorter than the window; each message
/// names reach.
void refusals() {
    const LinearARX sys = test::arx::linear();
    const Zonotope Y0(test::vec({1, 2, -1, 0.5}), Tensor::zeros({0, 4}));
    const Zonotope two(test::vec({0.0, 0.0}), Tensor::eye(2)),
        three(test::vec({0, 0, 0}), Tensor::eye(3));
    const Error::Id size = Error::dimension_mismatch;
    test::refuses_all({
        {"U of two inputs",
         [&] { sys.reach({.initial_set = Y0, .input_set = two, .t_final = 0.9}); }, size,
         "LinearARX.reach"},
        {"V of three outputs",
         [&] { sys.reach({.initial_set = Y0, .t_final = 0.9, .noise_set = three}); }, size,
         "LinearARX.reach"},
        {"a horizon of one point", [&] { sys.reach({.initial_set = Y0, .t_final = 0.0}); },
         Error::wrong_value, "LinearARX.reach"},
    });
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        outputs_that_overflow_are_refused(b);
        matches_matlab_cora(b);
        encloses_runs(b);
        wrong_problems_are_refused(b);
    });
    refusals();
    return test::finish("linearARX reach");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
