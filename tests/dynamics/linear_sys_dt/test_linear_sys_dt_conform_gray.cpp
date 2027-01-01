// test_linear_sys_dt_conform_gray - grey-box conformance of the centers of R0 and U
//
// The measurements are the outputs of x+ = 0.5 x + u from x0 = 2 with u = 1. From sets around 0 the
// centers are moved, and the synthesis at them contains the data with less cost than at the start.

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@contDynamics/private/priv_conform_gray.m
// PROPERTY: contDynamics/@contDynamics/private/priv_conform_gray.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/conformance.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys_dt/conform_gray.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// One case, one realization, K time points of the states x and inputs u.
Trajectory aux_suite(const std::vector<double> &x0s, double u) {
    const int64_t K = 5;
    std::vector<double> x, us;
    for (const double x0 : x0s) {
        double s = x0;
        for (int64_t k = 0; k < K; ++k) {
            x.push_back(s);
            us.push_back(u);
            s = 0.5 * s + u;
        }
    }
    const auto M = static_cast<int64_t>(x0s.size());
    const Tensor X = test::vec(x).reshape(Shape{M, 1, K, 1});
    return Trajectory(test::vec(us).reshape(Shape{M, K, 1}), X, X, {}, 1.0);
}

void the_centers_move_to_the_data(const std::string &b) {
    const LinearSysDT sys(Tensor({{0.5}}), Tensor({{1.0}}), std::nullopt, std::nullopt,
                          std::nullopt, std::nullopt, std::nullopt, std::nullopt, 1.0);
    const Trajectory suite = aux_suite({0.0, 0.0}, 1.0);
    // the measured states start at 0; the deviation of the inputs is what the sets must learn
    const ReachProblem<> problem{.initial_set = Zonotope(test::vec({0.0}), Tensor({{0.1}})),
                                 .input_set = Zonotope(test::vec({-1.0}), Tensor({{0.1}})),
                                 .t_final = 4.0};
    const ConformResult white = sys.conform(suite, problem);
    for (const char *type : {"graySim", "graySeq", "grayLS"}) {
        const ConformGrayResult r = conform_gray(sys, suite, problem, {.type = type});
        const std::string t = b + ": " + type;
        check(r.p.size() == 2 && r.evaluations > 1, t + " searches two centers");
        check(r.result.feasible && r.result.cost.item() <= white.cost.item() + 1e-9,
              t + " costs no more than at the start");
        check(sys.isconform(suite, r.result.sets).conform, t + " holds the data");
    }
    // the checks off give the same parameters
    {
        const ChecksScope off(false);
        const ConformGrayResult r = conform_gray(sys, suite, problem, {.type = "grayLS"});
        check(r.result.feasible, b + ": checks off");
    }
    // the parameters stay within cp_lim
    const ConformGrayResult limited =
        conform_gray(sys, suite, problem, {.type = "graySeq", .cp_lim = 0.25});
    check(limited.p[1] <= -0.75 + 1e-12 && limited.p[0] <= 0.25 + 1e-12, b + ": within cp_lim");
    check(test::raises([&] { conform_gray(sys, suite, problem, {.type = "grayXY"}); },
                       Error::wrong_value),
          b + ": unknown type");
    check(test::raises([&] { conform_gray(sys, suite, problem, {.p0 = std::vector<double>{0.0}}); },
                       Error::wrong_value),
          b + ": p0 without set_p");
}

/// Random initial states and inputs: the sets of every type hold the data.
void random_data_is_held(const std::string &b) {
    const LinearSysDT sys(Tensor({{0.5}}), Tensor({{1.0}}), std::nullopt, std::nullopt,
                          std::nullopt, std::nullopt, std::nullopt, std::nullopt, 1.0);
    Rng rng(4);
    const ReachProblem<> problem{.initial_set = Zonotope(test::vec({0.0}), Tensor({{0.5}})),
                                 .input_set = Zonotope(test::vec({0.0}), Tensor({{0.5}})),
                                 .t_final = 4.0};
    for (int trial = 0; trial < 3; ++trial) {
        const Trajectory suite =
            aux_suite(rng.uniform(std::size_t{3}, -0.4, 0.4), rng.uniform(-1.0, 1.0));
        for (const char *type : {"graySim", "graySeq", "grayLS"}) {
            const ConformGrayResult r = conform_gray(sys, suite, problem, {.type = type});
            check(r.result.feasible && sys.isconform(suite, r.result.sets).conform,
                  b + ": random data, " + type);
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_centers_move_to_the_data(b);
        random_data_is_held(b);
    });
    return test::finish("linear_sys_dt conform_gray");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
