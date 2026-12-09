// test_nonlinear_sys_dt_conform - nonlinearSysDT conform: MATLAB CORA and properties
//
// On the pendulum of the reference: the cost and the factors of "gen" and "half", the cost of the
// classification task, and the costs with two outliers by "search", "greedy" and "rmse" agree with
// MATLAB CORA. A linear system written as a nonlinearSysDT has, per test case, the cost of
// linearSysDT's conform with the centers fixed; the measurements lie in the reachable output sets
// of the linearization with the result; random convex combinations of the realizations (seeded)
// leave the cost; a disturbance and a noise set enter; wrong problems are refused.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Laura Luetzow
// CORA: contDynamics/@contDynamics/conform.m
// PROPERTY: contDynamics/@contDynamics/conform.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlinear_sys_dt/conform_testing.h"
#include "cont_dynamics/nonlinear_sys_dt/matlab_reference_conform.h"
#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/conformance.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/cont_dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

namespace ref = matlab_reference_conform;
namespace nc = test::nonlinear_conform;

/// Matches matlab cora.
void matches_matlab_cora(const std::string &b) {
    const NonlinearSysDT sys = nc::pendulum();
    for (const auto &[constraints, fval, p] :
         {std::tuple{"gen", ref::D_gen_fval, ref::D_gen_p},
          std::tuple{"half", ref::D_half_fval, ref::D_half_p}}) {
        const ConformResult r =
            sys.conform(nc::suite(), nc::estimate(), alg::ConformWhite{.constraints = constraints});
        check(test::close(r.cost.item(), fval, 1e-6),
              b + " " + constraints + ": the cost, " + std::to_string(r.cost.item()));
        check(test::close(r.scaling, p, 1e-6), b + " " + constraints + ": the factors");
    }
    // the classes of single time points
    const Trajectory labels = nc::points(ref::C_u, ref::C_x0, ref::C_labels, 6);
    for (const auto &[constraints, fval] :
         {std::pair{"gen", ref::C_class_gen_fval}, std::pair{"half", ref::C_class_half_fval}}) {
        const ConformResult r = sys.conform(
            labels, nc::estimate(), alg::ConformWhite{.constraints = constraints, .task = "class"});
        check(test::close(r.cost.item(), fval, 1e-6), b + " " + constraints +
                                                          ": the cost of the classes, " +
                                                          std::to_string(r.cost.item()));
    }
    // two outliers among single time points
    const Trajectory points = nc::points(ref::G_u, ref::G_x0, ref::G_y, 10);
    for (const auto &[method, fval] :
         {std::pair{"search", ref::G_search_fval}, std::pair{"greedy", ref::G_searchG_fval},
          std::pair{"rmse", ref::G_RMSE_fval}}) {
        const ConformResult r = sys.conform(
            points, nc::estimate(),
            alg::ConformWhite{.constraints = "half", .num_outliers = 2, .outlier_method = method});
        check(test::close(r.cost.item(), fval, 1e-6),
              b + " " + method + ": the cost with outliers, " + std::to_string(r.cost.item()));
        check(r.outliers == std::vector<int64_t>{2, 7}, b + " " + method + ": the outliers");
    }
}

/// A linear system has the linear cost.
void a_linear_system_has_the_linear_cost(const std::string &b) {
    const NonlinearSysDT nl(
        [](const std::vector<Expr> &x, const std::vector<Expr> &u) {
            return std::vector<Expr>{0.9 * x[0] + 0.1 * x[1] + 0.2 * u[0],
                                     -0.2 * x[0] + 0.8 * x[1]};
        },
        2, 1, 0.1);
    const LinearSysDT lin(Tensor({{0.9, 0.1}, {-0.2, 0.8}}), Tensor({{0.2}, {0.0}}), std::nullopt,
                          std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
                          0.1);
    // the outputs of the linear system from the initial states of the suite
    const Trajectory suite(nc::suite().u(), nc::suite().x(),
                           lin.simulate(Tensor({{0.5, -0.1}, {0.2, 0.3}}), 0.4,
                                        Tensor::from_data(ref::D_suite_u, {2, 5, 1}))
                               .y(),
                           {}, 0.1);
    for (const std::string constraints : {"gen", "half"}) {
        const double a =
            nl.conform(suite, nc::estimate(), alg::ConformWhite{.constraints = constraints})
                .cost.item();
        const double l = lin.conform(suite, nc::estimate(),
                                     alg::ConformWhite{.constraints = constraints, .cp_lim = 0})
                             .cost.item();
        // CORA sums the cost over the linearizations, one per test case (two here)
        check(test::close(a, 2 * l, 1e-9),
              b + " " + constraints + ": twice the cost of linearSysDT");
    }
}

/// The measurements lie in the sets.
void the_measurements_lie_in_the_sets(const std::string &b) {
    // the deviations lie in the output sets of the linearization: C_k R0 + sum_j D_kj U
    const NonlinearSysDT sys = nc::pendulum();
    const Trajectory suite = nc::suite();
    const ConformResult r = sys.conform(suite, nc::estimate());
    bool inside = true;
    for (int64_t m = 0; m < 2; ++m) {
        const Tensor x0 = suite.x()->slice(0, m, m + 1).reshape(Shape{2});
        const Tensor u = suite.u()->slice(0, m, m + 1).reshape(Shape{5, 1});
        const GeneralOutputModel G = sys.general_output_model(5, x0, u);
        for (int64_t k = 0; k < 5; ++k) {
            const Tensor Ck = G.C.slice(0, k, k + 1).squeeze(0);
            std::vector<Tensor> gens{
                Ck.matmul(r.sets.initial_set->generators().matrix_transpose())};
            for (int64_t j = 0; j <= k; ++j) {
                gens.push_back(G.D.slice(0, k, k + 1)
                                   .slice(1, j, j + 1)
                                   .reshape(Shape{2, 1})
                                   .matmul(r.sets.input_set->generators().matrix_transpose()));
            }
            // the output set at k and the deviations of the test case
            const Zonotope Y(test::vec({0, 0}), Tensor::concat(gens, 1).matrix_transpose());
            const Tensor dev =
                r.deviations.slice(0, m, m + 1).slice(2, k, k + 1).reshape(Shape{3, 2});
            inside = inside && Y.contains(dev, "exact", 1e-7).all();
        }
    }
    check(inside, b + ": every measurement in its set");
    // a disturbance and a noise set are scaled too
    ReachProblem<> P = nc::estimate();
    P.disturbance_set = Zonotope(Tensor::zeros({2}), Tensor::eye(2) * 0.1);
    P.noise_set = Zonotope(Tensor::zeros({2}), Tensor::eye(2) * 0.1);
    const ConformResult w = sys.conform(suite, P);
    check(w.feasible && w.sets.disturbance_set && w.sets.noise_set, b + ": W and V are scaled");
    check(w.cost.item() <= r.cost.item() + 1e-9, b + ": more sets, no higher cost");
}

/// The suite with `extra` more realizations per test case, random convex combinations of its own
/// (their deviations are convex combinations too: inside every convex set that holds the others).
Trajectory aux_with_combinations(const Trajectory &T, int64_t extra) {
    Rng rng(4);
    const Tensor y = *T.y();
    const int64_t S = y.shape()[1];
    std::vector<Tensor> parts{y};
    for (int64_t e = 0; e < extra; ++e) {
        std::vector<double> w(static_cast<std::size_t>(S));
        rng.uniform(w.data(), w.size(), 0.0, 1.0);
        double sum = 0;
        for (const double v : w) {
            sum += v;
        }
        for (double &v : w) {
            v /= sum;
        }
        parts.push_back(y.multiply(Tensor::like(y, w, {1, S, 1, 1})).sum(1, true));
    }
    return Trajectory(T.u(), T.x(), Tensor::concat(parts, 1), {}, T.time_step());
}

/// Combinations cost nothing.
void combinations_cost_nothing(const std::string &b) {
    const NonlinearSysDT sys = nc::pendulum();
    for (const std::string constraints : {"gen", "half"}) {
        const alg::ConformWhite a{.constraints = constraints};
        const double plain = sys.conform(nc::suite(), nc::estimate(), a).cost.item();
        const double more =
            sys.conform(aux_with_combinations(nc::suite(), 4), nc::estimate(), a).cost.item();
        check(test::close(more, plain, 1e-7 * (1 + plain)), b + " " + constraints + ": same cost");
    }
}

/// Wrong problems are refused.
void wrong_problems_are_refused(const std::string &b) {
    const NonlinearSysDT sys = nc::pendulum();
    ReachProblem<> P = nc::estimate();
    P.disturbance_set = Zonotope(Tensor::zeros({3}), Tensor::eye(3));
    check(test::raises([&] { sys.conform(nc::suite(), P); }, Error::dimension_mismatch),
          b + ": W has n components");
    ReachProblem<> Q = nc::estimate();
    Q.initial_set = std::nullopt;
    check(test::raises([&] { sys.conform(nc::suite(), Q); }, Error::dimension_mismatch),
          b + ": R0 is required");
    const double on = sys.conform(nc::suite(), nc::estimate()).cost.item();
    ChecksScope off(false);
    check(test::close(sys.conform(nc::suite(), nc::estimate()).cost.item(), on, 0),
          b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        matches_matlab_cora(b);
        a_linear_system_has_the_linear_cost(b);
        the_measurements_lie_in_the_sets(b);
        combinations_cost_nothing(b);
        wrong_problems_are_refused(b);
    });
    return test::finish("nonlinearSysDT conform");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
