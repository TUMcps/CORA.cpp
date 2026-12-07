// test_linear_sys_dt_conform_options - the options of conform: costs, outliers, recursion, classes
//
// On CORA's pedestrian suite of the MATLAB reference: the "frob" cost and its factors (those the
// outputs see; any value of the others is optimal), and the costs of the recursions "alpha" and
// "unsico", agree with MATLAB CORA; on a suite of single time points with two outliers, the costs
// without outliers and with two by "rmse" agree too. Random rotations raise the cost and keep the
// sets conformant, and the seed fixes them; "greedy" and "search" drop the two outliers and reach a
// cost no higher than "rmse"; the sets of the result hold every measurement but the outliers; the
// classification sets hold a point of the true class of every label; wrong options are refused.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Laura Luetzow, Matthias Althoff
// CORA: contDynamics/@contDynamics/private/priv_conform_white.m
// CORA: contDynamics/@contDynamics/private/priv_conform_whiteCon.m
// CORA: contDynamics/@contDynamics/private/priv_conform_iterOD.m
// PROPERTY: contDynamics/@contDynamics/private/priv_conform_white.m
// PROPERTY: contDynamics/@contDynamics/private/priv_conform_whiteCon.m
// PROPERTY: contDynamics/@contDynamics/private/priv_conform_iterOD.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys_dt/conform_testing.h"
#include "cont_dynamics/linear_sys_dt/matlab_reference_conform_options.h"
#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/conformance.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/cont_dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

namespace ref = matlab_reference_conform_options;

/// The suite of 12 single time points of the reference, two of them (3 and 8) far off.
Trajectory aux_points_suite() {
    return Trajectory(Tensor::from_data(ref::B_u, {12, 1, 2}),
                      Tensor::from_data(ref::B_x0, {12, 1, 1, 4}),
                      Tensor::from_data(ref::B_y, {12, 1, 1, 2}), {}, 0.01);
}

/// The estimate of the points suite: R0 and U the unit boxes.
ReachProblem<> aux_points_estimate() {
    ReachProblem<> P;
    P.initial_set = Zonotope(Tensor::zeros({4}), Tensor::eye(4));
    P.input_set = Zonotope(Tensor::zeros({4}), Tensor::eye(4));
    return P;
}

/// The frobenius cost matches matlab cora.
void the_frobenius_cost_matches_matlab_cora(const std::string &b) {
    const LinearSysDT sys = test::conform::pedestrian();
    const Trajectory suite = test::conform::pedestrian_suite();
    for (const auto &[constraints, fval, p] :
         {std::tuple{"gen", ref::A_frob_gen_fval, ref::A_frob_gen_p},
          std::tuple{"half", ref::A_frob_half_fval, ref::A_frob_half_p}}) {
        const ConformResult r =
            sys.conform(suite, test::conform::estimate(4, 4),
                        alg::ConformWhite{.constraints = constraints, .cost = "frob"});
        check(test::close(r.cost.item(), fval, 1e-6 * fval),
              b + " " + constraints + ": the cost of MATLAB CORA, " +
                  std::to_string(r.cost.item()) + " vs " + std::to_string(fval));
        // the factors the outputs see (any value of the others is optimal, see the docstring)
        const std::vector<double> alpha = r.scaling.data();
        bool factors = true;
        for (const std::size_t i : {0, 1, 4, 7, 8, 9}) {
            factors = factors && std::abs(alpha[i] - p[i]) <= 1e-4;
        }
        check(factors, b + " " + constraints + ": the factors");
        check(sys.isconform(suite, r.sets, 1e-7).conform, b + " " + constraints + ": conformant");
    }
}

/// The recursion matches matlab cora.
void the_recursion_matches_matlab_cora(const std::string &b) {
    const LinearSysDT sys = test::conform::pedestrian();
    const Trajectory suite = test::conform::pedestrian_suite();
    const ConformResult r = sys.conform(suite, test::conform::estimate(4, 4),
                                        alg::ConformWhite{.constraints = "half",
                                                          .recursive = "alpha",
                                                          .batch_size = 1,
                                                          .forgetting = 0.9,
                                                          .forgetting_cost = 0.5});
    check(test::close(r.cost.item(), ref::A_rec_alpha_fval, 1e-6),
          b + ": the cost of 'alpha', " + std::to_string(r.cost.item()));
    const ConformResult u = sys.conform(suite, test::conform::estimate(4, 4),
                                        alg::ConformWhite{.constraints = "half",
                                                          .recursive = "unsico",
                                                          .batch_size = 1,
                                                          .forgetting_cost = 0.5,
                                                          .num_clusters = 1000});
    check(test::close(u.cost.item(), ref::A_rec_unsico_fval, 1e-6),
          b + ": the cost of 'unsico', " + std::to_string(u.cost.item()));
    // the last batch holds its measurements
    const Trajectory last(suite.u()->slice(0, 1, 2), suite.x()->slice(0, 1, 2),
                          suite.y()->slice(0, 1, 2), {}, 0.01);
    check(sys.isconform(last, u.sets, 1e-7).conform, b + ": the last batch is conformant");
}

/// The outliers match matlab cora and the searches.
void the_outliers_match_matlab_cora(const std::string &b) {
    const LinearSysDT sys = test::conform::pedestrian();
    const Trajectory suite = aux_points_suite();
    const ReachProblem<> P = aux_points_estimate();
    const ConformResult none = sys.conform(suite, P, alg::ConformWhite{.constraints = "gen"});
    check(test::close(none.cost.item(), ref::B_none_fval, 1e-6), b + ": the cost without");
    const ConformResult rmse =
        sys.conform(suite, P, alg::ConformWhite{.constraints = "gen", .num_outliers = 2});
    check(test::close(rmse.cost.item(), ref::B_rmse_fval, 1e-6),
          b + ": the cost of 'rmse', " + std::to_string(rmse.cost.item()));
    check(rmse.outliers == std::vector<int64_t>{3, 8}, b + ": the outliers of 'rmse'");
    // the searches find the same two, and the sets hold the others
    for (const std::string method : {"greedy", "search"}) {
        const ConformResult s = sys.conform(
            suite, P,
            alg::ConformWhite{.constraints = "gen", .num_outliers = 2, .outlier_method = method});
        check(s.cost.item() <= rmse.cost.item() + 1e-9, b + " " + method + ": no costlier");
        check(s.outliers == std::vector<int64_t>{3, 8}, b + " " + method + ": the outliers");
        const ConformCheck c = sys.isconform(suite, s.sets, 1e-7);
        const std::vector<double> inside = c.inside.data();
        bool others = true;
        for (int64_t m = 0; m < 12; ++m) {
            others = others && (m == 3 || m == 8 || inside[std::size_t(m)] > 0);
        }
        check(others, b + " " + method + ": the others are inside");
    }
}

/// Rotations raise the cost.
void rotations_raise_the_cost(const std::string &b) {
    const LinearSysDT sys = test::conform::pedestrian();
    const Trajectory suite = test::conform::pedestrian_suite();
    const ReachProblem<> P = test::conform::estimate(4, 4);
    const double plain = sys.conform(suite, P).cost.item();
    const ConformResult r = sys.conform(suite, P, alg::ConformWhite{.num_rotations = 3});
    check(r.cost.item() > plain, b + ": a higher cost");
    check(sys.isconform(suite, r.sets, 1e-7).conform, b + ": conformant");
    const ConformResult again = sys.conform(suite, P, alg::ConformWhite{.num_rotations = 3});
    check(test::close(again.cost.item(), r.cost.item(), 0), b + ": the seed fixes them");
}

/// Classes are reached.
void classes_are_reached(const std::string &b) {
    // one-hot labels of the two outputs: every set must hold a point of the true class
    const LinearSysDT sys = test::conform::pedestrian();
    const Trajectory data = aux_points_suite();
    std::vector<double> labels;
    for (int64_t m = 0; m < 12; ++m) {
        labels.push_back(m % 2 == 0 ? 1.0 : 0.0);
        labels.push_back(m % 2 == 0 ? 0.0 : 1.0);
    }
    const Trajectory suite(data.u(), data.x(), Tensor::from_data(labels, {12, 1, 1, 2}), {}, 0.01);
    for (const std::string constraints : {"gen", "half"}) {
        const ConformResult r =
            sys.conform(suite, aux_points_estimate(),
                        alg::ConformWhite{.constraints = constraints, .task = "class"});
        check(r.feasible, b + " " + constraints + ": feasible");
        // the output set C (x0 + R0) + D (u + U) reaches along e_true - e_other to >= 0
        const Tensor C = *sys.C(), D = *sys.D();
        const Zonotope &R0 = *r.sets.initial_set, &U = *r.sets.input_set;
        bool wins = true;
        for (int64_t m = 0; m < 12; ++m) {
            const int64_t t = m % 2 == 0 ? 0 : 1;
            const Tensor d =
                test::vec(t == 0 ? std::vector<double>{1, -1} : std::vector<double>{-1, 1})
                    .reshape(Shape{1, 2});
            const Tensor x0 = data.x()->slice(0, m, m + 1).reshape(Shape{4});
            const Tensor u = Tensor::concat(
                {data.u()->slice(0, m, m + 1).reshape(Shape{2}), Tensor::zeros({2})}, 0);
            // the support of the output set along d
            const Tensor center = C.matmul((x0 + R0.center()).reshape(Shape{4, 1})) +
                                  D.matmul((u + U.center()).reshape(Shape{4, 1}));
            const double reach =
                d.matmul(center).item() +
                d.matmul(C).matmul(R0.generators().matrix_transpose()).abs().sum().item() +
                d.matmul(D).matmul(U.generators().matrix_transpose()).abs().sum().item();
            wins = wins && reach >= -1e-7;
        }
        check(wins, b + " " + constraints + ": every set reaches its class");
    }
}

/// Wrong options are refused.
void wrong_options_are_refused(const std::string &b) {
    const LinearSysDT sys = test::conform::pedestrian();
    const Trajectory suite = test::conform::pedestrian_suite();
    const ReachProblem<> P = test::conform::estimate(4, 4);
    const auto refused = [&](const alg::ConformWhite &a, Error::Id id) {
        return test::raises([&] { sys.conform(suite, P, a); }, id);
    };
    check(refused({.cost = "l1"}, Error::wrong_value), b + ": the cost");
    check(refused({.task = "rank"}, Error::wrong_value), b + ": the task");
    check(refused({.outlier_method = "MILP"}, Error::wrong_value), b + ": MILP");
    check(refused({.recursive = "deep"}, Error::wrong_value), b + ": the recursion");
    check(refused({.constraints = "gen", .recursive = "unsico"}, Error::not_supported),
          b + ": 'unsico' needs the facets");
    check(refused({.cost = "frob", .recursive = "alpha"}, Error::not_supported),
          b + ": the recursion needs the interval norm");
    check(refused({.cost = "frob", .P = {1, 0, 0}}, Error::dimension_mismatch), b + ": P (p, p)");
    check(refused({.batch_size = 0}, Error::wrong_value), b + ": the batch size");
    // with the checks off a valid call is unchanged
    const double on = sys.conform(suite, P, alg::ConformWhite{.cost = "frob"}).cost.item();
    ChecksScope off(false);
    check(test::close(sys.conform(suite, P, alg::ConformWhite{.cost = "frob"}).cost.item(), on, 0),
          b + ": the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_frobenius_cost_matches_matlab_cora(b);
        the_recursion_matches_matlab_cora(b);
        the_outliers_match_matlab_cora(b);
        rotations_raise_the_cost(b);
        classes_are_reached(b);
        wrong_options_are_refused(b);
    });
    return test::finish("linearSysDT conform options");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
