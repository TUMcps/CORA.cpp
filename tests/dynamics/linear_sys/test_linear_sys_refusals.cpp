// test_linear_sys_refusals - the inputs that LinearSys refuses, and the discretization without B
//
// The constructors refuse matrices of the wrong shape with wrong_input_in_constructor, the backward
// algorithm refuses time intervals with an outer approximation, linear_sys_dt a batch and a step
// that is not positive; verify refuses the specifications it cannot decide. Without an input matrix
// the discrete-time system is e^{A dt}.

// Authors:       Claude Sonnet 5.5
// Written:       21-December-2026
// Last update:   21-December-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/backward_problem.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "spec_testing.h"
#include "testing.h"

#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;
using test::check;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The constructors refuse a B or C of the wrong shape and an A that is not square.
void constructors() {
    const Tensor A({{-1.0, 0.0}, {0.0, -2.0}});
    check(raises([&] { LinearSys(A, Tensor({1.0, 1.0})); }, Error::wrong_input_in_constructor),
          "B of one dimension");
    check(raises([&] { LinearSys(A, Tensor({{1.0}, {1.0}, {1.0}})); },
                 Error::wrong_input_in_constructor),
          "B with the wrong number of rows");
    check(raises([&] { LinearSys(A, Tensor({{1.0}, {1.0}}), Tensor({{1.0, 0.0, 0.0}})); },
                 Error::wrong_input_in_constructor),
          "C with the wrong number of columns");
    // a non-square A, with and without B
    check(raises([&] { LinearSys(Tensor({{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}})); },
                 Error::wrong_input_in_constructor),
          "A that is not square");
    check(
        raises(
            [&] { LinearSys(Tensor({{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}}), Tensor({{1.0}, {1.0}})); },
            Error::wrong_input_in_constructor),
        "A that is not square, with B");
    const SparseMatrix wide(2, 3, {0, 1}, {0, 1}, {1.0, 1.0});
    check(
        raises([&] { LinearSys(wide, Tensor({{1.0}, {1.0}})); }, Error::wrong_input_in_constructor),
        "a sparse A that is not square");
}

/// The time intervals of the backward algorithm have an inner approximation only.
void backward_intervals() {
    check(raises(
              [] {
                  validate_options(alg::BackwardEa{
                      .time_step = 0.01, .approximation = "outer", .time = "interval"});
              },
              Error::not_supported),
          "backward_ea: interval with an outer approximation");
    validate_options(
        alg::BackwardEa{.time_step = 0.01, .approximation = "inner", .time = "interval"});
    validate_options(alg::BackwardEa{.time_step = 0.01, .approximation = "outer", .time = "point"});
}

/// The discrete-time system: a batch and a step that is not positive are refused; without B it is
/// e^{A dt}, and with B it is the same A_d.
void discretization() {
    const Tensor A({{-1.0, 2.0}, {-2.0, -1.0}});
    const LinearSys without(A);
    const LinearSysDT dt = without.linear_sys_dt(0.1);
    check(test::close(dt.A(), (A * 0.1).expm(), 0.0), "without B: A_d = e^{A dt}");
    check(!dt.B().has_value(), "without B: no input matrix");
    const LinearSys with(A, Tensor({{0.0}, {1.0}}));
    check(test::close(with.linear_sys_dt(0.1).A(), dt.A(), 1e-12), "with B: the same A_d");
    check(raises([&] { without.linear_sys_dt(0.0); }, Error::wrong_value), "step 0");
    check(raises([&] { without.linear_sys_dt(-1.0); }, Error::wrong_value), "a negative step");
    const LinearSys batch(Tensor::stack({A, A}, 0));
    check(raises([&] { batch.linear_sys_dt(0.1); }, Error::not_supported), "a batch of systems");
}

/// verify refuses the specifications it cannot decide: custom ones, invariants, sets that are not
/// polytopes, polytopes without constraints.
void specifications() {
    const LinearSys sys(Tensor({{-1.0, 0.0}, {0.0, -2.0}}), Tensor({{0.0}, {0.0}}));
    const ReachProblem<> problem{Zonotope(test::vec({1.0, 1.0}), Tensor({{0.1, 0.0}, {0.0, 0.1}})),
                                 Zonotope(test::vec({0.0}), Tensor({{0.0}})), 1.0};
    const auto refuses = [&](const Specification &spec, Error::Id id, const char *what) {
        check(raises([&] { (void)sys.verify(problem, {spec}, alg::ReachAvoidZonotope{}); }, id),
              what);
    };
    refuses(Specification::custom([](const ContSet &) { return true; }), Error::not_supported,
            "a custom specification");
    refuses(Specification::invariant(test::halfspace(test::column({1.0, 0.0}), 5.0)),
            Error::not_supported, "an invariant");
    refuses(Specification::safe_set(Zonotope(test::vec({0.0, 0.0}), Tensor::eye(2))),
            Error::not_supported, "a set that is not a polytope");
    refuses(Specification::safe_set(Polytope(Tensor::zeros({0, 2}), Tensor::zeros({0}))),
            Error::wrong_value, "a polytope without constraints");
}

/// The problems name their fields as Python's keywords, one per member.
void problem_fields() {
    const std::vector<std::string> backward = {"target_set", "input_set", "disturbance_set",
                                               "t_final"};
    check(field_names<BackwardProblem>() == backward, "the fields of BackwardProblem");
    const std::vector<std::string> simulation = {"initial_state", "input",       "t_final",
                                                 "with_output",   "disturbance", "noise"};
    check(field_names<SimulationProblem>() == simulation, "the fields of SimulationProblem");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    constructors();
    backward_intervals();
    discretization();
    specifications();
    problem_fields();
    return test::finish("linear_sys refusals");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
