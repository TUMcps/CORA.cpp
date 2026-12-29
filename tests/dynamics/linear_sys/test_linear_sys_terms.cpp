// test_linear_sys_terms - the class with all terms, and the operations of one step
//
// The constructors with their size checks, equality, the printed code, the vector field, the flow
// and the conversions, each against numbers worked out by hand.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@contDynamics/contDynamics.m
// CORA: contDynamics/@linearSys/linearSys.m
// CORA: contDynamics/@linearSys/linearSysDT.m
// CORA: contDynamics/@linearSysDT/linearSys.m
// CORA: contDynamics/@linearSys/nonlinearSys.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

const std::optional<Tensor> none;

Zonotope box(const std::vector<double> &lo, const std::vector<double> &hi) {
    return Interval(test::vec(lo), test::vec(hi)).zonotope();
}

/// Two states, one input, two disturbances, one output, one noise.
LinearSys full() {
    return LinearSys(Tensor({{-1.0, 0.5}, {0.0, -2.0}}), Tensor({{1.0}, {2.0}}),
                     test::vec({0.25, -0.5}), Tensor({{1.0, 3.0}}), Tensor({{0.5}}),
                     test::vec({7.0}), Tensor({{1.0, 0.0}, {0.0, 0.1}}), Tensor({{2.0}}));
}

void the_terms(const std::string &b) {
    const LinearSys sys = full();
    check(sys.dim() == 2 && sys.input_dim() == 1 && sys.output_dim() == 1 &&
              sys.disturbance_dim() == 2 && sys.noise_dim() == 1,
          b + ": the dimensions");
    // a column is an offset too; D alone gives the inputs
    const LinearSys column(Tensor({{-1.0}}), none, Tensor({{3.0}}), none, Tensor({{1.0, 2.0}}));
    check(column.c()->shape() == Shape{1} && column.input_dim() == 2,
          b + ": c as a column, D alone");
    // the old constructors have none of them
    const LinearSys old(Tensor({{-1.0}}), Tensor({{1.0}}), Tensor({{2.0}}));
    check(!old.c() && !old.D() && !old.k() && !old.E() && !old.F() && old.C(), b + ": A, B, C");
    // a sparse A
    const LinearSys sparse(SparseMatrix::from_dense(sys.A()), *sys.B(), sys.c(), sys.C(), sys.D(),
                           sys.k(), sys.E(), sys.F());
    check(sparse == sys, b + ": the same with a sparse A");
}

void wrong_sizes(const std::string &b) {
    const Tensor A({{-1.0, 0.0}, {0.0, -1.0}}), B({{1.0}, {1.0}}), C({{1.0, 0.0}});
    const Tensor row({{1.0, 2.0, 3.0}}), three = test::vec({1.0, 2.0, 3.0});
    const auto refused = [&](const std::string &what, const auto &build, const std::string &text) {
        check(test::raises([&] { (void)build(); }, Error::wrong_input_in_constructor, text),
              b + ": " + what);
    };
    // each term with a wrong number of rows or columns
    refused("c", [&] { return LinearSys(A, B, three, C); }, "offset c");
    refused("D rows", [&] { return LinearSys(A, B, none, C, A); }, "D must be");
    refused("D columns", [&] { return LinearSys(A, B, none, C, row); }, "columns of B");
    refused("k", [&] { return LinearSys(A, B, none, C, none, three); }, "offset k");
    // the disturbance and the noise
    refused("E", [&] { return LinearSys(A, B, none, C, none, none, row); }, "E must be");
    refused("F", [&] { return LinearSys(A, B, none, C, none, none, none, A); }, "F must be");
    // with three arguments the third is C
    refused(
        "c in the place of C", [&] { return LinearSys(A, B, test::vec({1.0, 1.0})); },
        "an argument of its own");
}

void equality_and_code(const std::string &b) {
    const LinearSys sys = full();
    const Tensor A({{-1.0}}), B({{1.0}});
    check(sys == full(), b + ": equal");
    check(LinearSys(A, B) == LinearSys(A, B, test::vec({0.0}), none), b + ": no offset is zero");
    check(LinearSys(A, B) != LinearSys(A, B, test::vec({1.0}), none), b + ": another offset");
    check(LinearSys(A, B) != LinearSys(A, B, none, none, none, none, B), b + ": a disturbance");
    // with three arguments the third is C: the code keeps the absent C
    const LinearSys offset(A, B, test::vec({3.0}), none);
    check(print(offset, Format::cpp) ==
              "LinearSys sys(Tensor({{-1.0}}), Tensor({{1.0}}), Tensor({3.0}), std::nullopt);",
          b + ": C++: " + print(offset, Format::cpp));
    check(print(offset, Format::python) == "LinearSys(A=[[-1.0]], B=[[1.0]], c=[3.0])",
          b + ": Python: " + print(offset, Format::python));
    check(to_json(sys).find("\"k\":[7]") != std::string::npos, b + ": JSON: " + to_json(sys));
    // the canonical form has no other term
    const Tensor I({{1.0}});
    check(LinearSys(A, I).is_canonical_form() && !offset.is_canonical_form() &&
              !LinearSys(A, I, none, none, I).is_canonical_form() &&
              !LinearSys(A, I, none, none, none, none, I).is_canonical_form(),
          b + ": is_canonical_form");
}

/// x' = -x + 2 u + 3 from 1 under u = 0.5: x(t) = 4 - 3 e^{-t}.
void field_flow_and_conversions(const std::string &b) {
    const LinearSys sys(Tensor({{-1.0}}), Tensor({{2.0}}), test::vec({3.0}), none);
    check(close(sys.dynamics(Tensor({{1.0}, {2.0}}), test::vec({0.5})), Tensor({{3.0}, {2.0}}), 0),
          b + ": the vector field");
    check(close(sys.flow(test::vec({1.0}), test::vec({0.5}), 0.7), {4 - 3 * std::exp(-0.7)}, 1e-12),
          b + ": the flow");
    check(
        close(sys.nonlinear_sys().dynamics(Tensor({{1.0}}), test::vec({0.5})), Tensor({{3.0}}), 0),
        b + ": the nonlinear system");
    // sampled: (1 - e^{-dt}) times each term; and back
    const LinearSys all(Tensor({{-1.0}}), Tensor({{2.0}}), test::vec({3.0}), Tensor({{1.0}}),
                        Tensor({{4.0}}), test::vec({5.0}), Tensor({{6.0}}), Tensor({{7.0}}));
    const double T = 1 - std::exp(-0.1);
    const LinearSysDT dt = all.linear_sys_dt(0.1);
    check(close(*dt.B(), Tensor({{2 * T}}), 1e-14) && close(*dt.c(), {3 * T}, 1e-14) &&
              close(*dt.E(), Tensor({{6 * T}}), 1e-14) && close(*dt.D(), *all.D(), 0) &&
              close(*dt.k(), *all.k(), 0) && close(*dt.F(), *all.F(), 0),
          b + ": sampled");
    check(dt.linear_sys().isequal(all, 1e-10), b + ": and back");
    // what NonlinearSys lacks
    for (const LinearSys &bad :
         {LinearSys(Tensor({{-1.0}}), none, none, none, none, none, Tensor({{1.0}})),
          LinearSys(Tensor({{-1.0}}), none, none, none, none, test::vec({1.0}))}) {
        check(test::raises([&] { (void)bad.nonlinear_sys(); }, Error::not_supported,
                           "does not convert"),
              b + ": no nonlinear system");
    }
}

/// One step of x' = -x + u + 3: the offset is a constant input like the center of U.
void one_step_operations(const std::string &b) {
    const Tensor A({{-1.0}}), I({{1.0}});
    const LinearSys sys(A, I, test::vec({3.0}), none), plain(A, I);
    const Zonotope X = box({-1.0}, {1.0}), U = box({-0.5}, {0.5}), moved = box({2.5}, {3.5});
    const Tensor zero = test::vec({0.0}), three = test::vec({3.0});
    const auto same = [&](const Zonotope &P, const Zonotope &Q, const std::string &what) {
        check(close(P.center(), Q.center(), 0) && close(P.generators(), Q.generators(), 0),
              b + ": " + what);
    };
    same(sys.one_step(X, U, zero, 0.1, 4).time_interval,
         plain.one_step(X, U, three, 0.1, 4).time_interval, "one_step");
    same(sys.affine_solution(X, zero, 0.1, 4).time_interval,
         plain.affine_solution(X, three, 0.1, 4).time_interval, "affine_solution");
    check(close(sys.input_solution(U, 0.1, 4).Pu, plain.input_solution(moved, 0.1, 4).Pu, 0),
          b + ": input_solution");
    const alg::Standard alg{.time_step = 0.1, .taylor_terms = 4};
    same(sys.init_reach(X, U, std::nullopt, alg).time_interval,
         plain.init_reach(X, moved, std::nullopt, alg).time_interval, "init_reach");
    same(sys.init_reach(X, std::nullopt, std::nullopt, alg).time_interval,
         plain.init_reach(X, std::nullopt, three, alg).time_interval, "init_reach, no input");
    // a disturbance has no place in the arguments
    const LinearSys disturbed(A, I, none, none, none, none, I);
    check(test::raises([&] { (void)disturbed.one_step(X, U, zero, 0.1, 4); }, Error::not_supported,
                       "canonical_form") &&
              test::raises([&] { (void)disturbed.input_solution(U, 0.1, 4); }, Error::not_supported,
                           "canonical_form"),
          b + ": a step without its disturbance set");
}

/// u in 2 U + 3 + 4 W and v in 5 U + 6 + 7 V, U = 1 +- 2, W = 1 +- 1, V = -1 +- 3.
void canonical_form(const std::string &b) {
    const LinearSys sys(Tensor({{-1.0}}), Tensor({{2.0}}), test::vec({3.0}), none, Tensor({{5.0}}),
                        test::vec({6.0}), Tensor({{4.0}}), Tensor({{7.0}}));
    const Zonotope U = box({-1.0}, {3.0}), W = box({0.0}, {2.0}), V = box({-4.0}, {2.0});
    const CanonicalForm cf = sys.canonical_form(U, Tensor({{10.0}}), W, V, Tensor({{100.0}}));
    check(cf.sys.is_canonical_form() && close(cf.u, Tensor({{29.0}}), 0) &&
              close(cf.U.interval().supremum(), {8.0}, 0),
          b + ": the input");
    check(cf.V && close(*cf.v, Tensor({{749.0}}), 0) &&
              close(cf.V->interval().infimum(), {-26.0}, 0) &&
              close(cf.V->interval().supremum(), {36.0}, 0),
          b + ": the noise");
    // two steps: three time points, the input zero at the last
    const CanonicalForm two = sys.canonical_form(U, Tensor({{10.0, 20.0}}));
    check(close(*two.v, Tensor({{56.0, 106.0, 6.0}}), 0), b + ": the time points of two steps");
    check(!LinearSys(sys.A(), *sys.B()).canonical_form(U).V, b + ": no noise without D, k, F");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_terms(b);
        wrong_sizes(b);
        equality_and_code(b);
        field_flow_and_conversions(b);
        one_step_operations(b);
        canonical_form(b);
    });
    return test::finish("linear sys terms");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
