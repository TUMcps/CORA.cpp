// test_lean_linear_sys_verify_rows - the rows, states and witnesses that verify takes
//
// The support function algorithm runs on the states that the rows see: against
// linearSys.verifySupportFunc, which gets the whole system, the verdict, the number of steps and
// the initial state of a violation, for several rows beside states that none of them sees, for a
// single visible state, and for a row at offset 0 without a state, where no step size decides. The
// witnesses of the zonotope algorithm: a trajectory from coefficients inside and outside of [-1,
// 1], with an input, violates a halfspace for CORA.cpp where it does for
// linearSys.verifyZonotopeRun, on both sides of the edge.

// Authors:       Claude Opus 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@linearSys/private/priv_verifyRA_supportFunc.m
// ORACLE: contDynamics/@linearSys/private/priv_verifyRA_zonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/algorithms/reach_avoid_support_function.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/oracle/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "dynamics/linear_sys/private/priv_verify.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_pass.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_step.h"
#include "oracle_testing.h"
#include "spec_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The factor of the step size: a run that must not refine soon has too many steps.
constexpr double kShrink = 0x1p-10;

/// verify of the rows a'y <= b (one row of C each) for x' = A x from R0 up to 1, with `steps` steps
/// at first, against the oracle's run with as many passes.
void aux_rows(const std::string &name, const LinearSys &sys, const Zonotope &R0, const Tensor &C,
              const std::vector<double> &b, int steps = 16) {
    // 1. CORA.cpp's run and its passes
    const int64_t rows = C.shape()[0], p = C.shape()[1];
    std::vector<Specification> specs;
    for (int64_t q = 0; q < rows; ++q) {
        const Tensor a = C.slice(0, q, q + 1).reshape({p, 1});
        specs.push_back(Specification::safe_set(test::halfspace(a, b[std::size_t(q)])));
    }
    alg::ReachAvoidSupportFunction options;
    options.steps = steps;
    options.shrink = kShrink;
    std::vector<VerifySupportPassRecord> passes;
    priv_trace_verify_support(&passes);
    const Zonotope none(Tensor({0.0}), Tensor::zeros({0, 1}));
    const VerifyResult mine = sys.verify({R0, none, 1.0}, specs, options);
    priv_trace_verify_support(nullptr);
    // 2. the oracle's, one pass where CORA.cpp makes none
    const lean::VerifySupportRun theirs =
        lean::LinearSys(sys.A(), std::nullopt, sys.C())
            .verify_support_func(R0.center().expand_dims(-1), R0.generators().matrix_transpose(), C,
                                 Tensor::from_data(b, {rows, 1}), 1.0, numerics::kMinTimeStep, 1,
                                 std::nullopt, {}, lean::VerifyStepGrid{steps, kShrink}, true, {},
                                 true);
    test::check(mine.verified == theirs.verified, name + ": verified as the oracle's");
    test::check(mine.falsification.has_value() == theirs.falsified,
                name + ": falsified as the oracle's");
    // 3. a run without a verdict is one that no step decides
    const bool decided = theirs.verified || theirs.falsified;
    test::check(passes.size() ==
                    (theirs.fals_step == std::optional<int64_t>(0) || !decided ? 0U : 1U),
                name + ": the passes");
    if (!mine.falsification || !theirs.witness) {
        return;
    }
    // 4. the initial state of the violation, every coordinate
    const std::vector<double> x0 = mine.falsification->x0.data();
    for (std::size_t i = 0; i < x0.size(); ++i) {
        test::check(std::abs(x0[i] - theirs.witness->x0[i]) <= 1e-12,
                    name + ": the initial state, coordinate " + std::to_string(i));
    }
}

/// The states and rows of the support function algorithm.
void seen_states() {
    // x_1 and x_2 turn, x_3 reads them and is seen by no row
    const LinearSys beside(Tensor({{-0.25, 2.0, 0.0}, {-2.0, -0.25, 0.0}, {0.5, 0.25, -1.0}}));
    const Zonotope box(Tensor({1.0, 0.25, 4.0}), Tensor::eye(3) * 0.125);
    const Tensor two({{1.0, 0.0, 0.0}, {0.0, -1.0, 0.0}});
    aux_rows("two rows hold", beside, box, two, {1.5, 2.0});
    aux_rows("the first row is violated", beside, box, two, {1.2, 2.0});
    aux_rows("the second row is violated", beside, box, two, {1.5, 1.0});
    // every generator is seen, with signs of both kinds
    const LinearSys turn(Tensor({{-0.25, 2.0}, {-2.0, -0.25}}));
    const Zonotope R0(Tensor({1.0, 0.25}),
                      Tensor({{0.125, 0.0}, {0.0, 0.125}, {0.0625, -0.03125}}));
    for (int k = 0; k < 8; ++k) {
        const double angle = 0.3 + k * 0.785;
        aux_rows("a row at the angle " + std::to_string(angle), turn, R0,
                 Tensor::from_data({std::cos(angle), std::sin(angle)}, {1, 2}), {0.75});
    }
    // one visible state x_1 >= 0 at offset 0, and a row that sees none at an offset 0
    const LinearSys decay(Tensor({{-1.0, 0.0}, {0.0, -2.0}}));
    const Zonotope one(Tensor({1.0, 1.0}), Tensor::eye(2) * 0.125);
    aux_rows("one state", decay, one, Tensor({{-1.0, 0.0}}), {0.0});
    const LinearSys unseen(decay.A(), Tensor::zeros({2, 1}), Tensor({{0.0, 0.0}}));
    aux_rows("no state at 0", unseen, one, Tensor({{1.0}}), {0.0});
}


// The witnesses -----------------------------------------------------------------------------------

/// x' = A x + B u, y = x, with an initial box and an input set.
struct Turn {
    Tensor A{{-0.5, 2.0}, {-2.0, -0.5}}, B{{1.0}, {0.5}}, I = Tensor::eye(2);
    Zonotope R0{Tensor({1.0, 0.0}), I * 0.125}, U{Tensor({0.5}), Tensor({{0.25}})};
};

/// Whether the trajectory from the coefficients b and beta violates a'x <= d at t = 0.5.
bool aux_violates(const std::vector<double> &a, double d, const std::vector<double> &b,
                  double beta) {
    const Turn S;
    VerifySpecSet spec;
    spec.safe = true;
    spec.a = {a};
    spec.b = {d};
    VerifyZonotopePass pass(priv_verify_zono_system(LinearSys(S.A, S.B, S.I), S.R0, S.U));
    return pass.witness(spec, 0.5, b, {beta});
}

/// The oracle's answer: its run without passes falsifies where the witness holds.
bool aux_oracle_violates(const std::vector<double> &a, double d, const std::vector<double> &b,
                         double beta) {
    const Turn S;
    const std::optional<bool> run =
        lean::LinearSys(S.A, S.B, S.I)
            .verify_zonotope_run(
                S.R0.center().expand_dims(-1), S.R0.generators().matrix_transpose(),
                S.U.center().expand_dims(-1), S.U.generators().matrix_transpose(),
                {{true, Tensor::from_data(a, {1, 2}), Tensor::from_data({d}, {1, 1})}}, {},
                {{0, 0.5, Tensor::from_data(b, {2, 1}), Tensor::from_data({beta}, {1, 1})}}, 1.0);
    return run.has_value() && !*run;
}

/// Trajectories at the edge of the halfspaces that they violate, and coefficients out of range.
void witnesses() {
    for (const std::vector<double> &a :
         {std::vector<double>{1.0, 0.0}, {-1.0, 0.0}, {0.6, -0.8}, {-0.6, -0.8}}) {
        const std::string at = " along " + std::to_string(a[0]) + " " + std::to_string(a[1]);
        for (const double c : {1.0, -0.5, 0.0}) {
            const std::vector<double> b{c, -c};
            // the last offset that the trajectory violates and the next one
            double yes = -10.0, no = 10.0;
            while (yes + 0.5 * (no - yes) != yes && yes + 0.5 * (no - yes) != no) {
                const double mid = yes + 0.5 * (no - yes);
                (aux_violates(a, mid, b, c) ? yes : no) = mid;
            }
            // off the edge by more than the backends differ
            for (const double d : {yes - 1e-12, no + 1e-12}) {
                test::check(aux_violates(a, d, b, c) == aux_oracle_violates(a, d, b, c),
                            "witness " + std::to_string(c) + at + ": as the oracle's");
            }
        }
        // violated by far, but by a point outside of the initial or the input set
        for (const double out : {1.5, -1.5}) {
            const std::vector<double> first{out, 0.0}, second{0.0, out}, none{0.0, 0.0};
            test::check(!aux_violates(a, -9.0, first, 0.0) && !aux_violates(a, -9.0, second, 0.0) &&
                            !aux_violates(a, -9.0, none, out),
                        "coefficient " + std::to_string(out) + at + ": no witness");
            test::check(!aux_oracle_violates(a, -9.0, first, 0.0) &&
                            !aux_oracle_violates(a, -9.0, second, 0.0) &&
                            !aux_oracle_violates(a, -9.0, none, out),
                        "coefficient " + std::to_string(out) + at + ": none of the oracle");
        }
        test::check(aux_violates(a, -9.0, {0.0, 0.0}, 0.0), "the center" + at + " is a witness");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("linearSys.verifySupportFunc", [](test::oracle::Random &) { seen_states(); });
    test::oracle::run("linearSys.verifyZonotopeRun", [](test::oracle::Random &) { witnesses(); });
    return test::finish("lean linearSys verify rows");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
