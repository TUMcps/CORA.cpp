// test_lean_linear_sys_closed_form_step - CORA's oneStep in closed form against CORALean
//
// One step of x' = A x + u, u in U + u0, from X0 in the closed form of CORA's oneStep
// (priv_closed_form_step) is CORALean's LinearSys.oneStepClosedFormFloat (the oracle's
// linearSys.oneStepClosedForm): the sets at the end of the step and over it agree bit for bit at
// nearest, for random systems of three states at the orders 2 and 4 (10, and five states at order
// 4, in the long tier), for the system of the oracle's self-test, for an input set without
// generators, and for systems whose exponential needs a raised order or no order below eta + 4096
// encloses (the oracle answers null, the stepper is not admissible; beyond a scale of about 100 the
// powers of |A| dt overflow, which the oracle prints as a number out of range), and for stiff
// Robertson-like Jacobians (dt up to 0.01: from dt 0.02 on, the raised order lets the powers of A
// overflow, which the oracle prints out of range), where [e^{A dt}] is the order-16 enclosure at A
// dt / 2^s squared s times (the halvings s agree with CORALean's halvingsFloat, which is none only
// where no order is admissible either).

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

// ORACLE: contSet/@zonotope/mtimes.m
// ORACLE: contDynamics/@linearSys/oneStep.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/linear_sys.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_closed_form_step.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// One step of the system A from X under V and v, CORA.cpp's against the oracle's; the center of V
/// is moved into v as every caller does, for the input set has to hold 0.
void aux_compare(const std::string &name, const Tensor &A, const Zonotope &X, const Zonotope &V,
                 const Tensor &v, double dt, int eta) {
    const Zonotope U = V - V.center();
    const Tensor u = v + V.center().expand_dims(-1);
    const ClosedFormStepper stepper(A, dt, eta);
    // the oracle takes the order that the stepper chose, its options' eta
    const std::optional<lean::Step> theirs = lean::LinearSys(A).one_step_closed_form(
        lean::Zonotope(X), lean::Zonotope(U), u, dt, stepper.admissible() ? stepper.order() : eta);
    test::check(stepper.admissible() == theirs.has_value(), name + ": the same admissibility");
    if (!stepper.admissible() || !theirs) {
        return;
    }
    const ClosedFormStep mine = stepper.step(X, U, u);
    test::oracle::check(name + " end", mine.time_point, theirs->time_point);
    test::oracle::check(name + " window", mine.time_interval, theirs->time_interval);
}

/// The order of the step of a DAE: taylor_terms where the tail of the series is small there, else
/// raised past the admissible order until it is.
void aux_order() {
    const auto order = [](double a, double dt, int eta) {
        return priv_dae_step_order(Tensor::from_data({a}, {1, 1}), dt, eta).value_or(0);
    };
    test::check(order(-1, 0.01, 4) == 4, "order: a small tail keeps taylor_terms");
    // |A| dt = 7.24 is admissible from order 13, its tail is at most 1e-2 from about 21 on
    const int raised = order(-362, 0.02, 4);
    test::check(raised >= 20 && raised <= 24, "order: raised until the tail is small");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    aux_order();
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("linearSys.oneStepClosedForm", [](test::oracle::Random &rnd) {
        // three states at the orders 2 and 4; the long tier adds the order 10 and five states at 4
        std::vector<std::pair<int64_t, std::vector<int>>> sizes{{3, {2, 4}}};
        if (test::long_tier()) {
            sizes = {{3, {2, 4, 10}}, {5, {4}}};
        }
        for (const auto &[n, orders] : sizes) {
            const Tensor A = rnd.matrix(n, n);
            for (const int eta : orders) {
                for (const double dt : {0.05, 0.2}) {
                    aux_compare("n" + std::to_string(n) + " eta" + std::to_string(eta) + " dt" +
                                    std::to_string(dt),
                                A, rnd.zonotope(n, 2), rnd.zonotope(n, 3), rnd.vector(n), dt, eta);
                }
            }
        }
    });
    // the system of the oracle's self-test, a point input, and an input set without generators
    test::oracle::run("linearSys.oneStepClosedForm", [](test::oracle::Random &rnd) {
        const Tensor A = Tensor({{-1.0, 0.0}, {0.5, -2.0}});
        for (const int eta : {2, 4, 10}) {
            aux_compare("self-test eta" + std::to_string(eta), A, rnd.zonotope(2, 3),
                        rnd.zonotope(2, 1), rnd.vector(2), 0.1, eta);
            aux_compare("no input generators eta" + std::to_string(eta), A, rnd.zonotope(2, 2),
                        Zonotope(Tensor({0.0, 0.0}), Tensor::zeros({0, 2})), rnd.vector(2), 0.1,
                        eta);
        }
    });
    // a stiff system: the order is raised past the one asked for, then none is admissible
    test::oracle::run("linearSys.oneStepClosedForm", [](test::oracle::Random &rnd) {
        for (const double scale : {5.0, 1e5}) {
            const Tensor A = rnd.matrix(3, 3) * scale;
            for (const int eta : {2, 4}) {
                aux_compare("stiff " + std::to_string(scale) + " eta" + std::to_string(eta), A,
                            rnd.zonotope(3, 2), rnd.zonotope(3, 2), rnd.vector(3), 1.0, eta);
            }
        }
    });
    // the Jacobian of a Robertson reaction: stiff; on torch its squarings amplify the rounding
    test::oracle::run(
        "linearSys.oneStepClosedForm",
        [](test::oracle::Random &rnd) {
            const Tensor A = Tensor({{-0.4, 0.0, 0.01}, {0.4, -3000.0, -0.01}, {0.0, 3000.0, 0.0}});
            // the order 10 in the long tier (the oracle takes 12 s for each)
            std::vector<int> orders{2, 4};
            if (test::long_tier()) {
                orders.push_back(10);
            }
            for (const double dt : {1e-4, 1e-3, 1e-2}) {
                for (const int eta : orders) {
                    aux_compare("Robertson dt" + std::to_string(dt) + " eta" + std::to_string(eta),
                                A, rnd.zonotope(3, 2), rnd.zonotope(3, 2), rnd.vector(3), dt, eta);
                }
            }
        },
        test::oracle::Tolerance{1e-8,
                                "the stiff exponential is squared s times: torch's matmul order"});
    // a stiff two-state system conserving x + y (fixtures 3090 to 3093)
    test::oracle::run("linearSys.oneStepClosedForm", [](test::oracle::Random &) {
        const Tensor A = Tensor({{-2621.0 / 65536.0, 1300.0}, {2621.0 / 65536.0, -1300.0}});
        const Tensor G = Tensor({{1.0 / 1024.0, 0.0}, {0.0, 1.0 / 1024.0}});
        const Tensor H = Tensor({{1.0 / 32.0, 0.0}, {0.0, 0.0}});
        for (const auto &[dt, eta] : std::vector<std::pair<double, int>>{
                 {std::ldexp(1.0, -17), 5}, {std::ldexp(1.0, -9), 4}, {std::ldexp(1.0, -9), 8}}) {
            aux_compare("conserved sum dt" + std::to_string(dt) + " eta" + std::to_string(eta), A,
                        Zonotope(Tensor({0.5, 0.5}), G), Zonotope(Tensor({0.0, 0.0}), H),
                        test::column({0.0, 1.0 / 1024.0}), dt, eta);
        }
    });
    // sparse generators (diagonal, with a zero column), as the passes of the nonlinear steps have
    test::oracle::run("linearSys.oneStepClosedForm", [](test::oracle::Random &rnd) {
        const Tensor A = Tensor({{-0.4, 0.0, 0.01}, {0.4, -30.0, -0.01}, {0.0, 30.0, 0.0}});
        const Tensor G = Tensor({{1e-3, 0.0, 0.0}, {0.0, 1e-4, 0.0}, {0.0, 0.0, 0.0}});
        const Tensor H = Tensor({{0.0, 0.0, 0.0}, {0.0, 2e-5, 0.0}, {0.0, 0.0, 3e-5}});
        for (const int eta : {2, 4}) {
            aux_compare("sparse eta" + std::to_string(eta), A, Zonotope(Tensor({1.0, 0.0, 0.0}), G),
                        Zonotope(rnd.point(3), H), rnd.vector(3), 0.01, eta);
        }
    });
    // the halvings s: norms up to 40, beyond which the oracle's powers overflow (file docstring)
    test::oracle::run("linearSys.oneStepClosedForm", [](test::oracle::Random &rnd) {
        for (const double scale : {0.01, 0.3, 1.0, 10.0, 40.0}) {
            const Tensor A = rnd.matrix(3, 3) * scale;
            aux_compare("scaled " + std::to_string(scale), A, rnd.zonotope(3, 2),
                        rnd.zonotope(3, 2), rnd.vector(3), 0.1, 4);
        }
    });
    return test::finish("lean linearSys closed-form step");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
