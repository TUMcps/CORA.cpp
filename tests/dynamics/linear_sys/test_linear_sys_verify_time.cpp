// test_linear_sys_verify_time - the unverified times of the verification algorithms
//
// Reference: MATLAB R2025b, CORA's verifyTime: T = verifyTime([0 10]); T = setdiff(T, op) for the
// operations below. CORA drops a remainder shorter than 1e-14; here it stays, in the pairs and in
// the verdict of verify on a system whose violation lies in the last 5e-15 of a time window.

// Authors:       Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contDynamics/@linearSys/verify.m
// CORA.cpp: coracpp/global/verify_time

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/message.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "dynamics/linear_sys/private/priv_verify_time.h"
#include "global/exact_time.h"
#include "spec_testing.h"
#include "testing.h"

#include <array>
#include <cmath>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Bounds = std::vector<std::array<double, 2>>;

/// The pieces after each removal, as MATLAB returns them.
void removals_of_cora() {
    Bounds T{{0, 10}};
    const double ops[13][2] = {{1, 2},   {3, 3.5}, {0, 0.5},   {2, 3}, {9, 12},
                               {5.5, 6}, {6, 7},   {7.5, 8},   {4, 4}, {3.5, 4.25},
                               {0.5, 1}, {12, 13}, {4.25, 5.5}};
    // the pieces after each of them
    const Bounds expected[13] = {{{0, 1}, {2, 10}},
                                 {{0, 1}, {2, 3}, {3.5, 10}},
                                 {{0.5, 1}, {2, 3}, {3.5, 10}},
                                 {{0.5, 1}, {3.5, 10}},
                                 {{0.5, 1}, {3.5, 9}},
                                 {{0.5, 1}, {3.5, 5.5}, {6, 9}},
                                 {{0.5, 1}, {3.5, 5.5}, {7, 9}},
                                 {{0.5, 1}, {3.5, 5.5}, {7, 7.5}, {8, 9}},
                                 {{0.5, 1}, {3.5, 4}, {4, 5.5}, {7, 7.5}, {8, 9}},
                                 {{0.5, 1}, {4.25, 5.5}, {7, 7.5}, {8, 9}},
                                 {{4.25, 5.5}, {7, 7.5}, {8, 9}},
                                 {{4.25, 5.5}, {7, 7.5}, {8, 9}},
                                 {{7, 7.5}, {8, 9}}};
    // each removal continues from the last one
    for (int i = 0; i < 13; ++i) {
        priv_verify_setdiff(T, ops[i][0], ops[i][1]);
        check(T == expected[i], "removal " + std::to_string(i + 1));
    }
}

/// A remainder of 5e-15 stays.
void a_short_time_stays() {
    std::vector<std::array<ExactTime, 2>> U{{ExactTime(0), ExactTime(1)}};
    const double a = 0.5, b = 0.5 + std::ldexp(1.0, -48);
    priv_verify_setdiff(U, ExactTime(0), ExactTime(a));
    priv_verify_setdiff(U, ExactTime(b), ExactTime(1));
    check(U.size() == 1 && U[0][0].nearest() == a && U[0][1].nearest() == b, "a short remainder");
}

/// x = v t up to T = 1e-9, required to stay below d until 5e-15 after T / 2, beside a state 0 whose
/// growth over T overflows, so that the second loop decides: x = d + 0.5 at the end of the window,
/// between two time points. Dropping times shorter than 1e-14 verified x <= d.
void a_short_violation() {
    const double t_final = 1e-9, end = t_final / 2 + 5e-15, v = 2e14;
    const LinearSys sys(Tensor({{0.0, 1e9, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 800 / t_final}}),
                        Tensor({{0.0}, {0.0}, {0.0}}), Tensor({{1.0, 0.0, 0.0}}));
    const Zonotope R0(Tensor({0.0, v / 1e9, 0.0}), Tensor::zeros({0, 3}));
    const WarningHandler before = set_warning_handler([](const Message &) {});
    for (const bool holds : {false, true}) {
        const double d = holds ? 2 * v * end : v * end - 0.5;
        const Specification spec =
            Specification::safe_set(test::halfspace(test::column({1.0}), d)).with_time(0, end);
        const VerifyResult r =
            sys.verify({R0, Zonotope(Tensor({0.0}), Tensor::zeros({0, 1})), t_final}, {spec},
                       alg::ReachAvoidSupportFunction{});
        check(r.verified == holds, holds ? "a window that holds" : "a violation of 2.5e-15");
        check(!holds || !r.falsification, "no wrong counterexample");
    }
    set_warning_handler(before);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    removals_of_cora();
    a_short_time_stays();
    a_short_violation();
    return test::finish("linear_sys verify time");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
