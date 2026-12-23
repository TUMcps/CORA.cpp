// test_linear_sys_verify_window - verify of specifications with a time window
//
// x' = a x from 1, so x(t) = e^{at}: a specification with the window [t0, t1] is required there
// only. Violations before and after the window do not count, those in it do, whatever part of a
// step the window begins or ends in. A window the algorithm cannot take is refused, never ignored,
// also with the checks off. (The windows were ignored: a run that holds was falsified outside of
// its window.)

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contDynamics/@linearSys/verify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "spec_testing.h"
#include "testing.h"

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

const alg::LinearVerify kSupport = alg::ReachAvoidSupportFunction{};

/// x <= d as a safe set, or as the complement of the unsafe set x >= d.
Specification aux_spec(double d, bool as_unsafe) {
    return as_unsafe ? Specification::unsafe_set(test::halfspace(test::column({-1.0}), -d))
                     : Specification::safe_set(test::halfspace(test::column({1.0}), d));
}

/// verify of x' = a x from 1 up to t_final; a second state z' = rate z from 0, no output, whose
/// rate decides the loop.
VerifyResult aux_verify(double a, double t_final, const std::vector<Specification> &specs,
                        const alg::LinearVerify &alg = kSupport, double rate = 0) {
    return LinearSys(Tensor({{a, 0.0}, {0.0, rate}}), Tensor({{0.0}, {0.0}}), Tensor({{1.0, 0.0}}))
        .verify({Zonotope(Tensor({1.0, 0.0}), Tensor::zeros({0, 2})),
                 Zonotope(Tensor({0.0}), Tensor::zeros({0, 1})), t_final},
                specs, alg);
}

/// x <= d on [t0, t1]: verified, or falsified at a time of the window where e^{at} > d.
void aux_check(const std::string &name, double a, double t_final, double d, double t0, double t1,
               bool holds, double rate = 0) {
    for (const bool as_unsafe : {false, true}) {
        const VerifyResult r =
            aux_verify(a, t_final, {aux_spec(d, as_unsafe).with_time(t0, t1)}, kSupport, rate);
        const std::string w = name + (as_unsafe ? " (unsafe): " : " (safe): ");
        check(r.verified == holds, w + "verified");
        check(r.falsification.has_value() == !holds, w + "falsified");
        check(r.decided_by == (rate > 0 ? VerifyLoop::second : VerifyLoop::certified),
              w + "the loop that decides");
        if (r.falsification) {
            const double t = r.falsification->time;
            check(t0 <= t && t <= t1, w + "the time of the hit is in the window");
            check(std::exp(a * t) * r.falsification->x0.data()[0] > d, w + "the hit violates it");
        }
    }
}

/// The windows on a decaying and a growing state; the largest value in it is at its begin or end.
void windows_decide() {
    aux_check("decay, holds after 2", -1, 3, 0.5, 2, 3, true);
    aux_check("decay, violated at the begin", -1, 3, 0.5, 0.6, 3, false);
    aux_check("decay, between two steps, holds", -1, 3, 0.5, 0.6937, 2.0123, true);
    aux_check("decay, between two steps, violated", -1, 3, 0.5, 0.6911, 2.0123, false);
    aux_check("decay, a window inside one step", -1, 3, 0.5, 0.6911, 0.6913, false);
    aux_check("decay, from 0", -1, 3, 0.5, 0, 0.1, false);
    aux_check("decay, past the horizon", -1, 3, 0.5, 2, 7, true);
    aux_check("decay, past the horizon, violated", -1, 3, 0.04, 2.5, 7, false);
}

/// The windows on a growing state: by the certified loop, and with the rate 300, whose bound
/// e^{900} overflows, by the second one.
void windows_decide_on_growth(double rate) {
    aux_check("growth, holds until 1", 1, 3, 5, 0, 1, true, rate);
    aux_check("growth, violated in [0, 2]", 1, 3, 5, 0, 2, false, rate);
    aux_check("growth, the end between two steps, holds", 1, 3, 5, 0.1, 1.6083, true, rate);
    aux_check("growth, the end between two steps, violated", 1, 3, 5, 0.1, 1.6107, false, rate);
    aux_check("growth, the end just after a step", 1, 3, 5, 0.7031, 1.6101, false, rate);
    aux_check("growth, violated later only", 1, 3, 5, 1.7, 2, false, rate);
    aux_check("growth, past the horizon", 1, 3, 5, 1, 9, false, rate);
}

/// Two specifications, each with a window of its own, and one without.
void windows_are_per_specification() {
    const Specification late = aux_spec(0.5, false).with_time(1, 3), all = aux_spec(1.1, false),
                        early = aux_spec(0.5, false).with_time(0.1, 0.2);
    check(aux_verify(-1, 3, {late, all}).verified, "two specifications hold");
    const VerifyResult r = aux_verify(-1, 3, {late, all, early});
    check(!r.verified && r.falsification && r.falsification->time >= 0.1 &&
              r.falsification->time <= 0.2,
          "the third is violated in its window");
}

/// The windows an algorithm cannot take raise, with the checks on and off.
void other_windows_are_refused() {
    const Specification part = aux_spec(0.5, false).with_time(2, 3),
                        after = aux_spec(0.5, false).with_time(4, 5),
                        point = aux_spec(0.5, false).with_time(1, 1),
                        whole = aux_spec(1.1, false).with_time(0, 3);
    for (const bool checks : {true, false}) {
        const ChecksScope scope(checks);
        check(test::raises([&] { aux_verify(-1, 3, {after}); }, Error::wrong_value),
              "a window after the horizon");
        check(test::raises([&] { aux_verify(-1, 3, {point}); }, Error::not_supported),
              "a window of one time");
        for (const alg::LinearVerify &alg : {alg::LinearVerify(alg::ReachAvoidZonotope{}),
                                             alg::LinearVerify(alg::ReachAvoidKrylov{})}) {
            check(test::raises([&] { aux_verify(-1, 3, {part}, alg); }, Error::not_supported),
                  "a part of the horizon: refused by the other algorithms");
        }
    }
    // the whole horizon is no window
    check(aux_verify(-1, 3, {whole}).verified, "a window that covers the horizon");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    for (const std::string backend : {"lean", "eigen"}) {
        const BackendScope scope(backend);
        windows_decide();
        windows_decide_on_growth(0);
        windows_are_per_specification();
        other_windows_are_refused();
    }
    const BackendScope eigen("eigen");
    windows_decide_on_growth(300);
    check(aux_verify(-1, 3, {aux_spec(1.1, false).with_time(0, 3)}, alg::ReachAvoidZonotope{})
              .verified,
          "a window that covers the horizon, zonotopes");
    return test::finish("linear_sys verify window");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
