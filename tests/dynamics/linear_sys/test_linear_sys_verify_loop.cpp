// test_linear_sys_verify_loop - which loop of verify decides, and that it changes no verdict
//
// The certified loop comes first for every system, with the growth bound e^{mu T} of the balanced
// log norm mu and, where that allows no answer, with a Lyapunov weight. The second loop, without a
// proof, runs where the weight allows none either, and never on lean. Checked on
// x' = [0 w; -w 0] x, whose norm stays while mu = w: from w T = 300 on the weight decides, and on
// x' = -x beside a state whose e^{800 t} overflows, which the second loop decides. The verdicts
// of undamped, unstable, damped and coupled systems are compared with closed forms on both sides of
// the largest output, on eigen and on lean.

// Authors:       Claude Opus 5.6
// Written:       22-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA has one loop

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/message.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "spec_testing.h"
#include "testing.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <optional>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

const alg::LinearVerify kSupport = alg::ReachAvoidSupportFunction{};

/// verify of x' = A x from the point x0 up to t_final against x_1 <= d, without warnings.
VerifyResult aux_verify(const std::array<double, 4> &A, const std::array<double, 2> &x0,
                        double t_final, double d, const alg::LinearVerify &alg = kSupport) {
    const WarningHandler before = set_warning_handler([](const Message &) {});
    const LinearSys sys(Tensor({{A[0], A[1]}, {A[2], A[3]}}), Tensor({{0.0}, {0.0}}));
    const VerifyResult r =
        sys.verify({Zonotope(Tensor({x0[0], x0[1]}), Tensor::zeros({0, 2})),
                    Zonotope(Tensor({0.0}), Tensor::zeros({0, 1})), t_final},
                   {Specification::safe_set(test::halfspace(test::column({1.0, 0.0}), d))}, alg);
    set_warning_handler(before);
    return r;
}

/// x_1 = cos(w t - 1) up to t = 1, with the largest value 1 for w >= 1, against x_1 <= d.
VerifyResult aux_rotation(double w, double d, const alg::LinearVerify &alg = kSupport) {
    return aux_verify({0, w, -w, 0}, {std::cos(1.0), std::sin(1.0)}, 1.0, d, alg);
}


/// x = e^{-t} up to t = 1 against x <= d, beside a state 0 whose growth e^{800 t} overflows.
VerifyResult aux_beside_growth(double d) { return aux_verify({-1, 0, 0, 800}, {1, 0}, 1.0, d); }


// The field ---------------------------------------------------------------------------------------

/// Each loop decides a system, verified and falsified: turning ones the certified loop, 1 and 10 by
/// the log norm, 300 and 2000 (its e^{mu T} overflows) by a weight; the second one the rest.
void each_loop_decides() {
    for (const double w : {1.0, 10.0, 300.0, 2000.0}) {
        const std::string at = "w = " + std::to_string(int(w)) + ": ";
        const VerifyResult above = aux_rotation(w, 1.01), below = aux_rotation(w, 0.9);
        check(above.verified && above.decided_by == VerifyLoop::certified, at + "verified");
        check(below.falsification && below.decided_by == VerifyLoop::certified, at + "falsified");
    }
    const VerifyResult above = aux_beside_growth(1.01);
    check(above.verified && above.decided_by == VerifyLoop::second, "verified by the second loop");
}

/// On lean the certified loop decides as elsewhere, the hit of the initial set too; beyond it the
/// result is unknown and names no loop.
void lean_has_one_loop() {
    const BackendScope lean("lean");
    for (const double w : {1.0, 10.0, 300.0, 2000.0}) {
        check(aux_rotation(w, 1.01).decided_by == VerifyLoop::certified, "lean: verified");
        check(aux_rotation(w, 0.9).decided_by == VerifyLoop::certified, "lean: falsified");
    }
    const VerifyResult r = aux_beside_growth(1.01);
    check(!r.verified && !r.falsification && !r.decided_by, "lean: unknown, by no loop");
    const VerifyResult start = aux_beside_growth(0.5);
    check(start.falsification && start.falsification->time == 0 &&
              start.decided_by == VerifyLoop::certified,
          "lean: a hit of the initial set");
}

/// An algorithm of one's own that decides nothing about the loop.
struct Verified {
    static constexpr const char *name = "always";
    static constexpr auto fields() { return std::make_tuple(); }
    static VerifyResult run(const LinearSys &, const ReachProblem<> &,
                            const std::vector<Specification> &) {
        VerifyResult r;
        r.verified = true;
        return r;
    }
};

/// The other algorithms have certified passes only; undecided and one's own algorithm: none.
void the_other_algorithms() {
    for (const alg::LinearVerify &alg : {alg::LinearVerify(alg::ReachAvoidZonotope{}),
                                         alg::LinearVerify(alg::ReachAvoidKrylov{})}) {
        const std::string name = std::string(alg::name_of(alg)) + ": ";
        const VerifyResult above = aux_verify({-1, 0.5, 0, -2}, {1, 1}, 1.0, 1.1, alg);
        check(above.verified && above.decided_by == VerifyLoop::certified, name + "verified");
    }
    const VerifyResult hit =
        aux_verify({-1, 0.5, 0, -2}, {1, 1}, 1.0, 0.5, alg::ReachAvoidZonotope{});
    check(hit.falsification && hit.decided_by == VerifyLoop::certified, "zonotopes: falsified");
    // the Krylov algorithm has no counterexamples
    const VerifyResult none =
        aux_verify({-1, 0.5, 0, -2}, {1, 1}, 1.0, 0.5, alg::ReachAvoidKrylov{});
    check(!none.verified && !none.falsification && !none.decided_by, "Krylov: undecided");
    const LinearSys sys(Tensor({{-1.0}}), Tensor({{0.0}}));
    const Zonotope zero(Tensor({0.0}), Tensor::zeros({0, 1}));
    const VerifyResult own = sys.verify(
        {zero, zero, 1.0}, {Specification::safe_set(test::halfspace(test::column({1.0}), 1.0))},
        Verified{});
    check(own.verified && !own.decided_by, "an algorithm of one's own names no loop");
}

/// The block names the loop and what the verdict rests on: the certificate holds on lean only, a
/// violation rests on its counterexample.
void the_display() {
    const auto text = [](const VerifyResult &r) {
        std::ostringstream out;
        out << r;
        return out.str();
    };
    const auto has = [&](const VerifyResult &r, const std::string &part) {
        check(text(r).find(part) != std::string::npos, "display: " + part + " in " + text(r));
    };
    has(aux_rotation(10, 1.01), "VerifyResult (verified)");
    has(aux_rotation(10, 1.01), "certified loop (a certificate on the lean backend only)");
    has(aux_beside_growth(1.01), "second loop (no certificate)");
    has(aux_rotation(10, 0.9), "certified loop (falsified by the counterexample)");
    has(aux_rotation(10, 0.9), "violation_time");
    check(text(VerifyResult{}).find("loop") == std::string::npos, "display: unknown, no loop");
}


// The verdicts ------------------------------------------------------------------------------------

/// A system with x_1(t) in closed form from the point x0.
struct Known {
    std::string name;
    std::array<double, 4> A;
    std::array<double, 2> x0;
    std::function<double(double)> x1;
};

/// Undamped, unstable, damped with a large transient, and coupled growth.
std::vector<Known> known_systems() {
    return {
        {"undamped",
         {0, 1, -1, 0},
         {0.6, 0.8},
         [](double t) { return 0.6 * std::cos(t) + 0.8 * std::sin(t); }},
        {"undamped, stiff",
         {0, 1, -25, 0},
         {0.1, 1},
         [](double t) { return 0.1 * std::cos(5 * t) + 0.2 * std::sin(5 * t); }},
        // growing ones
        {"unstable", {0.5, 0, 0, -3}, {1, 1}, [](double t) { return std::exp(0.5 * t); }},
        {"unstable spiral",
         {0.1, 2, -2, 0.1},
         {1, 0.5},
         [](double t) { return std::exp(0.1 * t) * (std::cos(2 * t) + 0.5 * std::sin(2 * t)); }},
        // decaying ones, and a saddle
        {"damped spiral",
         {-0.2, 3, -3, -0.2},
         {0.3, 1},
         [](double t) { return std::exp(-0.2 * t) * (0.3 * std::cos(3 * t) + std::sin(3 * t)); }},
        {"coupled", {-1, 40, 0, -1}, {0, 1}, [](double t) { return 40 * t * std::exp(-t); }},
        {"saddle",
         {0, 1, 1, 0},
         {1, -0.9},
         [](double t) { return std::cosh(t) - 0.9 * std::sinh(t); }},
    };
}

/// The largest x_1 on a fine grid of [0, t_final].
double aux_peak(const Known &sys, double t_final) {
    double peak = sys.x1(0);
    for (int k = 1; k <= 20000; ++k) {
        peak = std::max(peak, sys.x1(t_final * k / 20000));
    }
    return peak;
}

/// The verdict by the closed form, 1e-2 and 1e-4 of the peak above and below it, over horizons up
/// to a growth of e^60: right, and by the certified loop on every backend.
void verdicts_of_known_systems(const std::string &backend) {
    const BackendScope scope(backend);
    for (const Known &sys : known_systems()) {
        for (const double t_final : {0.7, 12.0, 41.0, 60.0}) {
            const double peak = aux_peak(sys, t_final);
            for (const double margin : {-1e-2, -1e-4, 1e-4, 1e-2}) {
                const VerifyResult r =
                    aux_verify(sys.A, sys.x0, t_final, peak + margin * std::abs(peak));
                const std::string at = backend + ", " + sys.name +
                                       ", T = " + std::to_string(t_final) + ", margin " +
                                       std::to_string(margin) + ": ";
                check(margin < 0 ? r.falsification.has_value() : r.verified, at + "the verdict");
                check(r.decided_by == VerifyLoop::certified, at + "by the certified loop");
                check(r.iterations <= 16, at + "few passes");
            }
        }
    }
}


// The end of a run --------------------------------------------------------------------------------

/// Every run ends after a few passes: a growth bound far above every distance, just below its
/// overflow (e^{709.7}) and above it. (Without the rule for the second loop the steps shrank to
/// 1e-9 of the horizon, for minutes.)
void large_growth_bounds_end() {
    for (const std::string backend : {"eigen", "lean"}) {
        const BackendScope scope(backend);
        for (const double w : {300.0, 709.0, 710.0}) {
            for (const double d : {0.999, 1.001}) {
                const VerifyResult r = aux_rotation(w, d);
                check(r.iterations <= 12 && r.num_steps <= 400000,
                      backend + ": ends, w = " + std::to_string(w) + ", passes " +
                          std::to_string(r.iterations) + ", steps " + std::to_string(r.num_steps));
            }
        }
    }
}

/// A growing state just below or above its end value, over horizons whose hundredth rounds up or
/// down: a time point past it is no hit, a last step past it has to hold too, so more passes can be
/// needed. The backends agree in every pass, and no hit lies past the horizon.
void the_end_of_the_horizon() {
    for (int k = 1; k <= 15; ++k) {
        const double t_final = 2.0 + 0.37 * k, end = std::exp(t_final);
        for (const double d : {end * (1 - 1e-2), end * (1 + 1e-2)}) {
            const std::string at =
                "x' = x, T = " + std::to_string(t_final) + ", d = " + std::to_string(d) + ": ";
            const VerifyResult r = aux_verify({1, 0, 0, 0}, {1, 0}, t_final, d);
            check(d < end ? r.falsification.has_value() : r.verified, at + "the verdict");
            check(r.iterations <= 3 && r.num_steps <= 2501,
                  at + "few passes, steps " + std::to_string(r.num_steps));
            check(!r.falsification || r.falsification->time <= t_final, at + "within T");
            const BackendScope lean("lean");
            const VerifyResult l = aux_verify({1, 0, 0, 0}, {1, 0}, t_final, d);
            check(l.verified == r.verified && l.iterations == r.iterations &&
                      l.num_steps == r.num_steps && l.time_step == r.time_step,
                  at + "the passes of lean, steps " + std::to_string(l.num_steps));
        }
    }
}

/// A horizon of 1e-13 holds three half periods of a rotation with w = pi / 35e-15, and a third
/// state grows out of the reach of the certified loop: CORA drops the unverified times shorter than
/// 1e-14 and calls x_2 <= 0.999 verified (CORALean LinearSys.verifyTimeDropCora_counterexample).
void a_short_horizon() {
    const WarningHandler before = set_warning_handler([](const Message &) {});
    const double w = 3.14159265358979323846 / 35e-15;
    const LinearSys sys(Tensor({{0.0, -w, 0.0}, {w, 0.0, 0.0}, {0.0, 0.0, 1e15}}),
                        Tensor::zeros({3, 1}));
    const VerifyResult r = sys.verify(
        {Zonotope(Tensor({1.0, 0.0, 0.0}), Tensor::zeros({0, 3})),
         Zonotope(Tensor({0.0}), Tensor::zeros({0, 1})), 1e-13},
        {Specification::safe_set(test::halfspace(test::column({0.0, 1.0, 0.0}), 0.999))}, kSupport);
    set_warning_handler(before);
    check(!r.verified, "x_2 = sin(w t) reaches 1: not verified");
}

/// The bound just below or above the end value, only the last instants violate it: the time points
/// n dt hit the horizon exactly, as the number of steps is a power of two, so one pass decides. Of
/// 100 steps the last point can round past it: up to 9 passes, 39 million steps and no verdict.
void a_bound_close_to_the_end_value() {
    constexpr int kFirstSteps = 128;
    for (int k = 1; k <= 40; ++k) {
        const double t_final = 2.0 + 0.185 * k, end = std::exp(t_final);
        for (const double d : {end * (1 - 1e-6), end * (1 + 1e-4)}) {
            for (const char *backend : {"eigen", "lean"}) {
                const BackendScope scope(backend);
                const VerifyResult r = aux_verify({1, 0, 0, 0}, {1, 0}, t_final, d);
                const std::string at = std::string(backend) + ", T = " + std::to_string(t_final) +
                                       (d < end ? ", d below the end: " : ", d above the end: ");
                check(d < end ? r.falsification.has_value() : r.verified, at + "the verdict");
                check(r.decided_by == VerifyLoop::certified, at + "by the certified loop");
                check(r.iterations == 1, at + "passes " + std::to_string(r.iterations));
                check(r.num_steps <= kFirstSteps, at + "steps " + std::to_string(r.num_steps));
                check(!r.falsification || r.falsification->time <= t_final, at + "within T");
            }
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    each_loop_decides();
    lean_has_one_loop();
    the_other_algorithms();
    the_display();
    verdicts_of_known_systems("eigen");
    verdicts_of_known_systems("lean");
    large_growth_bounds_end();
    the_end_of_the_horizon();
    a_short_horizon();
    a_bound_close_to_the_end_value();
    return test::finish("linear_sys verify loop");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
