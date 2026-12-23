// test_linear_sys_verify_loop - verify (support function) of systems that grow over the horizon
//
// The certified loop decides every system, with the growth bound e^{mu T} of the balanced log norm
// mu and, where that allows no answer, with a Lyapunov weight. Checked on x' = [0 w; -w 0] x, whose
// norm stays while mu = w (from w T = 300 on the weight decides), and on undamped, unstable, damped
// and coupled systems against closed forms on both sides of the largest output, on eigen and on
// lean. Where the growth of the rounding errors hides the distance, a saddle started on its
// decaying direction and a growing state that the halfspace sees, a verdict may be missing but
// never wrong; the growth of a state that it does not see has no effect.
// (A second loop without a proof decided there, and falsified the saddle.)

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

/// verify of x' = A x from the point x0 up to t_final against l'x <= d, without warnings.
VerifyResult aux_verify(const std::array<double, 4> &A, const std::array<double, 2> &x0,
                        double t_final, double d, const alg::LinearVerify &alg = kSupport,
                        const std::array<double, 2> &l = {1, 0}) {
    const WarningHandler before = set_warning_handler([](const Message &) {});
    const LinearSys sys(Tensor({{A[0], A[1]}, {A[2], A[3]}}), Tensor({{0.0}, {0.0}}));
    const VerifyResult r =
        sys.verify({Zonotope(Tensor({x0[0], x0[1]}), Tensor::zeros({0, 2})),
                    Zonotope(Tensor({0.0}), Tensor::zeros({0, 1})), t_final},
                   {Specification::safe_set(test::halfspace(test::column({l[0], l[1]}), d))}, alg);
    set_warning_handler(before);
    return r;
}

/// x_1 = cos(w t - 1) up to t = 1, with the largest value 1 for w >= 1, against x_1 <= d.
VerifyResult aux_rotation(double w, double d, const alg::LinearVerify &alg = kSupport) {
    return aux_verify({0, w, -w, 0}, {std::cos(1.0), std::sin(1.0)}, 1.0, d, alg);
}


/// x = e^{-t} up to t = 1 against x <= d, beside a state 0 that grows by e^g if it is disturbed.
VerifyResult aux_beside_growth(double g, double d) {
    return aux_verify({-1, 0, 0, g}, {1, 0}, 1.0, d);
}


// The field ---------------------------------------------------------------------------------------

/// Turning systems, verified and falsified: 1 and 10 by the log norm, 300 and 2000 (its e^{mu T}
/// overflows) by a weight.
void turning_systems_are_decided(const std::string &backend) {
    const BackendScope scope(backend);
    for (const double w : {1.0, 10.0, 300.0, 2000.0}) {
        const std::string at = backend + ", w = " + std::to_string(int(w)) + ": ";
        const VerifyResult above = aux_rotation(w, 1.01), below = aux_rotation(w, 0.9);
        check(above.verified && above.decided_by == VerifyLoop::certified, at + "verified");
        check(below.falsification && below.decided_by == VerifyLoop::certified, at + "falsified");
    }
}

/// A state that is not observed and stays 0 costs no verdict, however much it grows.
void a_state_that_is_not_observed(const std::string &backend) {
    const BackendScope scope(backend);
    for (const double g : {50.0, 58.0, 300.0, 800.0}) {
        const std::string at = backend + ", e^" + std::to_string(int(g)) + ": ";
        const VerifyResult r = aux_beside_growth(g, 1.01);
        check(r.verified && r.decided_by == VerifyLoop::certified, at + "verified");
        // a violation at the start and one later
        const VerifyResult start = aux_beside_growth(g, 0.5);
        check(start.falsification && start.falsification->time == 0, at + "the initial set");
        const VerifyResult later = aux_verify({-1, 0, 0, g}, {1, 0}, 1.0, -0.5, kSupport, {-1, 0});
        check(later.falsification && later.falsification->time > std::log(2.0),
              at + "a later violation");
    }
}

/// The same with x_1' = -x_1 + x_2: the halfspace sees the growing state. Verified while the growth
/// is moderate; beyond, the error bound may hide the distance: verified or unknown, never
/// falsified, and then by no loop.
void a_growing_state_that_is_observed(const std::string &backend) {
    const BackendScope scope(backend);
    const VerifyResult small = aux_verify({-1, 1, 0, 20}, {1, 0}, 1.0, 1.01);
    check(small.verified && small.decided_by == VerifyLoop::certified, backend + ", seen, e^20");
    for (const double g : {58.0, 300.0, 800.0}) {
        const std::string at = backend + ", seen, e^" + std::to_string(int(g)) + ": ";
        const VerifyResult r = aux_verify({-1, 1, 0, g}, {1, 0}, 1.0, 1.01);
        check(!r.falsification, at + "not falsified");
        check(r.decided_by.has_value() == r.verified, at + "a loop for a verdict only");
        const VerifyResult later = aux_verify({-1, 1, 0, g}, {1, 0}, 1.0, -0.5, kSupport, {-1, 0});
        check(!later.verified, at + "a later violation");
    }
}

/// x_1 - x_2 = 2 e^{-t} on the decaying direction of a saddle, whose other direction grows by e^T:
/// it stays below 2.1, whatever the rounding errors do. (Falsified from T = 500 on.)
void a_saddle_is_not_falsified(const std::string &backend) {
    const BackendScope scope(backend);
    for (const double t_final : {20.0, 60.0, 500.0, 1000.0, 5000.0}) {
        const VerifyResult r = aux_verify({0, 1, 1, 0}, {1, -1}, t_final, 2.1, kSupport, {1, -1});
        const std::string at = backend + ", saddle, T = " + std::to_string(int(t_final)) + ": ";
        check(!r.falsification, at + "not falsified");
        check(r.verified || t_final > 20, at + "verified");
    }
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

/// The other algorithms name their certified passes; undecided and one's own algorithm: none.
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
/// overflow (e^{709.7}) and above it. (Without the rule for hidden distances the steps shrank to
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
    for (const std::string backend : {"eigen", "lean"}) {
        turning_systems_are_decided(backend);
        a_state_that_is_not_observed(backend);
        a_growing_state_that_is_observed(backend);
        a_saddle_is_not_falsified(backend);
        verdicts_of_known_systems(backend);
    }
    the_other_algorithms();
    the_display();
    large_growth_bounds_end();
    the_end_of_the_horizon();
    a_short_horizon();
    a_bound_close_to_the_end_value();
    return test::finish("linear_sys verify loop");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
