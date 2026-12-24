// test_linear_sys_step_soundness - the sets of init_reach, post and one_step hold the flow
//
// The exact solutions of x' = x + 1 (the set "wrapping_free" gives at step 27 misses the state if
// the rest of the constant part is not propagated), of x' = u with u = 1 and of x' = diag(-1, -2) x
// + u with u in an input set off the origin: the state at times within every step lies in the set
// over the step, the state at its end in the set at the end.

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Matthias Althoff
// CORA: contDynamics/@linearSys/post.m
// CORA: contDynamics/@linearSys/initReach.m
// CORA: contDynamics/@linearSys/oneStep.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/linear_sys_steps_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace test::steps;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether x lies in the interval enclosure of Z, up to the rounding of the exact value.
bool aux_holds(const Zonotope &Z, const std::vector<double> &x) {
    const Interval box = Z.interval();
    const std::vector<double> lo = box.inf().data(), hi = box.sup().data();
    bool holds = true;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double tol = 1e-12 * (1.0 + std::abs(x[i]));
        holds = holds && lo[i] - tol <= x[i] && x[i] <= hi[i] + tol;
    }
    return holds;
}

/// The first of `steps` steps whose sets miss the flow x(t), 0 if none does.
template <class Flow>
int aux_first_miss(const LinearSys &sys, const Zonotope &X, const std::optional<Zonotope> &U,
                   const std::optional<Tensor> &u_trans, const alg::LinearReach &alg, double dt,
                   int steps, const Flow &flow) {
    ReachStep s = sys.init_reach(X, U, u_trans, alg);
    for (int k = 1; k <= steps; ++k) {
        if (k > 1) {
            s = sys.post(s.state, alg);
        }
        // the start, the middle and the end of the step, and the time point
        for (const double part : {0.0, 0.5, 1.0}) {
            if (!aux_holds(s.time_interval, flow((k - 1 + part) * dt))) {
                return k;
            }
        }
        if (!aux_holds(s.time_point, flow(k * dt))) {
            return k;
        }
    }
    return 0;
}

/// x' = x + 1 from 0: the constant part has a width, which every later step maps by e^{A dt}.
void the_constant_part_is_propagated(const std::string &b) {
    const LinearSys sys(Tensor({{1.0}}), Tensor({{1.0}}));
    const auto flow = [](double t) { return std::vector<double>{std::expm1(t)}; };
    for (const int terms : {2, 4}) {
        const alg::WrappingFree free{.time_step = 0.125, .taylor_terms = terms};
        const alg::Standard standard{.time_step = 0.125, .taylor_terms = terms};
        for (const alg::LinearReach &a : {alg::LinearReach(free), alg::LinearReach(standard)}) {
            check(aux_first_miss(sys, origin(1), std::nullopt, test::vec({1.0}), a, 0.125, 48,
                                 flow) == 0,
                  b + ": x' = x + 1, every step holds the state, order " + std::to_string(terms));
        }
    }
}

/// x' = u with u = 1: the step starts at 0, although no input of the set is 0.
void an_input_off_the_origin_keeps_the_start(const std::string &b) {
    const LinearSys sys(Tensor({{0.0}}), Tensor({{1.0}}));
    const auto flow = [](double t) { return std::vector<double>{t}; };
    const alg::Standard standard{.time_step = 1.0, .taylor_terms = 2};
    const alg::WrappingFree free{.time_step = 1.0, .taylor_terms = 2};
    for (const alg::LinearReach &a : {alg::LinearReach(standard), alg::LinearReach(free)}) {
        check(aux_first_miss(sys, origin(1), point({1.0}), std::nullopt, a, 1.0, 4, flow) == 0,
              b + ": x' = u, u = 1: every step holds its start and its end");
    }
    const OneStep s = sys.one_step(origin(1), point({1.0}), test::vec({0.0}), 1.0, 2);
    check(aux_holds(s.time_interval, {0.0}) && aux_holds(s.time_interval, {0.5}) &&
              aux_holds(s.time_interval, {1.0}),
          b + ": one_step with U = {1} holds the start, the middle and the end");
    check(aux_holds(s.time_point, {1.0}), b + ": one_step ends at 1");
}

/// x' = diag(-1, -2) x + u, u in a box off the origin, constant along each of its corners.
void a_box_of_inputs_off_the_origin(const std::string &b) {
    const LinearSys sys(diagonal(), Tensor::eye(2));
    const Zonotope U(test::vec({2.0, -3.0}), Tensor({{0.25, 0.0}, {0.0, 0.5}}));
    const alg::Standard standard{.time_step = 0.5, .taylor_terms = 8};
    const alg::WrappingFree free{.time_step = 0.5, .taylor_terms = 8};
    for (const double s1 : {-1.0, 1.0}) {
        for (const double s2 : {-1.0, 1.0}) {
            const double u1 = 2.0 + 0.25 * s1, u2 = -3.0 + 0.5 * s2;
            const auto flow = [&](double t) {
                return std::vector<double>{-std::expm1(-t) * u1, -std::expm1(-2 * t) * u2 / 2};
            };
            for (const alg::LinearReach &a :
                 {alg::LinearReach(standard), alg::LinearReach(free)}) {
                check(aux_first_miss(sys, origin(2), U, std::nullopt, a, 0.5, 6, flow) == 0,
                      b + ": a box of inputs off the origin, every step holds the corner's flow");
            }
            const OneStep s = sys.one_step(origin(2), U, test::vec({0.0, 0.0}), 0.5, 8);
            check(aux_holds(s.time_interval, flow(0.0)) && aux_holds(s.time_interval, flow(0.25)) &&
                      aux_holds(s.time_interval, flow(0.5)) && aux_holds(s.time_point, flow(0.5)),
                  b + ": one_step holds the corner's flow");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        the_constant_part_is_propagated(b);
        an_input_off_the_origin_keeps_the_start(b);
        a_box_of_inputs_off_the_origin(b);
    });
    return test::finish("linear_sys step soundness");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
