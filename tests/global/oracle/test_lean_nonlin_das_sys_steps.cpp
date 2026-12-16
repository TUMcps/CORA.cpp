// test_lean_nonlin_das_sys_steps - init_reach and post of a DAE against the CORALean oracle
//
// NonlinDASys::init_reach and post (reach.cpp) on the lean backend, bit for bit, with the step of
// priv_dae_lin_reach as an input: that file's work (its linearization, affine step and error) is
// not reach.cpp's. The test forms what reach.cpp passes it: in init_reach the input row of the
// first step, the algebraic variables consistent with the center of the initial set at the input
// u* = c_U + u_trans (the sum the oracle's), and the errors 0; in post the set at the end of the
// step before, the center of its algebraic variables and its errors. The step of init_reach is
// that of priv_dae_lin_reach; post's sets are the oracle's Girard reductions of it to
// zonotope_order. The exponential of the affine step is eigen's (priv_affine_step_set_expm): the
// lean backend has none. Systems without inputs, with an input set and a row per step, and with a
// decomposition.

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@nonlinDASys/initReach.m
// ORACLE: contDynamics/@nonlinDASys/post.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlin_das_sys/algorithms/dae_linearization.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/global/expr.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlin_das_sys/private/priv.h"
#include "dynamics/nonlinear_sys/private/priv.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vars = std::vector<Expr>;

/// The steps of a and b agree: both sets, the algebraic variables and the errors.
void aux_same_step(const std::string &what, const DaeStep &a, const DaeStep &b) {
    test::check(
        oracle::agree(what + ": the set at its end", a.time_point,
                      cora::lean::Zonotope(b.time_point)) &&
            oracle::agree(what + ": the set over it", a.time_interval,
                          cora::lean::Zonotope(b.time_interval)) &&
            oracle::agree(what + ": algebraic", a.algebraic, cora::lean::Zonotope(b.algebraic)) &&
            oracle::agree(what + ": error x", a.error_x, b.error_x) &&
            oracle::agree(what + ": error y", a.error_y, b.error_y),
        what + ": the step of priv_dae_lin_reach");
}

/// init_reach and two posts of sys against priv_dae_lin_reach and the oracle's reductions.
void aux_compare(const std::string &what, const NonlinDASys &sys, const ReachProblem<> &problem,
                 const alg::DaeLinearization &alg, const DaeDecomposition *dec = nullptr) {
    const Zonotope &R0 = *problem.initial_set;
    const int64_t m = sys.input_dim();
    const auto row = [&](int k) {
        if (!problem.input) {
            return R0.center().zeros_like({m});
        }
        return problem.input->ndim() == 1 ? *problem.input
                                          : problem.input->slice(0, k, k + 1).squeeze(0);
    };
    // init_reach: the input of the first step, u*, y consistent at it, the errors 0
    const Tensor u_trans = row(0);
    Tensor u_star = u_trans;
    if (problem.input_set) {
        u_star = problem.input_set->center() + u_trans;
        const cora::lean::Zonotope sum =
            cora::lean::Zonotope(Zonotope(problem.input_set->center(), u_trans.zeros_like({0, m})))
                .plus(cora::lean::Zonotope(Zonotope(u_trans, u_trans.zeros_like({0, m}))));
        test::check(oracle::agree(what + ": u*", u_star.expand_dims(-1), sum.center()),
                    what + ": the input y is consistent at");
    }
    const Tensor y0 =
        sys.consistent_initial_state(R0.center(), *problem.y0_guess, u_star).expand_dims(-1);
    const DaeStep first = sys.init_reach(problem, alg, dec);
    aux_same_step(what + ", init_reach", first,
                  priv_dae_lin_reach(sys, R0, y0, R0.center().expand_dims(-1).zeros_like(),
                                     y0.zeros_like(), problem.input_set, u_trans, dec, alg));
    // post: from the step before, both sets reduced
    DaeStep before = first;
    for (int k = 1; k <= 2; ++k) {
        const std::string tag = what + ", post " + std::to_string(k);
        const DaeStep raw =
            priv_dae_lin_reach(sys, before.time_point, before.algebraic.center().expand_dims(-1),
                               before.error_x, before.error_y, problem.input_set, row(k), dec, alg);
        const DaeStep next = sys.post(before, problem, row(k), alg, dec);
        test::check(
            oracle::agree(tag + ": the set at its end", next.time_point,
                          cora::lean::Zonotope(raw.time_point).reduce(alg.zonotope_order)) &&
                oracle::agree(tag + ": the set over it", next.time_interval,
                              cora::lean::Zonotope(raw.time_interval).reduce(alg.zonotope_order)),
            tag + ": the sets reduced");
        test::check(oracle::agree(tag + ": algebraic", next.algebraic,
                                  cora::lean::Zonotope(raw.algebraic)) &&
                        oracle::agree(tag + ": error x", next.error_x, raw.error_x) &&
                        oracle::agree(tag + ": error y", next.error_y, raw.error_y),
                    tag + ": the rest of the step");
        before = next;
    }
}

/// x' = y, 0 = y - x^2.
NonlinDASys square_system() {
    return NonlinDASys(
        [](const Vars &, const Vars &y, const Vars &) { return Vars{y[0]}; },
        [](const Vars &x, const Vars &y, const Vars &) { return Vars{y[0] - x[0] * x[0]}; }, 1, 0,
        1);
}

/// x1' = y1 + u, x2' = -x1 y2, 0 = y1 - x2^2 - u, 0 = y2 + y1 - x1.
NonlinDASys input_system() {
    return NonlinDASys([](const Vars &x, const Vars &y,
                          const Vars &u) { return Vars{y[0] + u[0], -1 * x[0] * y[1]}; },
                       [](const Vars &x, const Vars &y, const Vars &u) {
                           return Vars{y[0] - x[1] * x[1] - u[0], y[1] + y[0] - x[0]};
                       },
                       2, 1, 2);
}

/// x1' = y1, x2' = y2, 0 = y1 - y2, 0 = y2 - x2^2; one unused input.
NonlinDASys coupled_system() {
    return NonlinDASys([](const Vars &, const Vars &y, const Vars &) { return Vars{y[0], y[1]}; },
                       [](const Vars &x, const Vars &y, const Vars &) {
                           return Vars{y[0] - y[1], y[1] - x[1] * x[1]};
                       },
                       2, 1, 2);
}

/// Its subsystems: (x1, y1) reading y2 as its input, and (x2, y2) with an unused input.
DaeDecomposition coupled_decomposition() {
    const NonlinDASys first(
        [](const Vars &, const Vars &y, const Vars &) { return Vars{y[0]}; },
        [](const Vars &, const Vars &y, const Vars &u) { return Vars{y[0] - u[0]}; }, 1, 1, 1);
    const NonlinDASys second(
        [](const Vars &, const Vars &y, const Vars &) { return Vars{y[0]}; },
        [](const Vars &x, const Vars &y, const Vars &) { return Vars{y[0] - x[0] * x[0]}; }, 1, 1,
        1);
    const Tensor zero = Tensor::from_data({0.0}, {1, 1});
    return {{{first, Tensor::from_data({1.0, 0.0}, {1, 2}), Tensor::from_data({1.0, 0.0}, {1, 2}),
              zero, Tensor::from_data({0.0, 1.0}, {1, 2}), zero},
             {second, Tensor::from_data({0.0, 1.0}, {1, 2}), Tensor::from_data({0.0, 1.0}, {1, 2}),
              zero, Tensor::from_data({0.0, 0.0}, {1, 2}), zero}},
            Tensor::from_data({0.0}, {1})};
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("zonotope.reduce", [](oracle::Random &) {
        // the lean backend only, with eigen's exponential for the affine step
        if (oracle::pass() != "lean") {
            return;
        }
        priv_affine_step_set_expm([](const Tensor &M) {
            const std::vector<double> data = M.data();
            std::vector<double> e;
            {
                const BackendScope eigen("eigen");
                e = Tensor::from_data(data, M.shape()).expm().data();
            }
            return Tensor::from_data(e, M.shape());
        });
        // no inputs, at a small order
        const alg::DaeLinearization small{.time_step = 0.01, .zonotope_order = 1};
        aux_compare("square", square_system(),
                    {.initial_set = Zonotope(Tensor::from_data({0.4}, {1}),
                                             Tensor::from_data({0.2, 0.05, -0.03}, {3, 1})),
                     .t_final = 0.03,
                     .y0_guess = Tensor::from_data({0.0}, {1})},
                    small);
        // an input set and an input per step
        const alg::DaeLinearization two{.time_step = 0.02, .zonotope_order = 2};
        aux_compare(
            "inputs", input_system(),
            {.initial_set = Zonotope(Tensor::from_data({0.3, 0.5}, {2}),
                                     Tensor::from_data({0.05, 0.0, 0.01, 0.02, 0.0, 0.03}, {3, 2})),
             .input_set =
                 Zonotope(Tensor::from_data({0.1}, {1}), Tensor::from_data({0.02}, {1, 1})),
             .t_final = 0.06,
             .input = Tensor::from_data({0.0, 0.5, -0.25}, {3, 1}),
             .y0_guess = Tensor::from_data({0.2, 0.1}, {2})},
            two);
        // a decomposition
        const DaeDecomposition dec = coupled_decomposition();
        aux_compare("coupled, decomposed", coupled_system(),
                    {.initial_set = Zonotope(Tensor::from_data({0.1, 0.3}, {2}),
                                             Tensor::from_data({0.05, 0.0, 0.0, 0.05}, {2, 2})),
                     .input_set = Zonotope(Tensor::from_data({0.0}, {1}), Tensor::zeros({0, 1})),
                     .t_final = 0.03,
                     .y0_guess = Tensor::from_data({0.0, 0.0}, {2})},
                    small, &dec);
        priv_affine_step_set_expm({});
    });
    return test::finish("init_reach and post of a DAE against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
