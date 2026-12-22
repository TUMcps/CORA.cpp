// test_nonlinear_sys_domain - reach refuses dynamics that leave their domain on a box
//
// The check of every step (CORALean's DynExpr.isRegularCheck): a divisor and the base of a negative
// power exclude 0, log and sqrt need an argument above 0 (0 itself is refused), tan no pole. A box
// that touches the boundary is refused with Error::out_of_domain, one a little inside is not; a
// run that leaves the domain fails; a total f is not checked.

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <functional>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vars = std::vector<Expr>;

/// x' = g(x), one state.
NonlinearSys scalar(const std::function<Expr(const Expr &)> &g) {
    return NonlinearSys([g](const Vars &x, const Vars &) { return Vars{g(x[0])}; }, 1, 0);
}

Zonotope box(double lo, double hi) {
    return {Tensor::from_data({0.5 * (lo + hi)}, {1}),
            Tensor::from_data({0.5 * (hi - lo)}, {1, 1})};
}

/// Whether a step of the algorithm from [lo, hi] raises out_of_domain.
bool refuses(const NonlinearSys &sys, double lo, double hi, const alg::Linearization &alg) {
    try {
        sys.init_reach(box(lo, hi), std::nullopt, alg);
    } catch (const Error &e) {
        return e.id() == Error::out_of_domain;
    }
    return false;
}

alg::Linearization aux_alg(alg::ErrorBound bound, alg::LinearStep step) {
    alg::Linearization alg;
    alg.time_step = 0x1p-10;
    alg.error_bound = bound;
    alg.linear_step = step;
    return alg;
}

/// The boundary of the domain: refused on it, accepted inside, by every step of alg lin.
void aux_boundary() {
    for (const alg::LinearStep step : {alg::LinearStep::closed_form, alg::LinearStep::cora}) {
        for (const alg::ErrorBound bound : {alg::ErrorBound::region, alg::ErrorBound::loop}) {
            const alg::Linearization alg = aux_alg(bound, step);
            const auto check = [&](const std::string &what, const NonlinearSys &sys, double lo,
                                   double hi, double inside_lo, double inside_hi) {
                test::check(refuses(sys, lo, hi, alg), what + " on its boundary is refused");
                test::check(!refuses(sys, inside_lo, inside_hi, alg), what + " inside is served");
            };
            check("log", scalar([](const Expr &x) { return log(x); }), 0.0, 1.0, 0.5, 1.0);
            check("sqrt", scalar([](const Expr &x) { return sqrt(x); }), 0.0, 1.0, 0.5, 1.0);
            check("division", scalar([](const Expr &x) { return 1 / x; }), -0.5, 0.5, 0.5, 1.0);
            check("x^-3", scalar([](const Expr &x) { return pow(x, -3); }), -0.5, 0.0, 0.5, 1.0);
            check("tan", scalar([](const Expr &x) { return tan(x); }), 1.4, 1.7, 0.1, 0.3);
            check("a real power", scalar([](const Expr &x) { return pow(x, 1.5); }), 0.0, 1.0, 0.5,
                  1.0);
        }
    }
}

/// Whether reach raises out_of_domain.
bool leaves(const NonlinearSys &sys, const ReachProblem<> &problem) {
    alg::Linearization alg;
    alg.time_step = 0x1p-7;
    try {
        sys.reach(problem, alg);
    } catch (const Error &e) {
        return e.id() == Error::out_of_domain;
    }
    return false;
}

/// A run that leaves the domain fails at the step that does; lin-adaptive halves its steps at the
/// pole and fails before the horizon, or at once where the start set already leaves the domain.
void aux_leaves() {
    // x' = -1 runs to 0, where log(x) of the second state is not defined
    const NonlinearSys drift([](const Vars &x, const Vars &) { return Vars{Expr(-1), log(x[0])}; },
                             2, 0);
    const ReachProblem<> into_log{
        .initial_set = Zonotope(Tensor({0.125, 0.0}), Tensor({{0x1p-6, 0.0}, {0.0, 0x1p-6}})),
        .input_set = std::nullopt,
        .t_final = 0.25};
    test::check(leaves(drift, into_log), "a fixed step runs out of the domain of log");
    // x' = -1 / x reaches the pole at 0 before the horizon
    const NonlinearSys pole = scalar([](const Expr &x) { return -(1 / x); });
    test::check(test::raises(
                    [&] {
                        pole.reach({.initial_set = box(0.1, 0.15),
                                    .input_set = std::nullopt,
                                    .t_final = 0.25},
                                   alg::LinearizationAdaptive{});
                    },
                    Error::reach_set_explosion),
                "lin-adaptive does not pass the pole");
    test::check(
        test::throws([&] {
            scalar([](const Expr &x) { return log(x); })
                .reach({.initial_set = box(0.0, 1.0), .input_set = std::nullopt, .t_final = 0.1},
                       alg::LinearizationAdaptive{});
        }),
        "lin-adaptive refuses a start set on the boundary");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    aux_boundary();
    aux_leaves();
    return test::finish("nonlinearSys domain");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
