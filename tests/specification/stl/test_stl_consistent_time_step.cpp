// test_stl_consistent_time_step - the windows of a formula moved to multiples of a time step

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   29-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: specification/@stl/consistentTimeStep.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "stl_exact_testing.h"
#include "testing.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Inward and outward rounding, next, multiples kept, the connectives, invalid steps.
void run(const std::string &b) {
    const auto x = StlExpr::variables("x", 2);
    const Stl p = x[0] < 5.0, q = x[1] > 0.0;
    const StlInterval w(0.25, 1.3);
    // until and finally shrink, release and globally grow
    check(p.until(q, w).consistent_time_step(0.5).isequal(p.until(q, StlInterval(0.5, 1.0))),
          b + ": until shrinks");
    check(p.finally(w).consistent_time_step(0.5).isequal(p.finally(StlInterval(0.5, 1.0))),
          b + ": finally shrinks");
    check(p.release(q, w).consistent_time_step(0.5).isequal(p.release(q, StlInterval(0, 1.5))),
          b + ": release grows");
    check(p.globally(w).consistent_time_step(0.5).isequal(p.globally(StlInterval(0, 1.5))),
          b + ": globally grows");
    // a next between multiples becomes a globally over both; on a multiple it stays
    check(p.next(0.75).consistent_time_step(0.5).isequal(p.globally(StlInterval(0.5, 1.0))),
          b + ": next between multiples");
    check(p.next(1.0).consistent_time_step(0.5).isequal(p.next(1.0)), b + ": next on a multiple");
    // a bound near a multiple k dt becomes k dt, as in CORA: here 3 * 0.1, not the double 0.3
    check(p.finally(StlInterval(0.3, 0.6))
              .consistent_time_step(0.1)
              .isequal(p.finally(StlInterval(3 * 0.1, 6 * 0.1))),
          b + ": 0.3 is a multiple of 0.1");
    // a finally whose window holds no multiple can never hold
    check(p.finally(StlInterval(0.25, 0.25)).consistent_time_step(0.5).kind() == StlKind::false_,
          b + ": an empty window");
    const Stl phi = ~p.globally(w) & (q | p.finally(w));
    // the negated globally becomes a finally of the negated predicate, which shrinks
    const Stl not_p = p.not_().negation_normal_form();
    check(phi.consistent_time_step(0.5).isequal(not_p.finally(StlInterval(0.5, 1.0)) &
                                                (q | p.finally(StlInterval(0.5, 1.0)))),
          b + ": the connectives");
    check((p & q).consistent_time_step(0.5).isequal(p & q), b + ": no temporal operator");
    // invalid steps
    check(test::raises([&] { (void)p.consistent_time_step(0); }, Error::wrong_value),
          b + ": a zero step");
    check(
        test::raises([&] { (void)p.consistent_time_step(std::numeric_limits<double>::infinity()); },
                     Error::wrong_value),
        b + ": an infinite step");
    ChecksScope off(false);
    check(p.next(1.0).consistent_time_step(0.5).isequal(p.next(1.0)), b + ": checks off");
}

/// The negation of a window off the grid: its result must not accept what the formula refuses (CORA
/// shrinks the window under the negation and accepts it).
void run_negated(const std::string &b) {
    const auto x = StlExpr::variables("x", 1);
    const Stl phi = (x[0] > 0.0).finally(StlInterval(0.5, 1.5)).not_();
    const Stl psi = phi.consistent_time_step(1.0);
    check(psi.isequal((x[0] <= 0.0).globally(StlInterval(0, 2))), b + ": the window grows");
    // x > 0 at 0.5 only
    const std::vector<double> t = {0.0, 0.5, 1.0, 1.5, 2.0};
    const Tensor X = Tensor::from_data({-1.0, 1.0, -1.0, -1.0, -1.0}, {5, 1});
    check(!phi.model_check_trace(X, t), b + ": the formula is violated");
    check(!psi.model_check_trace(X, t), b + ": and so is its result");
}

/// A signal that satisfies the result satisfies the formula, over signals of eighths.
void run_random(const std::string &b) {
    Rng rng(29);
    int64_t accepted = 0;
    for (int trial = 0; trial < 600; ++trial) {
        const Stl phi = stl_exact::random_formula(rng, 1 + static_cast<int>(trial % 3));
        for (const double dt : {0.25, 0.5, 1.0}) {
            const Stl psi = phi.consistent_time_step(dt);
            const double horizon = std::max(phi.maximum_time(), psi.maximum_time());
            const auto n = stl_exact::units(horizon) + 1;
            for (int k = 0; k < 5; ++k) {
                const stl_exact::Signal s = stl_exact::random_signal(rng, n);
                if (stl_exact::holds(psi, s, 0)) {
                    ++accepted;
                    check(stl_exact::holds(phi, s, 0), b + ": " + phi.to_string() +
                                                           " refuses what " + psi.to_string() +
                                                           " accepts");
                }
            }
        }
    }
    check(accepted > 1000, b + ": the signals satisfy often enough");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    run_negated("eigen");
    run_random("eigen");
    return test::finish("test_stl_consistent_time_step");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
