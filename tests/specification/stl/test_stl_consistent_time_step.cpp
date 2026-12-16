// test_stl_consistent_time_step - the windows of a formula moved to multiples of a time step

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: specification/@stl/consistentTimeStep.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "testing.h"

#include <limits>
#include <string>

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
    check(phi.consistent_time_step(0.5).isequal(~p.globally(StlInterval(0, 1.5)) &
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

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_stl_consistent_time_step");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
