// test_stl_masks - the times at which each proposition matters for a formula

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/@stl/masks.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "cora/specification/atomic_proposition.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using cora::sets::Interval;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether a signal has the cells and values given.
bool is(const FiniteSignal<bool> &s, const std::vector<double> &t, const std::vector<bool> &v) {
    return test::close(test::vec(s.time()), t) &&
           std::vector<bool>(s.value().begin(), s.value().end()) == v;
}

/// A proposition of the name.
Stl prop(const std::string &name) {
    return Stl::proposition(name, AtomicProposition(Interval(test::vec({0}), test::vec({1}))));
}

/// CORA's cases, the directions and the domain, invalid inputs.
void run(const std::string &b) {
    const Stl x = prop("x"), y = prop("y"), z = prop("z");
    const Stl phi1 = x.finally(StlInterval(1.2, 1.4));
    const Stl phi2 = x.until(y & z, StlInterval(2.3, 4));
    const Stl phi3 = phi1.release(~z, StlInterval(0, 1.7));
    const Stl phi4 = phi2.release(~z, StlInterval(0, 1.7));
    check(is(phi1.masks().at("x"), {1.2, 1.4}, {false, true}), b + ": m1 x");
    const auto m2 = phi2.masks();
    check(is(m2.at("x"), {4}, {true}) && is(m2.at("y"), {2.3, 4}, {false, true}) &&
              is(m2.at("z"), {2.3, 4}, {false, true}),
          b + ": m2");
    const auto m3 = phi3.masks();
    check(is(m3.at("x"), {1.2, 3.1}, {false, true}) && is(m3.at("z"), {1.7, 3.1}, {true, false}),
          b + ": m3");
    const auto m4 = phi4.masks();
    check(is(m4.at("x"), {5.7}, {true}) && is(m4.at("y"), {2.3, 5.7}, {false, true}) &&
              is(m4.at("z"), {1.7, 2.3, 5.7}, {true, false, true}),
          b + ": m4");
    // by direction: z occurs negated over [0, 1.7] and plain over [2.3, 5.7]
    check(is(phi4.masks(StlInterval(0.0), "true").at("z"), {2.3, 5.7}, {false, true}) &&
              is(phi4.masks(StlInterval(0.0), "false").at("z"), {1.7, 5.7}, {true, false}),
          b + ": the directions");
    // a domain moves the times; a comparison is named by its text
    check(is(phi1.masks(StlInterval(0, 1)).at("x"), {1.2, 2.4}, {false, true}), b + ": a domain");
    const auto v = StlExpr::variables("v", 1);
    check(is((v[0] < 1.0).next(2).masks().at("v1 < 1"), {2}, {false}), b + ": a point is no cell");
    check(test::raises([&] { (void)phi1.masks(StlInterval(0.0), "maybe"); }, Error::wrong_value),
          b + ": an unknown direction");
    check(test::raises([&] { (void)phi1.masks(StlInterval()); }, Error::wrong_value),
          b + ": an empty domain");
    ChecksScope off(false);
    check(is(phi1.masks().at("x"), {1.2, 1.4}, {false, true}), b + ": checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_stl_masks");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
