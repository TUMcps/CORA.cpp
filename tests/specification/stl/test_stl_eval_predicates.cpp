// test_stl_eval_predicates - the predicates a reachable set decides, made true or false

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   29-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Benedikt Seidl
// CORA: specification/@stl/evalPredicates.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/specification/kleene.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "stl_exact_testing.h"
#include "testing.h"

#include <cmath>
#include <cstdint>
#include <string>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

const Kleene T = Kleene::true_, U = Kleene::unknown, F = Kleene::false_;

/// Globally, finally, next, the connectives, tables too short, nothing decided.
void run(const std::string &b) {
    const auto x = StlExpr::variables("x", 2);
    const Stl p = (x[0] < 5.0), q = (x[1] > 0.0);
    // the parts numbered: p is 1 (and q 2)
    const Stl g = p.globally(StlInterval(0, 2)).assign_identifiers().first;
    check(g.eval_predicates({{T, T, U}}).kind() == StlKind::true_, b + ": G holds on all steps");
    check(g.eval_predicates({{T, U, U}}).isequal(g), b + ": G undecided");
    check(g.eval_predicates({{T, U, T}}, {{U, F, U}}).kind() == StlKind::false_,
          b + ": G fails at a time point");
    const Stl f = p.finally(StlInterval(0, 2)).assign_identifiers().first;
    check(f.eval_predicates({{U, U}}, {{U, T, U}}).kind() == StlKind::true_,
          b + ": F holds at a time point");
    check(f.eval_predicates({{F, F}}).kind() == StlKind::false_, b + ": F fails on all steps");
    // a part read at step 0, and one a step later
    const Stl n = (p & q.next(1)).assign_identifiers().first;
    check(n.eval_predicates({{U, U}, {U, U}}, {{T, U}, {U, F}}).kind() == StlKind::false_,
          b + ": q fails at step 1");
    check(n.eval_predicates({{U, U}, {U, U}}, {{T, U}, {U, T}}).kind() == StlKind::true_,
          b + ": both hold");
    // steps outside a table, or a table without the part, are unknown
    check(g.eval_predicates({{T}}).isequal(g), b + ": a short table");
    check(n.eval_predicates({}).isequal(n), b + ": no table");
    const Stl o = (p | q).globally(StlInterval(0, 1)).assign_identifiers().first;
    check(o.eval_predicates({{T}}).kind() == StlKind::true_, b + ": a part with | inside");
    // a window that is no whole number of steps is refused
    const Stl half = p.globally(StlInterval(0, 0.5)).assign_identifiers().first;
    check(test::raises([&] { (void)half.eval_predicates({{T}}); }, Error::wrong_value),
          b + ": a window of half a step");
    ChecksScope off(false);
    check(g.eval_predicates({{T, T}}).kind() == StlKind::true_, b + ": checks off");
}

/// A window of length 0 is decided by its time point alone (CORA: globally true and finally false
/// whatever the point says).
void run_point_window(const std::string &b) {
    const auto x = StlExpr::variables("x", 1);
    const Stl p = (x[0] < 0.0);
    const Stl g = p.globally(StlInterval(1, 1)).assign_identifiers().first;
    check(g.eval_predicates({{F, F}}, {{T, F, F}}).kind() == StlKind::false_, b + ": G at a point");
    check(g.eval_predicates({{F, F}}, {{F, T, F}}).kind() == StlKind::true_, b + ": G true there");
    check(g.eval_predicates({{T, T}}).isequal(g), b + ": G unknown at the point");
    const Stl f = p.finally(StlInterval(1, 1)).assign_identifiers().first;
    check(f.eval_predicates({{T, T}}, {{T, U, T}}).isequal(f), b + ": F unknown at the point");
    check(f.eval_predicates({{T, T}}, {{T, F, T}}).kind() == StlKind::false_,
          b + ": F false there");
}

/// A random formula of connectives, next, finally and globally with windows of whole steps.
Stl random_steps(Rng &rng, int depth) {
    if (depth == 0) {
        const Stl p = stl_exact::random_predicate(rng);
        return stl_exact::pick(rng, 4) == 0 ? p.or_(stl_exact::random_predicate(rng).not_()) : p;
    }
    const Stl a = random_steps(rng, depth - 1);
    const auto from = static_cast<double>(stl_exact::pick(rng, 3));
    const double to = from + static_cast<double>(stl_exact::pick(rng, 3));
    switch (stl_exact::pick(rng, 5)) {
    case 0:
        return a.and_(random_steps(rng, depth - 1));
    case 1:
        return a.or_(random_steps(rng, depth - 1));
    case 2:
        return a.finally(StlInterval(from, to));
    case 3:
        return a.globally(StlInterval(from, to));
    default:
        return a.next(from);
    }
}

/// With the tables of a signal of eighths (steps of 1), the replaced formula holds exactly if the
/// formula does; some entries of the tables left unknown.
void run_random(const std::string &b) {
    Rng rng(31);
    int64_t decided = 0;
    for (int trial = 0; trial < 2000; ++trial) {
        const auto [phi, parts] = random_steps(rng, 1 + trial % 3).assign_identifiers();
        const int64_t steps = std::llround(phi.maximum_time()) + 1;
        const stl_exact::Signal s = stl_exact::random_signal(rng, steps * stl_exact::kUnits + 1);
        PredicateTable ti, tp;
        for (const Stl &part : parts) {
            ti.emplace_back();
            tp.emplace_back();
            // all of a step, and its first time point
            for (int64_t k = 0; k < steps; ++k) {
                const int64_t a = k * stl_exact::kUnits;
                int64_t n = 0;
                for (int64_t i = a; i <= a + stl_exact::kUnits; ++i) {
                    n += stl_exact::holds(part, s, i) ? 1 : 0;
                }
                const Kleene all = n == 0 ? F : n == stl_exact::kUnits + 1 ? T : U;
                ti.back().push_back(stl_exact::pick(rng, 5) == 0 ? U : all);
                const Kleene at = stl_exact::holds(part, s, a) ? T : F;
                tp.back().push_back(stl_exact::pick(rng, 5) == 0 ? U : at);
            }
        }
        const Stl psi = phi.eval_predicates(ti, tp);
        decided += psi.kind() == StlKind::true_ || psi.kind() == StlKind::false_ ? 1 : 0;
        check(stl_exact::holds(psi, s, 0) == stl_exact::holds(phi, s, 0),
              b + ": " + phi.to_string() + " became " + psi.to_string());
    }
    check(decided > 200, b + ": the tables decide often enough");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    run_point_window("eigen");
    run_random("eigen");
    return test::finish("test_stl_eval_predicates");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
