// test_stl_eval_predicates - the predicates a reachable set decides, made true or false

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Benedikt Seidl
// CORA: specification/@stl/evalPredicates.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/kleene.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "testing.h"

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

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_stl_eval_predicates");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
