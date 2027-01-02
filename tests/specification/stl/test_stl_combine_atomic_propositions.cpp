// test_stl_combine_atomic_propositions - the comparisons of a formula as atomic propositions

// Authors:       Claude Opus 5.5, Claude Opus 5.6
// Written:       15-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/@stl/combineAtomicPropositions.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/atomic_proposition.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::specification;
using cora::sets::Interval;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// CORA's case, a proposition kept, every operator, and the proposition's own checks.
void run(const std::string &b) {
    const auto x = StlExpr::variables("x", 3);
    const Stl p1 =
        ((x[0] < 5.0) & (x[1] > 7.0)).globally(StlInterval(1, 2)).finally(StlInterval(2, 3));
    const auto [e1, m1] = p1.combine_atomic_propositions();
    const Stl inner = e1.lhs().lhs();
    check(e1.kind() == StlKind::finally && e1.lhs().kind() == StlKind::globally &&
              inner.lhs().kind() == StlKind::proposition && inner.lhs().name() == "x1 < 5" &&
              inner.rhs().name() == "x2 > 7",
          b + ": CORA's case, " + e1.to_string());
    check(e1.to_string() == p1.to_string() && m1.size() == 2, b + ": the same text, two names");
    // the proposition of x1 < 5 reads the first dimension of a state
    const AtomicProposition &ap1 = m1.at("x1 < 5");
    check(ap1.can_be_true(Interval(test::vec({4, 0, 0}), test::vec({4.5, 9, 9}))) &&
              !ap1.can_be_true(Interval(test::vec({6, 0, 0}), test::vec({7, 9, 9}))),
          b + ": the set of x1 < 5");
    // a proposition already in the formula keeps its name; every operator is kept
    const Stl q =
        Stl::proposition("q", AtomicProposition(Interval(test::vec({0}), test::vec({1}))));
    const Stl phi =
        (~q).until(x[2] >= 0.0, StlInterval(0, 1)) | q.release(q, StlInterval(1, 2)).next(1);
    const auto [e2, m2] = phi.combine_atomic_propositions();
    check(m2.size() == 2 && m2.contains("q") && m2.contains("x3 >= 0"), b + ": q and x3 >= 0");
    check(e2.to_string() == phi.to_string(), b + ": all operators, " + e2.to_string());
    const auto [e3, m3] = Stl(true).combine_atomic_propositions();
    check(e3.kind() == StlKind::true_ && m3.empty(), b + ": a constant");
    check(test::raises(
              [] {
                  (void)Stl::proposition(
                      "", AtomicProposition(Interval(test::vec({0}), test::vec({1}))));
              },
              Error::wrong_input_in_constructor),
          b + ": an empty name");
    // close thresholds are two propositions, and close windows two texts
    const Stl close = (x[0] < 0.200004) & (x[0] < 0.200001);
    check(close.combine_atomic_propositions().second.size() == 2, b + ": close thresholds");
    check((x[0] < 1.0).globally(StlInterval(0, 1.0000001)).to_string() !=
              (x[0] < 1.0).globally(StlInterval(0, 1)).to_string(),
          b + ": close windows");
    // a state between the two thresholds violates the formula in either order
    dynamics::ReachSet<> R;
    R.time_step = 0.5;
    const sets::Zonotope point(test::vec({0.200002, 0, 0}), Tensor::zeros({0, 3}));
    R.time_point = {point, point, point};
    R.time_interval = {point, point};
    const Stl g1 = (x[0] < 0.200004).globally(StlInterval(0, 1)),
              g2 = (x[0] < 0.200001).globally(StlInterval(0, 1));
    for (const std::string method : {"signals", "rtl", "incremental"}) {
        check(!(g1 & g2).model_check_reach_set(R, method) &&
                  !(g2 & g1).model_check_reach_set(R, method),
              b + ": between the thresholds, " + method);
        check(g1.model_check_reach_set(R, method), b + ": below the larger one, " + method);
    }
    ChecksScope off(false);
    check(p1.combine_atomic_propositions().second.size() == 2, b + ": checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_stl_combine_atomic_propositions");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
