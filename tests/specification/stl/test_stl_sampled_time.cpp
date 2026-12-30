// test_stl_sampled_time - the formula in sampled time: next and windows of one step

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   30-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Benedikt Seidl
// CORA: specification/@stl/sampledTime.m
// PROPERTY: specification/@stl/sampledTime.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/specification/kleene.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "stl_temporal_testing.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Single steps, next, the rewriting into the form of sampled time, the tables, invalid steps.
void run(const std::string &b) {
    const auto x = StlExpr::variables("x", 2);
    const Stl p = x[0] < 5.0, q = x[1] > 0.0;
    const StlInterval one(0, 1);
    // a window of one step over a predicate stays; a next counts steps
    check(p.finally(one).sampled_time(1).isequal(p.finally(one)), b + ": F[0, 1] stays");
    check(p.globally(StlInterval(0, 0.5)).sampled_time(0.5).isequal(p.globally(one)),
          b + ": G[0, 0.5] is one step of 0.5");
    check(p.next(2).sampled_time(0.5).isequal(p.next(4)), b + ": next by 4 steps");
    check((p & q).sampled_time(1).isequal(p & q), b + ": no temporal operator");
    // a longer window becomes nested steps: G[0, 2] p
    const Stl g = p.globally(StlInterval(0, 2)).sampled_time(1);
    check(stl_test::is_sampled(g) && g.maximum_time() == 2, b + ": G[0, 2], " + g.to_string());
    // every random formula becomes one of sampled time with the same horizon or less
    Rng rng(5);
    bool form = true;
    for (int k = 0; k < 60; ++k) {
        const Stl phi = stl_test::random_temporal(rng, 3);
        const Stl s = phi.sampled_time(0.25);
        form = form && stl_test::is_sampled(s);
    }
    check(form, b + ": the form of sampled time");
    // G[0, 1] over a release from 0: the second operand holds over the first step on every branch
    const Stl below = x[0] < 0.0, above = x[0] > 0.0;
    const Stl gr = below.release(above, one).globally(one).sampled_time(1);
    check(gr.kind() == StlKind::and_ && gr.lhs().isequal(above.globally(one)),
          b + ": G over R, " + gr.to_string());
    // a release from one step on, on x(t) = t: nothing looks at the time 1 (rules 3, 13, 15)
    const Stl late = (x[0] >= 1.0).release(x[0] > 10.0, StlInterval(1, 2));
    const Stl later = (x[0] >= 2.0).release(x[0] > 10.0, StlInterval(1, 2));
    const Tensor line = Tensor::from_data({0.0, 1.0, 2.0, 3.0, 4.0}, {5, 1});
    const std::vector<double> at{0.0, 1.0, 2.0, 3.0, 4.0};
    for (const Stl &phi : {late, later.finally(one), late.globally(one)}) {
        check(!phi.model_check_trace(line, at), b + ": the trace violates " + phi.to_string());
        check(!phi.sampled_time(1).model_check_trace(line, at),
              b + ": and its sampled time, " + phi.sampled_time(1).to_string());
    }
    // tables of the predicates decide parts on the way
    const Stl h = p.globally(StlInterval(0, 2)).assign_identifiers().first;
    const Stl d = h.sampled_time(1, StlNnf::compute, {{Kleene::true_, Kleene::true_}});
    check(d.kind() == StlKind::true_, b + ": decided by the table, " + d.to_string());
    check(p.finally(one).sampled_time(1, StlNnf::given).isequal(p.finally(one)), b + ": nnf given");
    check(test::raises([&] { (void)p.sampled_time(-1); }, Error::wrong_value),
          b + ": a negative step");
    ChecksScope off(false);
    check(p.next(2).sampled_time(0.5).isequal(p.next(4)), b + ": checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_stl_sampled_time");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
