// test_stl_stl2rtl - the formula of reachset temporal logic of a formula of signal temporal logic

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Benedikt Seidl
// CORA: specification/@stl/stl2rtl.m
// PROPERTY: specification/@stl/stl2rtl.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/specification/rtl.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "stl_temporal_testing.h"
#include "testing.h"

#include <cmath>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether every disjunct is X[a] A(phi), a a multiple of 1/2 and phi without temporal operator.
bool well_formed(const std::vector<std::vector<Rtl>> &clauses) {
    for (const auto &clause : clauses) {
        for (const Rtl &d : clause) {
            if (d.kind() != RtlKind::next || d.lhs().kind() != RtlKind::all ||
                d.lhs().formula().temporal() || 2 * d.time() != std::floor(2 * d.time())) {
                return false;
            }
        }
    }
    return true;
}

/// The groups of Lemma 2, the clauses, the property on random formulas, invalid steps.
void run(const std::string &b) {
    const auto x = StlExpr::variables("x", 2);
    const Stl p = x[0] < 5.0, q = x[1] > 0.0;
    // G[0, 1] reads the set over the first step, a predicate the set at time 0
    check(p.globally(StlInterval(0, 1)).stl2rtl(1).first.to_string() == "X[0.5](A(x1 < 5))",
          b + ": G[0, 1]");
    check(p.stl2rtl(1).first.to_string() == "X[0](A(x1 < 5))", b + ": a predicate");
    // one clause, two groups: p at step 0, q at step 1
    const auto [psi, clauses] = (p | q.next(2)).stl2rtl(2);
    check(clauses.size() == 1 && clauses[0].size() == 2 &&
              psi.to_string() == "(X[0](A(x1 < 5)) | X[1](A(x2 > 0)))",
          b + ": two groups, " + psi.to_string());
    // finally and globally of one group share the operand of finally
    const auto [chi, c2] =
        (p.finally(StlInterval(0, 1)) | q.globally(StlInterval(0, 1))).stl2rtl(1);
    check(chi.to_string() == "(X[0.5](A(x1 < 5)) | X[0.5](A(((x2 > 0) | (x1 < 5)))))",
          b + ": F and G, " + chi.to_string());
    // a conjunction is two clauses; a formula in sampled time is taken as it is
    check((p & q).stl2rtl(1).second.size() == 2, b + ": two clauses");
    check(p.next(1).stl2rtl(0.5, true).first.to_string() == "X[1](A(x1 < 5))", b + ": is_sampled");
    // every random formula gives disjuncts X[a] A(phi), or is refused as too large
    Rng rng(3);
    bool ok = true;
    int converted = 0;
    for (int k = 0; k < 40; ++k) {
        const Stl phi = stl_test::random_temporal(rng, 3);
        try {
            ok = ok && well_formed(phi.stl2rtl(0.25).second);
            ++converted;
        } catch (const Error &e) {
            ok = ok && e.id() == Error::not_supported;
        }
    }
    check(ok && converted > 20, b + ": the form of Lemma 2, " + std::to_string(converted));
    // a moderately nested formula converts within a bounded size; a deeply nested one is refused
    const Stl nested =
        (p.until(q, StlInterval(0, 1)) & q.globally(StlInterval(1, 2))).finally(StlInterval(0, 1));
    const auto [nu, nc] = nested.stl2rtl(1.0);
    check(nc.size() < 100000 && well_formed(nc),
          b + ": a nested formula, " + std::to_string(nc.size()) + " clauses");
    const Stl deep =
        ((p.release(q, StlInterval(0.5, 1.5)) & q.next(0.25)).release(p, StlInterval(0.5, 0.75)));
    check(test::raises([&] { (void)deep.stl2rtl(0.25); }, Error::not_supported),
          b + ": a formula whose normal form explodes");
    check(test::raises([&] { (void)p.stl2rtl(0); }, Error::wrong_value), b + ": a zero step");
    ChecksScope off(false);
    check(p.stl2rtl(1).second.size() == 1, b + ": checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_stl_stl2rtl");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
