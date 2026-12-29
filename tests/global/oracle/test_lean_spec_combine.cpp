// test_lean_spec_combine - the sets of combine_atomic_propositions against CORALean
//
// combine_atomic_propositions keeps the formula and turns each linear comparison into the
// proposition of its polytope. The polytope of every proposition is CORALean's convert2set of the
// comparison, bit for bit, whose states CORALean proves to contain every state that satisfies it
// (`STL.Tree.mem_convert2setFloat`). A certificate of the kind `reals`.

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: specification/@stl/combineAtomicPropositions.m [reals]


// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/stl.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/specification/atomic_proposition.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "oracle_testing.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using cora::sets::Polytope;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// One linear comparison of random coefficients over x1, x2, x3.
Stl aux_comparison(oracle::Random &rnd, const std::vector<StlExpr> &x, int k) {
    const StlExpr l = StlExpr(rnd.scalar()) * x[k % 3] + x[(k + 1) % 3] * StlExpr(rnd.scalar());
    const StlExpr r = StlExpr(rnd.scalar());
    return k % 4 == 0 ? l < r : k % 4 == 1 ? l <= r : k % 4 == 2 ? l > r : l >= r;
}

void aux_combine(oracle::Random &rnd) {
    const std::vector<StlExpr> x = StlExpr::variables("x", 3);
    for (int trial = 0; trial < 5; ++trial) {
        std::vector<Stl> c;
        for (int k = 0; k < 4; ++k) {
            c.push_back(aux_comparison(rnd, x, trial + k));
        }
        // every operator over the four comparisons
        const Stl phi = c[0].globally(StlInterval(1, 2)).and_(c[1].not_()).until(
            c[2].next(1).or_(c[3].finally(StlInterval(0, 1))), StlInterval(0, 2));
        const auto [psi, propositions] = phi.combine_atomic_propositions();
        test::check(psi.to_string() == phi.to_string() && propositions.size() == c.size(),
                    "combineAtomicPropositions: the formula keeps its text");
        for (const Stl &comparison : c) {
            const Polytope P =
                propositions.at(comparison.to_string()).set().as<Polytope>();
            const cora::Json theirs =
                lean::ask("stl.convert2set",
                          {{"n", lean::Wire(3)},
                           {"phi", lean::Wire(lean::stl_json(comparison), "")}})
                    .get<cora::Json>("P");
            // the coefficients round, so bit for bit on lean
            if (oracle::pass() == "lean") {
                test::check(lean::Wire(P.A()).json.at("data").dump() ==
                                    theirs.at("A").at("data").dump() &&
                                lean::Wire(P.b()).json.at("data").dump() ==
                                    theirs.at("b").at("data").dump(),
                            "combineAtomicPropositions: the set of a comparison");
            }
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("stl.convert2set")) {
        return test::finish("lean spec combine");
    }
    oracle::run("stl.convert2set", aux_combine);
    return test::finish("lean spec combine");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
