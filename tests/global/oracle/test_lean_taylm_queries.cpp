// test_lean_taylm_queries - empty and representsa of Taylor models
//
// Random boxes and zonotopes as Taylor models, points and the empty models against CORALean: the
// empty models' terms and remainder and the two verdicts. support_function is not compared: the
// oracle adds the models without merging their terms and its bound is wider.

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@taylm/empty.m
// ORACLE: contSet/@taylm/representsa.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/taylm.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/taylm/taylm.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <vector>

using namespace cora;
using namespace cora::sets;

namespace oracle = test::oracle;
namespace lean = cora::lean;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Models = std::vector<cora::sets::Taylm>;

std::vector<lean::Taylm> aux_lean(const Models &T) {
    return std::vector<lean::Taylm>(T.begin(), T.end());
}

/// The verdicts on the models against the oracle's.
void aux_queries(const Models &T) {
    for (const char *type : {"emptySet", "point"}) {
        oracle::check(cora::sets::Taylm::representsa(T, type),
                      lean::Taylm::representsa(aux_lean(T), type));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("taylm.representsa")) {
        return 0;
    }
    oracle::run("taylmQueries", [](oracle::Random &rnd) {
        for (int64_t n = 1; n <= 3; ++n) {
            aux_queries(cora::sets::Taylm::from_interval(rnd.box(n)));
            aux_queries(cora::sets::Taylm::from_zonotope(rnd.zonotope(n, 4)));
            aux_queries(cora::sets::Taylm::empty(n));
            const Tensor c = rnd.point(n);
            aux_queries(cora::sets::Taylm::from_interval(Interval(c, c)));
            // the empty models themselves
            const Models mine = cora::sets::Taylm::empty(n);
            const std::vector<lean::Taylm> theirs = lean::Taylm::empty(n);
            test::check(mine.size() == theirs.size(), "empty: n models");
            for (std::size_t i = 0; i < theirs.size() && i < mine.size(); ++i) {
                test::check(mine[i].get_coef().size() == theirs[i].terms().size(), "empty: terms");
                oracle::check(mine[i].remainder()[0], theirs[i].remainder()[0]);
                oracle::check(mine[i].remainder()[1], theirs[i].remainder()[1]);
            }
        }
    });
    return test::finish("lean taylm queries");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
