// test_lean_taylm_from_sets - Taylor models of intervals and zonotopes against CORALean

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/taylm/from_sets

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/taylm.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/taylm/taylm.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <map>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The model against the oracle's: its terms after `before` and before `after` further variables,
/// without the terms of coefficient zero, and the remainder.
void aux_check(const std::string &what, const Taylm &mine, const lean::Taylm &theirs,
               std::size_t before = 0, std::size_t after = 0) {
    std::map<Taylm::Monomial, double> terms;
    for (const auto &[m, c] : theirs.terms()) {
        if (c != 0.0) {
            Taylm::Monomial padded(before, 0);
            padded.insert(padded.end(), m.begin(), m.end());
            padded.insert(padded.end(), after, 0);
            terms.emplace(padded, c);
        }
    }
    test::check(mine.get_coef() == terms, what + ": the terms");
    test::check(mine.remainder() == theirs.remainder(), what + ": the remainder");
}

/// from_interval of I.
void aux_from_interval(const Interval &I, int order) {
    const std::vector<Taylm> mine = Taylm::from_interval(I, order);
    const std::vector<lean::Taylm> theirs = lean::Taylm::from_interval(I, order);
    test::check(mine.size() == theirs.size(), "fromInterval: one model per coordinate");
    for (std::size_t i = 0; i < mine.size() && i < theirs.size(); ++i) {
        aux_check("fromInterval " + std::to_string(i), mine[i], theirs[i]);
    }
}

/// from_zonotope_and_box: the models of Z, then those of U, over the variables of both.
void aux_from_both(const Zonotope &Z, const Interval &U, int order) {
    const std::vector<Taylm> mine = Taylm::from_zonotope_and_box(Z, U, order);
    const std::vector<lean::Taylm> x = lean::Taylm::from_zonotope(Z, order),
                                   u = lean::Taylm::from_interval(U, order);
    test::check(mine.size() == x.size() + u.size(), "fromZonotopeAndBox: n + m models");
    const auto p = std::size_t(x.front().num_vars()), m = std::size_t(u.front().num_vars());
    for (std::size_t i = 0; i < mine.size(); ++i) {
        const std::string what = "fromZonotopeAndBox " + std::to_string(i);
        if (i < x.size()) {
            aux_check(what, mine[i], x[i], 0, m);
        } else {
            aux_check(what, mine[i], u[i - x.size()], p, 0);
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("taylm.fromInterval", [](oracle::Random &rnd) {
        // centers that round, a center and a radius of zero
        for (const int order : {1, 6}) {
            aux_from_interval(rnd.box(1), order);
            aux_from_interval(rnd.box(5), order);
        }
        aux_from_interval(Interval(test::vec({1.0, -2.0, 1.5, -1.0, 0.1}),
                                   test::vec({1.0 + 0x1p-52, 2.0, 1.5, -1.0 + 0x1p-53, 0.7})),
                          3);
        aux_from_both(Zonotope(rnd.point(3), rnd.matrix(5, 3)), rnd.box(2), 4);
        aux_from_both(Zonotope(rnd.point(2), rnd.matrix(2, 2)), rnd.box(1), 1);
    });
    return test::finish("lean taylm from_sets");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
