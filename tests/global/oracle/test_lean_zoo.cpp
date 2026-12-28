// test_lean_zoo - zoos against the CORALean oracle (its `taylm.*` and `interval.*` ops)
//
// CORALean's Zoo combines its two members, a Taylor model and an interval, each by its own class.
// The zoos of the methods "taylm(int)" and "interval" are compared member by member with those
// operations of the oracle: every term and the remainder of the model, both bounds of the interval.
// The range is the meet of the two. The oracle's wire form has no -0, so the cases are chosen
// without one.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@zoo/plus.m
// ORACLE: contSet/@zoo/minus.m
// ORACLE: contSet/@zoo/uminus.m
// ORACLE: contSet/@zoo/uplus.m
// ORACLE: contSet/@zoo/times.m
// ORACLE: contSet/@zoo/mtimes.m
// ORACLE: contSet/@zoo/rdivide.m
// ORACLE: contSet/@zoo/mrdivide.m
// ORACLE: contSet/@zoo/interval.m
// ORACLE: contSet/@zoo/private/priv_combineZooObjects.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/taylm.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/taylm/taylm.h"
#include "cora/sets/zoo/zoo.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <string>
#include <variant>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The methods that CORALean's zoo has.
const std::vector<std::string> kMethods = {"interval", "taylm(int)"};

/// The interval member of a zoo of kMethods.
const Interval &aux_interval(const Zoo &z) { return std::get<Interval>(z.members()[0].object); }

/// The Taylor model member of a zoo of kMethods.
const Taylm &aux_taylm(const Zoo &z) { return std::get<Taylm>(z.members()[1].object); }

/// CORA.cpp's model against the oracle's: the terms in order and the remainder.
void aux_check(const std::string &what, const Taylm &mine, const lean::Taylm &theirs) {
    const auto &terms = theirs.terms();
    test::check(mine.get_coef().size() == terms.size(), what + ": the number of terms");
    std::size_t i = 0;
    for (const auto &[m, c] : mine.get_coef()) {
        if (i >= terms.size()) {
            break;
        }
        test::check(m == terms[i].first, what + ": the monomials in the map's order");
        oracle::check(what + " coefficient " + std::to_string(i), c, terms[i].second);
        ++i;
    }
    const auto r = mine.remainder();
    oracle::check(what + " remainder inf", r[0], theirs.remainder()[0]);
    oracle::check(what + " remainder sup", r[1], theirs.remainder()[1]);
}

/// Both members against the model and the interval of the oracle.
void aux_check(const std::string &what, const Zoo &mine, const lean::Taylm &T,
               const lean::Interval &I) {
    test::check(mine.methods() == kMethods, what + ": the methods");
    aux_check(what, aux_taylm(mine), T);
    oracle::check(aux_interval(mine), I);
}

/// Zoos of positive coordinates, and sums and products of them, which leave remainders.
std::vector<Zoo> aux_zoos(oracle::Random &rnd) {
    const Tensor lo = Tensor::from_data(
        {rnd.uniform(0.3, 0.6), rnd.uniform(0.7, 1.1), rnd.uniform(1.2, 1.6)}, {3});
    const Tensor hi = lo + Tensor::from_data({rnd.uniform(0.1, 0.3), rnd.uniform(0.1, 0.3),
                                              rnd.uniform(0.1, 0.3)},
                                             {3});
    std::vector<Zoo> x = Zoo::from_interval(Interval(lo, hi), kMethods, 2);
    x.push_back(x[0].times(x[1]).times(x[2]).plus(x[0]));
    x.push_back(x[1].plus(x[2]).times(x[0]).times(x[0].plus(x[2])));
    return x;
}

/// The binary operations on all pairs, each as the operation of both members.
template <class Mine, class Model, class Box>
void aux_pairs(const std::string &what, oracle::Random &rnd, const Mine &mine, const Model &model,
               const Box &box) {
    const std::vector<Zoo> x = aux_zoos(rnd);
    for (const Zoo &a : x) {
        for (const Zoo &b : x) {
            aux_check(what, mine(a, b),
                      model(lean::Taylm(aux_taylm(a)), lean::Taylm(aux_taylm(b))),
                      box(lean::Interval(aux_interval(a)), lean::Interval(aux_interval(b))));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }

    const auto sum = [](const auto &a, const auto &b) { return a.plus(b); };
    const auto product = [](const auto &a, const auto &b) { return a.times(b); };
    // the models are truncated at their order
    const auto model = [](const lean::Taylm &a, const lean::Taylm &b) { return a.times(b, 2); };
    const auto quotient = [](const auto &a, const auto &b) { return a.rdivide(b); };

    oracle::run("taylm.plus", [&](oracle::Random &rnd) {
        aux_pairs("plus", rnd, sum, sum, sum);
        aux_pairs("operator+", rnd, [](const Zoo &a, const Zoo &b) { return a + b; }, sum, sum);
    });

    oracle::run("taylm.minus", [&](oracle::Random &rnd) {
        const std::vector<Zoo> x = aux_zoos(rnd);
        // the difference negates the second operand, so it needs a remainder at both ends
        for (const std::size_t b : {std::size_t(3), std::size_t(4)}) {
            for (std::size_t a = 0; a < 3; ++a) {
                aux_check("minus", x[a].minus(x[b]),
                          lean::Taylm(aux_taylm(x[a])).minus(lean::Taylm(aux_taylm(x[b]))),
                          lean::Interval(aux_interval(x[a]))
                              .minus(lean::Interval(aux_interval(x[b]))));
            }
        }
    });

    oracle::run("taylm.uminus", [](oracle::Random &rnd) {
        const std::vector<Zoo> x = aux_zoos(rnd);
        for (const std::size_t a : {std::size_t(3), std::size_t(4)}) {
            aux_check("uminus", x[a].uminus(), lean::Taylm(aux_taylm(x[a])).uminus(),
                      lean::Interval(aux_interval(x[a])).uminus());
        }
    });

    oracle::run("taylm.uplus", [](oracle::Random &rnd) {
        for (const Zoo &z : aux_zoos(rnd)) {
            aux_check("uplus", z.uplus(), lean::Taylm(aux_taylm(z)).uplus(),
                      lean::Interval(aux_interval(z)).uplus());
        }
    });

    oracle::run("taylm.times", [&](oracle::Random &rnd) {
        aux_pairs("times", rnd, product, model, product);
        aux_pairs("operator*", rnd, [](const Zoo &a, const Zoo &b) { return a * b; }, model,
                  product);
    });

    oracle::run("taylm.rdivide", [&](oracle::Random &rnd) {
        aux_pairs("rdivide", rnd, quotient, quotient, quotient);
        aux_pairs("operator/", rnd, [](const Zoo &a, const Zoo &b) { return a / b; }, quotient,
                  quotient);
    });

    oracle::run("taylm.interval", [](oracle::Random &rnd) {
        for (const Zoo &z : aux_zoos(rnd)) {
            const auto r = lean::Taylm(aux_taylm(z)).bounds();
            const lean::Interval range(Interval(Tensor::from_data({r[0]}, {1}),
                                                Tensor::from_data({r[1]}, {1})));
            oracle::check(z.interval(), range.intersect(lean::Interval(aux_interval(z))));
        }
    });

    return test::finish("lean zoo");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
