// test_lean_taylm_poly_zonotope - the conversions between Taylm and the polynomial zonotopes
//
// against the CORALean oracle, bit for bit at nearest
//
// from_poly_zonotope gives one model per coordinate over the factors and then one variable per
// independent generator (`taylm.fromPolyZonotope`, PolyZonotope.taylmCora): the monomial of each
// generator by products and powers truncated at the order, the rest in the remainder.
// from_zonotope gives the linear model of every coordinate (`taylm.fromZonotope`, Zonotope.taylm;
// the oracle keeps terms of coefficient zero, CORA.cpp drops them).
// poly_zonotope and con_poly_zono turn a list of models back into a set (`taylm.polyZonotope`,
// `taylm.conPolyZono`, Taylm.polyZonotopeCora): the terms of degree 1 and more as generators, the
// constants and the midpoints of the remainders in the center, the radii as independent
// generators; the constructors PolyZonotope(T) and ConPolyZono(T) are the same. The oracle's wire
// form has no -0, so the cases are chosen without one; the test checks that.

// Authors:       Claude Sonnet 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@polyZonotope/taylm.m
// ORACLE: contSet/@zonotope/taylm.m
// ORACLE: contSet/@taylm/polyZonotope.m
// ORACLE: contSet/@taylm/conPolyZono.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/con_poly_zono.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/oracle/taylm.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/taylm/taylm.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "poly_zonotope_oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <map>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;
using oracle::PolyDims;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether a value is -0, which the oracle's wire form cannot carry.
bool aux_negative_zero(double x) { return x == 0.0 && std::signbit(x); }

/// CORA.cpp's model against the oracle's: the terms in order, the remainder, no error interval.
void aux_check(const std::string &what, const Taylm &mine, const lean::Taylm &theirs) {
    const auto &terms = theirs.terms();
    test::check(mine.num_vars() == theirs.num_vars(), what + ": the number of variables");
    test::check(mine.get_coef().size() == terms.size(), what + ": the number of terms");
    std::size_t i = 0;
    for (const auto &[m, c] : mine.get_coef()) {
        if (i >= terms.size()) {
            break;
        }
        test::check(m == terms[i].first, what + ": the monomials in the map's order");
        test::check(!aux_negative_zero(c), what + ": a case without -0");
        oracle::check(what + " coefficient " + std::to_string(i), c, terms[i].second);
        ++i;
    }
    const auto r = mine.remainder();
    test::check(!aux_negative_zero(r[0]) && !aux_negative_zero(r[1]), what + ": no -0");
    oracle::check(what + " remainder inf", r[0], theirs.remainder()[0]);
    oracle::check(what + " remainder sup", r[1], theirs.remainder()[1]);
    test::check(theirs.error()[0] == 0.0 && theirs.error()[1] == 0.0, what + ": no error interval");
}

/// Models of three variables: the coordinates of a box, and products and powers of them that
/// truncate at the order and leave a remainder (a pure constant and a pure remainder included).
std::vector<Taylm> aux_models(oracle::Random &rnd, int max_order) {
    const std::vector<Taylm> x = Taylm::from_interval(rnd.box(3), max_order);
    std::vector<Taylm> T(x.begin(), x.end());
    T.push_back(x[0].times(x[1]).plus(x[2]));
    T.push_back(x[0].plus(x[1]).power(max_order + 1));
    T.push_back(x[2].times(x[2]).times(x[0].minus(x[1])).power(2));
    T.push_back(Taylm::from_range(-rnd.uniform(0.1, 1.0), rnd.uniform(0.1, 1.0), 3, max_order));
    T.push_back(Taylm::constant(rnd.scalar(), 3, max_order));
    return T;
}

/// A list of n of the models, starting at a random one.
std::vector<Taylm> aux_list(oracle::Random &rnd, const std::vector<Taylm> &T, std::size_t n) {
    const std::size_t from = std::size_t(rnd.uniform(0, double(T.size() - n + 1)));
    return {T.begin() + std::ptrdiff_t(from), T.begin() + std::ptrdiff_t(from + n)};
}

/// The lengths of the lists tried: one, three, and all of the models below order 4 (the oracle
/// takes seconds for the whole list at order 6, whose seventh power has hundreds of terms).
std::vector<std::size_t> aux_sizes(int order, std::size_t all) {
    return order < 4 ? std::vector<std::size_t>{1, 3, all} : std::vector<std::size_t>{1, 3};
}

/// The oracle's models of a list.
std::vector<lean::Taylm> aux_lean(const std::vector<Taylm> &T) { return {T.begin(), T.end()}; }

/// The zonotope's models against the oracle's, without the oracle's terms of coefficient zero.
void aux_from_zonotope(const Zonotope &Z, int order) {
    const std::vector<Taylm> mine = Taylm::from_zonotope(Z, order);
    const std::vector<lean::Taylm> theirs = lean::Taylm::from_zonotope(Z, order);
    test::check(mine.size() == theirs.size(), "fromZonotope: one model per coordinate");
    for (std::size_t i = 0; i < mine.size() && i < theirs.size(); ++i) {
        const std::string what = "fromZonotope " + std::to_string(i);
        std::map<Taylm::Monomial, double> terms;
        for (const auto &term : theirs[i].terms()) {
            if (term.second != 0.0) {
                terms.emplace(term.first, term.second);
            }
        }
        test::check(mine[i].get_coef() == terms, what + ": the terms");
        const auto r = mine[i].remainder();
        test::check(r == theirs[i].remainder(), what + ": the remainder");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }

    // the models of the coordinates of a polynomial zonotope, at orders that cut some generators
    oracle::run("taylm.fromPolyZonotope", [](oracle::Random &rnd) {
        for (const PolyDims &s : std::vector<PolyDims>{
                 {2, 3, 2, 0}, {2, 6, 3, 2}, {3, 9, 4, 3}, {1, 0, 1, 2}, {4, 12, 4, 2}}) {
            for (const int order : {1, 2, 3, 6}) {
                const PolyZonotope P = oracle::poly_of(oracle::poly_columns(rnd, s));
                const std::vector<Taylm> mine = Taylm::from_poly_zonotope(P, order);
                const std::vector<lean::Taylm> theirs = lean::Taylm::from_poly_zonotope(P, order);
                test::check(mine.size() == theirs.size(), "fromPolyZonotope: one model per row");
                for (std::size_t i = 0; i < mine.size() && i < theirs.size(); ++i) {
                    aux_check("fromPolyZonotope " + std::to_string(i), mine[i], theirs[i]);
                }
            }
        }
    });

    // the linear models of a zonotope: generators with zeros, a point, one coordinate
    oracle::run("taylm.fromZonotope", [](oracle::Random &rnd) {
        for (const int order : {1, 3, 6}) {
            aux_from_zonotope(Zonotope(rnd.point(3), rnd.matrix(5, 3)), order);
            aux_from_zonotope(Zonotope(rnd.point(1), rnd.matrix(2, 1)), order);
            aux_from_zonotope(Zonotope(rnd.point(2), rnd.point(2).zeros_like({0, 2})), order);
        }
        aux_from_zonotope(Zonotope(Tensor::from_data({0.0, 1.5}, {2}),
                                   Tensor::from_data({1.0, 0.0, 0.0, -2.0}, {2, 2})),
                          2);
    });

    // the set of a list of models, by the function and by the constructor
    oracle::run("taylm.polyZonotope", [](oracle::Random &rnd) {
        for (const int order : {2, 3, 6}) {
            for (int rep = 0; rep < 6; ++rep) {
                const std::vector<Taylm> models = aux_models(rnd, order);
                for (const std::size_t n : aux_sizes(order, models.size())) {
                    const std::vector<Taylm> T = aux_list(rnd, models, n);
                    const lean::PolyZonotope theirs = lean::Taylm::poly_zonotope(aux_lean(T));
                    oracle::check("poly_zonotope", Taylm::poly_zonotope(T), theirs);
                    oracle::check("PolyZonotope(T)", PolyZonotope(T), theirs);
                }
            }
        }
    });

    // the same set as a constrained polynomial zonotope without rows
    oracle::run("taylm.conPolyZono", [](oracle::Random &rnd) {
        for (const int order : {2, 3, 6}) {
            for (int rep = 0; rep < 6; ++rep) {
                const std::vector<Taylm> models = aux_models(rnd, order);
                for (const std::size_t n : aux_sizes(order, models.size())) {
                    const std::vector<Taylm> T = aux_list(rnd, models, n);
                    const lean::ConPolyZono theirs = lean::ConPolyZono::from_taylm(aux_lean(T));
                    oracle::check("con_poly_zono", Taylm::con_poly_zono(T), theirs);
                    oracle::check("ConPolyZono(T)", ConPolyZono(T), theirs);
                }
            }
        }
    });

    return test::finish("lean taylm poly_zonotope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
