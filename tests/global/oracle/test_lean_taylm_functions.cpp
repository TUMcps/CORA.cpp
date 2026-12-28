// test_lean_taylm_functions - Taylm's functions, quotients, lists and affine forms vs CORALean
//
// The models of random intervals, and products of them truncated at their order, so that the
// remainders are not zero, in the domain of each function and beyond it: every term (its monomial
// in the map's order, its coefficient) and the remainder is compared, and the oracle's error
// interval is zero at nearest. A model outside the domain is refused by CORA.cpp and by the oracle
// alike. The oracle's wire form has no -0, so a -0 of CORA.cpp is compared as +0.

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       15-December-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@affine/affine.m
// ORACLE: contSet/@interval/affine.m
// CORA: contSet/@interval/affine.m
// ORACLE: contSet/@taylm/sin.m
// ORACLE: contSet/@taylm/cos.m
// ORACLE: contSet/@taylm/tan.m
// ORACLE: contSet/@taylm/exp.m
// ORACLE: contSet/@taylm/log.m
// ORACLE: contSet/@taylm/sqrt.m
// ORACLE: contSet/@taylm/asin.m
// ORACLE: contSet/@taylm/acos.m
// ORACLE: contSet/@taylm/atan.m
// ORACLE: contSet/@taylm/sinh.m
// ORACLE: contSet/@taylm/cosh.m
// ORACLE: contSet/@taylm/tanh.m
// ORACLE: contSet/@taylm/rdivide.m
// ORACLE: contSet/@taylm/mrdivide.m
// ORACLE: contSet/@taylm/sum.m
// ORACLE: contSet/@taylm/prod.m
// ORACLE: contSet/@taylm/trace.m
// ORACLE: contSet/@taylm/det.m
// ORACLE: contSet/@affine/affine.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/taylm.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/taylm/taylm.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <exception>
#include <functional>
#include <optional>
#include <string>
#include <vector>

using namespace cora;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Model = cora::sets::Taylm;
using Models = std::vector<Model>;

/// CORA.cpp's model against the oracle's: the terms in order, the remainder, no error interval;
/// zeros are compared as +0.
void aux_check(const std::string &what, const Model &mine, const lean::Taylm &theirs) {
    const auto &terms = theirs.terms();
    test::check(mine.get_coef().size() == terms.size(), what + ": the number of terms");
    std::size_t i = 0;
    for (const auto &[m, c] : mine.get_coef()) {
        if (i >= terms.size()) {
            break;
        }
        test::check(m == terms[i].first, what + ": the monomials in the map's order");
        oracle::check(what + " coefficient " + std::to_string(i), c + 0.0, terms[i].second);
        ++i;
    }
    const auto r = mine.remainder();
    oracle::check(what + " remainder inf", r[0] + 0.0, theirs.remainder()[0]);
    oracle::check(what + " remainder sup", r[1] + 0.0, theirs.remainder()[1]);
    test::check(theirs.error()[0] == 0.0 && theirs.error()[1] == 0.0, what + ": no error interval");
}

/// The results of CORA.cpp and of the oracle for one case: both refuse it, or both agree on it.
/// Returns whether the case was answered.
bool aux_agree(const std::string &what, const std::function<Model()> &mine,
               const std::function<lean::Taylm()> &theirs) {
    std::optional<Model> m;
    std::optional<lean::Taylm> l;
    bool mine_refused = false, theirs_refused = false;
    try {
        m = mine();
    } catch (const std::exception &) {
        mine_refused = true;
    }
    try {
        l = theirs();
    } catch (const std::exception &) {
        theirs_refused = true;
    }
    test::check(mine_refused == theirs_refused, what + ": refused by both or by neither");
    if (m && l) {
        aux_check(what, *m, *l);
    }
    return m && l;
}

/// The model of the coordinate i of the box with the centers c and radii r.
Models aux_coordinates(const std::vector<double> &c, const std::vector<double> &r, int order) {
    std::vector<double> lo, hi;
    for (std::size_t i = 0; i < c.size(); ++i) {
        lo.push_back(c[i] - r[i]);
        hi.push_back(c[i] + r[i]);
    }
    return Model::from_interval(sets::Interval(test::vec(lo), test::vec(hi)), order);
}

/// Operands whose centers lie in [lo, hi] and radii in (0, rad]: the coordinates, their mean, and
/// a power beyond the order, which leaves a remainder.
Models aux_models(oracle::Random &rnd, int order, double lo, double hi, double rad) {
    const Models x = aux_coordinates({rnd.uniform(lo, hi), rnd.uniform(lo, hi)},
                                     {rnd.uniform(0.01, rad), rnd.uniform(0.01, rad)}, order);
    return {x[0], x[1], x[0].times(0.5).plus(x[1].times(0.5)), x[0].power(order + 1)};
}

/// The model of the coordinate over [lo, hi].
Model aux_range(double lo, double hi, int order) {
    return aux_coordinates({(lo + hi) / 2}, {(hi - lo) / 2}, order)[0];
}

/// An elementary function: its name, its method, and the box of centers and radii of operands in
/// its domain.
struct Function {
    std::string name;
    std::function<Model(const Model &)> apply;
    double lo, hi, rad;
    // a range that leaves its domain
    double bad_lo, bad_hi;
};

/// The functions of CORA's taylm, each with operands inside its domain and one outside.
std::vector<Function> aux_functions() {
    return {
        {"sin", [](const Model &T) { return T.sin(); }, -2, 2, 0.8, 0, 0},
        {"cos", [](const Model &T) { return T.cos(); }, -2, 2, 0.8, 0, 0},
        {"tan", [](const Model &T) { return T.tan(); }, -1, 1, 0.4, 1, 2},
        {"exp", [](const Model &T) { return T.exp(); }, -2, 2, 0.8, 0, 0},
        {"log", [](const Model &T) { return T.log(); }, 0.5, 3, 0.4, -1, 1},
        {"sqrt", [](const Model &T) { return T.sqrt(); }, 0.5, 3, 0.4, -1, 1},
        {"asin", [](const Model &T) { return T.asin(); }, -0.6, 0.6, 0.35, 0.5, 1.5},
        {"acos", [](const Model &T) { return T.acos(); }, -0.6, 0.6, 0.35, 0.5, 1.5},
        {"atan", [](const Model &T) { return T.atan(); }, -2, 2, 0.8, 0, 0},
        {"sinh", [](const Model &T) { return T.sinh(); }, -2, 2, 0.8, 0, 0},
        {"cosh", [](const Model &T) { return T.cosh(); }, -2, 2, 0.8, 0, 0},
        {"tanh", [](const Model &T) { return T.tanh(); }, -2, 2, 0.8, 0, 0},
    };
}

/// The models of a list: the coordinates of one box and products of them at the order.
Models aux_list(oracle::Random &rnd, int order, std::size_t n) {
    const Models x = aux_coordinates({rnd.scalar(), rnd.scalar()},
                                     {rnd.uniform(0.01, 1.0), rnd.uniform(0.01, 1.0)}, order);
    Models out;
    for (std::size_t i = 0; i < n; ++i) {
        out.push_back(i % 3 == 0   ? x[0].plus(rnd.scalar())
                      : i % 3 == 1 ? x[1].times(x[0]).plus(x[1])
                                   : x[0].minus(x[1].times(rnd.scalar())).power(2));
    }
    return out;
}

/// The square matrix of n x n models.
std::vector<Models> aux_matrix(oracle::Random &rnd, int order, std::size_t n) {
    const Models list = aux_list(rnd, order, n * n);
    std::vector<Models> A(n);
    for (std::size_t i = 0; i < n * n; ++i) {
        A[i / n].push_back(list[i]);
    }
    return A;
}

/// The oracle's models of a list.
std::vector<lean::Taylm> aux_lean(const Models &T) {
    return std::vector<lean::Taylm>(T.begin(), T.end());
}

/// The oracle's matrix of models.
std::vector<std::vector<lean::Taylm>> aux_lean(const std::vector<Models> &A) {
    std::vector<std::vector<lean::Taylm>> out;
    out.reserve(A.size());
    for (const Models &row : A) {
        out.push_back(aux_lean(row));
    }
    return out;
}

/// The box with its ends moved to multiples of 2^-10, so that its center is exact: CORALean's
/// affine has the radius (hi - lo) / 2, which misses an end of a box whose center rounds.
sets::Interval aux_dyadic(const sets::Interval &I) {
    std::vector<double> lo = I.inf().data(), hi = I.sup().data();
    for (std::size_t i = 0; i < lo.size(); ++i) {
        lo[i] = std::floor(lo[i] * 1024) / 1024;
        hi[i] = std::ceil(hi[i] * 1024) / 1024;
    }
    return sets::Interval(test::vec(lo), test::vec(hi));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }

    // the elementary functions at two orders: the operands in the domain, then one outside it
    for (const Function &f : aux_functions()) {
        oracle::run("taylm." + f.name, [&](oracle::Random &rnd) {
            int answered = 0;
            for (const int order : {3, 5}) {
                for (int rep = 0; rep < 3; ++rep) {
                    for (const Model &T : aux_models(rnd, order, f.lo, f.hi, f.rad)) {
                        answered += aux_agree(
                            f.name, [&] { return f.apply(T); },
                            [&] { return lean::Taylm(T).function(f.name); });
                    }
                }
            }
            test::check(answered > 0, f.name + ": some cases are in the domain");
            if (f.bad_lo != f.bad_hi) {
                const Model T = aux_range(f.bad_lo, f.bad_hi, 3);
                test::check(!aux_agree(
                                f.name + " outside the domain", [&] { return f.apply(T); },
                                [&] { return lean::Taylm(T).function(f.name); }),
                            f.name + ": a model outside the domain is refused");
            }
        });
    }

    // the quotients T/Q, T/s and s/Q, as rdivide and as mrdivide (the same for a scalar model)
    for (const bool matrix : {false, true}) {
        const std::string op = matrix ? "mrdivide" : "rdivide";
        oracle::run("taylm." + op, [&](oracle::Random &rnd) {
            int answered = 0;
            for (const int order : {3, 5}) {
                // a divisor away from 0, and one around it
                for (const double centre : {2.0, 0.0}) {
                    const Models D = aux_models(rnd, order, centre - 0.5, centre + 0.5, 0.45);
                    const Models N = aux_models(rnd, order, -2, 2, 0.8);
                    for (std::size_t i = 0; i < D.size(); ++i) {
                        const Model &T = N[i], &Q = D[i];
                        answered += aux_agree(
                            op + " T/Q", [&] { return T.rdivide(Q); },
                            [&] { return lean::Taylm(T).rdivide(lean::Taylm(Q), matrix); });
                        const double s = rnd.scalar();
                        answered += aux_agree(
                            op + " T/s", [&] { return T.rdivide(s); },
                            [&] { return lean::Taylm(T).rdivide(s, matrix); });
                        answered += aux_agree(
                            op + " s/Q", [&] { return Model::rdivide(s, Q); },
                            [&] { return lean::Taylm::rdivide(s, lean::Taylm(Q), matrix); });
                    }
                }
            }
            test::check(answered > 0, op + ": some cases are answered");
            // the divisor 0
            const Model T = aux_range(1, 2, 3);
            test::check(!aux_agree(
                            op + " T/0", [&] { return T.rdivide(0.0); },
                            [&] { return lean::Taylm(T).rdivide(0.0, matrix); }),
                        op + ": the divisor 0 is refused");
        });
    }

    // the sum and the product of lists of one to four models
    oracle::run("taylm.sum", [](oracle::Random &rnd) {
        for (const int order : {2, 3, 6}) {
            for (std::size_t n = 1; n <= 4; ++n) {
                const Models T = aux_list(rnd, order, n);
                aux_agree(
                    "sum " + std::to_string(n), [&] { return Model::sum(T); },
                    [&] { return lean::Taylm::sum(aux_lean(T)); });
            }
        }
    });
    oracle::run("taylm.prod", [](oracle::Random &rnd) {
        for (const int order : {2, 3, 6}) {
            for (std::size_t n = 1; n <= 4; ++n) {
                const Models T = aux_list(rnd, order, n);
                aux_agree(
                    "prod " + std::to_string(n), [&] { return Model::prod(T); },
                    [&] { return lean::Taylm::prod(aux_lean(T)); });
            }
        }
    });

    // the trace and the determinant of square matrices of one to three rows
    oracle::run("taylm.trace", [](oracle::Random &rnd) {
        for (const int order : {2, 3, 6}) {
            for (std::size_t n = 1; n <= 3; ++n) {
                const std::vector<Models> A = aux_matrix(rnd, order, n);
                aux_agree(
                    "trace " + std::to_string(n), [&] { return Model::trace(A); },
                    [&] { return lean::Taylm::trace(aux_lean(A)); });
            }
        }
    });
    oracle::run("taylm.det", [](oracle::Random &rnd) {
        for (const int order : {2, 3, 6}) {
            for (std::size_t n = 1; n <= 3; ++n) {
                const std::vector<Models> A = aux_matrix(rnd, order, n);
                aux_agree(
                    "det " + std::to_string(n), [&] { return Model::det(A); },
                    [&] { return lean::Taylm::det(aux_lean(A)); });
            }
        }
    });

    // affine arithmetic: random boxes of exact centers, and one with a point coordinate
    oracle::run("taylm.affine", [](oracle::Random &rnd) {
        std::vector<sets::Interval> boxes = {aux_dyadic(rnd.box(1)), aux_dyadic(rnd.box(3)),
                                             aux_dyadic(rnd.box(5))};
        const sets::Interval b = aux_dyadic(rnd.box(2));
        boxes.emplace_back(test::vec({b.inf().data()[0], 1.5}),
                           test::vec({b.sup().data()[0], 1.5}));
        for (const sets::Interval &I : boxes) {
            const Models mine = Model::affine(I);
            const std::vector<lean::Taylm> theirs = lean::Taylm::affine(I);
            test::check(mine.size() == theirs.size(), "affine: one model per coordinate");
            for (std::size_t i = 0; i < mine.size() && i < theirs.size(); ++i) {
                aux_check("affine " + std::to_string(i), mine[i], theirs[i]);
            }
            // the same models from the interval
            const Models own = I.affine();
            for (std::size_t i = 0; i < own.size() && i < theirs.size(); ++i) {
                aux_check("interval affine " + std::to_string(i), own[i], theirs[i]);
            }
        }
    });

    return test::finish("lean taylm functions");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
