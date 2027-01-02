// test_poly_zonotope_restructure_method - PolyZonotope restructure by a reduction method
//
// The five families: the reduced zonotope enclosure and the reductions of factors and generators.
// Enclosure with the dependency: for factors alpha of the set, the point of the set minus the part
// of the result that those factors give lies in the zonotope of the new factors and the
// independent generators. The orders bound the factors and generators; the cases in which CORA
// fails (no c, a wrong index, a lost factor) are here.

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/private/priv_restructureZono.m
// CORA: contSet/@polyZonotope/private/priv_restructureReduce.m
// CORA: contSet/@polyZonotope/private/priv_restructureReduceFull.m
// CORA: contSet/@polyZonotope/private/priv_restructureReducePart.m
// CORA: contSet/@polyZonotope/private/priv_restructureReduceDI.m
// PROPERTY: contSet/@polyZonotope/private/priv_restructureZono.m
// PROPERTY: contSet/@polyZonotope/private/priv_restructureReduce.m
// PROPERTY: contSet/@polyZonotope/private/priv_restructureReduceFull.m
// PROPERTY: contSet/@polyZonotope/private/priv_restructureReducePart.m
// PROPERTY: contSet/@polyZonotope/private/priv_restructureReduceDI.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "poly_zonotope_testing.h"
#include "testing.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

const double kInf = std::numeric_limits<double>::infinity();

/// Whether points of P, each with its factors, are in R with the same factors for the kept ones.
bool aux_encloses(const PolyZonotope &P, const PolyZonotope &R, Rng &rng, int num) {
    const int64_t n = P.dim(), q = P.independent_generators().shape()[0];
    const std::vector<int64_t> &old_ids = P.ids();
    // the columns of R on new factors (one factor each, exponent 1) and its independent ones
    std::vector<int64_t> kept, added;
    for (std::size_t j = 0; j < R.exponents().size(); ++j) {
        bool is_new = false;
        for (std::size_t r = 0; r < R.ids().size(); ++r) {
            const bool old = std::find(old_ids.begin(), old_ids.end(), R.ids()[r]) != old_ids.end();
            is_new = is_new || (!old && R.exponents()[j][r] > 0);
        }
        (is_new ? added : kept).push_back(int64_t(j));
    }
    // the new generators and the independent ones as a zonotope that must hold the rest
    const std::vector<double> G = R.generators().data(), GI = R.independent_generators().data();
    std::vector<double> rows;
    for (const int64_t j : added) {
        rows.insert(rows.end(), G.begin() + j * n, G.begin() + (j + 1) * n);
    }
    rows.insert(rows.end(), GI.begin(), GI.end());
    const Tensor Gz = Tensor::like(P.center(), rows, {int64_t(rows.size()) / n, n});
    const Zonotope Z(P.center().zeros_like(), Gz);
    std::vector<double> residual;
    for (int s = 0; s < num; ++s) {
        std::map<int64_t, double> alpha;
        for (const int64_t id : old_ids) {
            alpha[id] = s % 2 == 0 ? rng.uniform(-1, 1) : (rng.uniform(0, 1) < 0.5 ? -1.0 : 1.0);
        }
        std::vector<double> beta;
        beta.reserve(std::size_t(q));
        for (int64_t k = 0; k < q; ++k) {
            beta.push_back(s % 2 == 0 ? rng.uniform(-1, 1) : 1.0);
        }
        const std::vector<double> x = test::point(P, alpha, beta);
        // the kept part of R at these factors, the new ones at 0
        const std::vector<double> y = test::point(R, alpha, {});
        for (int64_t i = 0; i < n; ++i) {
            residual.push_back(x[std::size_t(i)] - y[std::size_t(i)]);
        }
    }
    return test::inside(Z, Tensor::like(P.center(), residual, {num, n}));
}

/// A random set of n dimensions with p factors, h dependent and q independent generators.
PolyZonotope aux_random(Rng &rng, int64_t n, int64_t p, int64_t h, int64_t q) {
    Exponents E;
    E.reserve(std::size_t(h));
    for (int64_t j = 0; j < h; ++j) {
        std::vector<int> e;
        e.reserve(std::size_t(p));
        for (int64_t i = 0; i < p; ++i) {
            e.push_back(int(rng.uniform(0, 3)));
        }
        E.push_back(e);
    }
    std::vector<int64_t> id;
    id.reserve(std::size_t(p));
    for (int64_t i = 0; i < p; ++i) {
        id.push_back(i + 1);
    }
    return {test::normal(rng, n, 1).squeeze(-1), test::normal(rng, h, n), test::normal(rng, q, n),
            E, id};
}

std::size_t aux_new_factors(const PolyZonotope &P, const PolyZonotope &R) {
    std::size_t count = 0;
    for (const int64_t id : R.ids()) {
        count += std::find(P.ids().begin(), P.ids().end(), id) == P.ids().end() ? 1 : 0;
    }
    return count;
}

// PROPERTY: every family and reduction encloses the set and keeps its orders
void aux_test_random(const std::string &b) {
    Rng rng(7);
    const std::vector<std::string> families = {"zonotope", "reduce", "reduceFull", "reducePart",
                                               "reduceDI"};
    for (int trial = 0; trial < 60; ++trial) {
        const int64_t n = 1 + trial % 3, p = 1 + int64_t(rng.uniform(0, 5)),
                      h = 1 + int64_t(rng.uniform(0, 6)), q = int64_t(rng.uniform(0, 5));
        const PolyZonotope P = aux_random(rng, n, p, h, q);
        const auto factors = double(P.ids().size());
        const double order = 1 + int(rng.uniform(0, 3)),
                     gen_order = trial % 3 == 0 ? kInf : 1 + int(rng.uniform(0, 3));
        const std::string method =
            trial % 2 == 0 ? "Girard" : (trial % 4 == 1 ? "Pca" : "Combastel");
        for (const std::string &family : families) {
            const std::string at = b + ": " + family + method + ", trial " + std::to_string(trial);
            // encloses, and stays within the budgets
            const PolyZonotope R = P.restructure(family + method, order, gen_order);
            check(aux_encloses(P, R, rng, 30), at + ": encloses");
            const auto d = double(R.ids().size());
            const auto m = double(R.num_dependent());
            if (family == "reduce" && (factors + double(n)) / double(n) > order) {
                check(d <= order * double(n), at + ": the factors within the order");
            }
            if (family == "reduceDI") {
                check(d <= order * double(n), at + ": the factors within the order");
                check(m <= gen_order * double(n), at + ": the generators within the order");
                check(R.independent_generators().shape()[0] == 0, at + ": none independent");
            }
            if (family == "reducePart" && q > 0 && factors / double(n) + 1 >= order) {
                check(d <= order * double(n), at + ": the factors within the order");
            }
            if (family == "zonotope") {
                check(aux_new_factors(P, R) == R.ids().size(), at + ": every factor is new");
                check(R.independent_generators().shape()[0] == 0, at + ": none independent");
            }
        }
    }
}

void aux_test_corners() {
    // the independent generator becomes a factor (CORA fails on an undefined variable)
    const PolyZonotope A(Tensor({0, 0}), Tensor({{1, 2}}), Tensor({{1, 0}}), {{1}}, {1});
    const PolyZonotope Ra = A.restructure("reducePartGirard", 5);
    check(Ra.independent_generators().shape()[0] == 0 && Ra.ids().size() == 2,
          "reducePart: one new factor for one independent generator");
    // no independent generators and fewer factors than order * n (CORA indexes past the end)
    const PolyZonotope B(Tensor({0, 0}), Tensor({{1, 0}, {0, 1}, {3, 1}}), Tensor::zeros({0, 2}),
                         {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, {1, 2, 3});
    const PolyZonotope Rb = B.restructure("reduceFullGirard", 2);
    check(Rb.ids() == B.ids() && Rb.num_dependent() == 3, "reduceFull: all three factors stay");
    // too many factors and generators: the shortest go as well (CORA loses factors, not sound)
    const PolyZonotope C(
        Tensor({0}), Tensor({{100}, {200}, {300}, {400}, {1}, {2}}), Tensor::zeros({0, 1}),
        {{0, 0, 1}, {0, 0, 2}, {0, 0, 3}, {0, 0, 4}, {1, 0, 0}, {0, 1, 0}}, {1, 2, 3});
    const PolyZonotope Rc = C.restructure("reduceDIGirard", 2, 2);
    Rng rng(3);
    check(aux_encloses(C, Rc, rng, 200), "reduceDI: encloses");
    check(Rc.ids().size() <= 2 && Rc.num_dependent() <= 2, "reduceDI: within both orders");
    // between the two budgets of the factors (CORA raises a bug error)
    const PolyZonotope D(Tensor({0}), Tensor({{1}, {2}, {3}}), Tensor::zeros({0, 1}),
                         {{1, 0}, {0, 1}, {1, 1}}, {1, 2});
    const PolyZonotope Rd = D.restructure("reduceDIGirard", 2, 1);
    check(aux_encloses(D, Rd, rng, 200) && Rd.num_dependent() <= 1, "reduceDI: one generator");
    // a removed identifier is not used again
    const PolyZonotope E(Tensor({0}), Tensor({{1}, {2}}), Tensor::zeros({0, 1}), {{1, 0}, {0, 1}},
                         {4, 9});
    const PolyZonotope Re = E.restructure("reduceDIGirard", 1);
    check(aux_new_factors(E, Re) == Re.ids().size() && Re.ids()[0] > 9, "reduceDI: fresh ids");
    // empty independent part: reducePart keeps the set
    check(B.restructure("reducePartGirard", 1).ids() == B.ids(), "reducePart: nothing to do");
    // a point and dimension 1
    const PolyZonotope point(Tensor({2}), Tensor::zeros({0, 1}), Tensor::zeros({0, 1}), {}, {});
    for (const char *family : {"zonotope", "reduce", "reduceFull", "reducePart", "reduceDI"}) {
        const PolyZonotope R = point.restructure(std::string(family) + "Girard", 1);
        check(R.num_dependent() == 0 && test::close(R.center(), point.center(), 0.0),
              std::string(family) + ": a point stays");
    }
    // errors
    check(test::raises([&] { A.restructure("foo", 2); }, Error::wrong_value), "an unknown family");
    check(test::raises([&] { A.restructure("reduce", 2); }, Error::wrong_value), "no reduction");
    check(test::raises([&] { A.restructure("reduceGirard", 0.5); }, Error::wrong_value), "order");
    check(test::raises([&] { A.restructure("reduceGirard", 2, 0); }, Error::wrong_value),
          "generator order");
    check(test::raises([&] { A.restructure("reduceFoo", 2); }, Error::wrong_value),
          "an unknown reduction");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { aux_test_random(b); });
    aux_test_corners();
    return test::finish("poly_zonotope restructure method");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
