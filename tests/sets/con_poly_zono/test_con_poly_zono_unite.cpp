// test_con_poly_zono_unite - ConPolyZono unite: a set that contains the union of two sets
//
// Hand cases: the signatures (counts and sums of the data) of the union of two constrained
// polynomial zonotopes, of one without constraints, and of one with a zonotope, as computed by
// MATLAB R2024b with CORA v2026.1.0; property on random sets: the points of both sets lie in the
// interval enclosure of the union.

// Authors:       Claude Sonnet 5.5
// Written:       18-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/or.m
// PROPERTY: contSet/@conPolyZono/or.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_poly_zono_testing.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace test::cpz;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The numbers that identify a set: the numbers of generators, constraints and monomials, the sums
/// of the entries of G, |G|, A, |A|, EC, E, b, |GI| and c.
struct Signature {
    int64_t gens, rows, cols, ind;
    double sum_g, abs_g, sum_a, abs_a, sum_ec, sum_e, sum_b, abs_gi, sum_c;
};

double aux_sum(const std::vector<double> &x, bool absolute = false) {
    double s = 0.0;
    for (const double v : x) {
        s += absolute ? std::abs(v) : v;
    }
    return s;
}

double aux_sum_exponents(const Exponents &E) {
    double s = 0.0;
    for (const std::vector<int> &e : E) {
        s += std::accumulate(e.begin(), e.end(), 0);
    }
    return s;
}

Signature aux_signature(const ConPolyZono &S) {
    // the counts and the sums of the generators, the constraints, the exponents and the offsets
    return {int64_t(S.exponents().size()),
            S.A().size(0),
            S.A().size(1),
            S.independent_generators().size(0),
            aux_sum(S.generators().data()),
            aux_sum(S.generators().data(), true),
            aux_sum(S.A().data()),
            aux_sum(S.A().data(), true),
            aux_sum_exponents(S.constraints().exponents()),
            aux_sum_exponents(S.exponents()),
            aux_sum(S.b().data()),
            aux_sum(S.independent_generators().data(), true),
            aux_sum(S.c().data())};
}

bool aux_matches(const ConPolyZono &S, const Signature &e) {
    const Signature s = aux_signature(S);
    const auto near = [](double a, double b) { return std::abs(a - b) < 1e-9; };
    return s.gens == e.gens && s.rows == e.rows && s.cols == e.cols && s.ind == e.ind &&
           near(s.sum_g, e.sum_g) && near(s.abs_g, e.abs_g) && near(s.sum_a, e.sum_a) &&
           near(s.abs_a, e.abs_a) && near(s.sum_ec, e.sum_ec) && near(s.sum_e, e.sum_e) &&
           near(s.sum_b, e.sum_b) && near(s.abs_gi, e.abs_gi) && near(s.sum_c, e.sum_c);
}

/// The cases of CORA.
void hand_cases(const std::string &b) {
    // the sets of the examples
    const ConPolyZono S3(vec({0.0, 1.0}),
                         Tensor::from_data({1, 0, 0.5, 1, -1, 1, 0.2, -0.3}, {4, 2}),
                         {{1, 0, 0}, {0, 1, 0}, {1, 1, 1}, {2, 0, 1}},
                         Tensor::from_data({1, -0.5, 0.5, 0, 0.3, 0, -0.2, 1}, {2, 4}),
                         vec({0.5, 0.2}), {{0, 1, 0}, {1, 0, 1}, {2, 0, 0}, {0, 1, 1}},
                         Tensor::from_data({0.1, 0, 0, 0.2}, {2, 2}), {1, 2, 3});
    // a second set, and one without constraints
    const ConPolyZono S4(vec({1.0, -1.0}), Tensor::from_data({0.5, 1, 1, -0.5}, {2, 2}),
                         {{1, 0}, {0, 1}}, Tensor::from_data({1, 1}, {1, 2}), vec({0.3}),
                         {{1, 0}, {0, 1}}, Tensor::zeros({0, 2}), {1, 2});
    const ConPolyZono S5(vec({0.0, 0.0}), Tensor::from_data({1, 0, 0, 1}, {2, 2}), {{1, 0}, {0, 1}},
                         Tensor::zeros({0, 0}), Tensor::zeros({0}), {},
                         Tensor::from_data({0.1, 0.2}, {1, 2}), {1, 2});
    // the signatures of the unions, from MATLAB
    check(aux_matches(S3.unite(S4), {7, 5, 30, 2, 4.9, 9.5, 3.9, 11.5, 90, 11, 1.5, 0.3, 0.5}),
          b + ": two constrained sets");
    check(aux_matches(S5.unite(S4), {5, 3, 21, 1, 4, 6, 2.15, 7.65, 62, 5, 1.15, 0.3, 0}),
          b + ": one without constraints");
    check(aux_matches(S3.unite(S5), {7, 4, 28, 3, 4.9, 7.5, 1.75, 9.35, 88, 11, 1.35, 0.5, 0.5}),
          b + ": independent generators of both");
    check(aux_matches(S4.unite(Zonotope(vec({2.0, 0.0}), Tensor::from_data({1, 0, 0, 1}, {2, 2}))),
                      {5, 3, 21, 0, 3, 6, 1.85, 7.65, 62, 5, 1.15, 0, 1}),
          b + ": a zonotope");
}

/// Points of each set lie in the interval enclosure of the union.
void property(const std::string &b) {
    const ConPolyZono X = known();
    const ConPolyZono Y(vec({1.0, -1.0}), Tensor::from_data({0.5, 1, 1, -0.5}, {2, 2}),
                        {{1, 0}, {0, 1}}, Tensor::from_data({1, 1}, {1, 2}), vec({0.3}),
                        {{1, 0}, {0, 1}}, Tensor::zeros({0, 2}), {1, 2});
    const ConPolyZono U = X.unite(Y), V = Y.unite(X);
    Rng rng(4);
    for (int k = 0; k < 6; ++k) {
        // known() meets a1 - 0.5 a2 = 0.7, Y meets a1 + a2 = 0.3
        const double a1 = rng.uniform(0.4, 0.9), c1 = rng.uniform(-0.6, 0.9);
        const std::vector<double> px = point(X, {a1, 2.0 * (a1 - 0.7)}, {rng.uniform(-1.0, 1.0)});
        const std::vector<double> py = point(Y, {c1, 0.3 - c1}, {});
        check(in_box(U, px) && in_box(U, py) && in_box(V, px) && in_box(V, py),
              b + ": the points lie in the union");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        hand_cases(b);
        property(b);
    });
    check(test::raises([] { (void)known().unite(ConPolyZono::origin(3)); },
                       Error::dimension_mismatch),
          "unite: a dimension mismatch");
    {
        ChecksScope off(false);
        check(known().unite(known()).dim() == 2, "unite: checks off");
    }
    return test::finish("con_poly_zono unite");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
