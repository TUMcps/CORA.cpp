// test_poly_zonotope_relax_exponents - PolyZonotope relax_exponents: fewer distinct monomials
//
// Hand cases from CORA: two generators merge into their neighbours and the error joins the
// independent generators, generators of one sign are kept in one dimension, odd differences stay,
// and the graph of all merges is symmetric; property on random sets: at equal factors the points of
// the original differ from those of the relaxed set by at most the added independent generators.

// Authors:       Claude Sonnet 5.5
// Written:       18-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Victor Gassmann
// CORA: contSet/@polyZonotope/relaxExponents.m
// PROPERTY: contSet/@polyZonotope/relaxExponents.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "poly_zonotope_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The values of CORA's relaxExponents on four generators over two factors.
void hand_cases(const std::string &b) {
    const PolyZonotope P(vec({1.0, 2.0}), Tensor::from_data({1, 0, 2, 1, -1, 3, 0.5, -2}, {4, 2}),
                         Tensor::from_data({0.1, 0.2}, {1, 2}), {{3, 1}, {1, 1}, {2, 0}, {4, 0}},
                         {1, 2});
    const PolyZonotope R = P.relax_exponents();
    check(close(R.center(), vec({0.9375, 2.25})), b + ": the center shifts by the even merge");
    check(close(R.generators(), Tensor::from_data({3, 1, -0.5, 1}, {2, 2})) &&
              R.exponents() == Exponents{{1, 1}, {2, 0}},
          b + ": the merged generators");
    check(close(R.independent_generators(),
                Tensor::from_data({0.1, 0.2, 0.384900179459751, 0, 0.0625, -0.25}, {3, 2}), 1e-12),
          b + ": the errors are independent generators");
    // one dimension: generators of one sign are not merged
    const PolyZonotope Q(vec({0.0}), Tensor::from_data({1, -2, 3, 1}, {4, 1}),
                         Tensor::zeros({0, 1}), {{1}, {3}, {2}, {4}}, {1});
    const PolyZonotope S = Q.relax_exponents();
    check(close(S.generators(), Tensor::from_data({-1, 3, 1}, {3, 1})) &&
              close(S.independent_generators(), Tensor::from_data({-0.769800358919501}, {1, 1}),
                    1e-12),
          b + ": one dimension");
    // odd difference stays
    const PolyZonotope T(vec({0.0, 0.0}), Tensor::from_data({1, 0.5, 2, 1, -1, 1}, {3, 2}),
                         Tensor::zeros({0, 2}), {{3, 1}, {1, 1}, {2, 1}}, {1, 2});
    check(close(T.relax_exponents().generators(), Tensor::from_data({3, 1.5, -1, 1}, {2, 2})),
          b + ": the odd difference stays");
    // the graph of all merges
    const Tensor A = P.relax_exponents_graph();
    check(close(A,
                Tensor::from_data({0, 0.384900179459751, 0, 0, 0.384900179459751, 0, 0, 0, 0, 0, 0,
                                   0.125, 0, 0, 0.125, 0},
                                  {4, 4}),
                1e-12),
          b + ": the graph");
}

/// The relaxed set encloses the points of the original: at equal factors they differ by at most the
/// added independent generators.
void property(const std::string &b) {
    Rng rng(4);
    for (int k = 0; k < 6; ++k) {
        const PolyZonotope P = PolyZonotope::generate_random(rng, 2, std::nullopt, 6, 2, 0);
        const PolyZonotope R = P.relax_exponents();
        const std::vector<double> g = R.independent_generators().data();
        std::vector<double> bound(2, 0.0);
        for (std::size_t i = 0; i < g.size(); ++i) {
            bound[i % 2] += std::abs(g[i]);
        }
        std::map<int64_t, double> alpha;
        for (const int64_t id : P.ids()) {
            alpha[id] = rng.uniform(-1.0, 1.0);
        }
        const std::vector<double> x = test::point(P, alpha, {});
        const std::vector<double> y = test::point(R, alpha, {});
        check(std::abs(x[0] - y[0]) <= bound[0] + 1e-9 && std::abs(x[1] - y[1]) <= bound[1] + 1e-9,
              b + ": the relaxed set holds the points");
        check(R.num_dependent() <= P.num_dependent(), b + ": no more generators");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        hand_cases(b);
        property(b);
    });
    const PolyZonotope P = test::sample_poly();
    check(test::raises([&] { (void)P.relax_exponents(-1); }, Error::wrong_value),
          "relax_exponents: a negative eta");
    check(test::raises([&] { (void)P.relax_exponents_graph(-1); }, Error::wrong_value),
          "relax_exponents_graph: a negative eta");
    {
        ChecksScope off(false);
        check(P.relax_exponents().dim() == P.dim(), "relax_exponents: checks off");
    }
    return test::finish("poly_zonotope relax_exponents");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
