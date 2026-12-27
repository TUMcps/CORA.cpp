// test_cont_set_interval_matrix - an interval matrix times a set

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Viktor Kotsev
// CORA: contSet/@conZonotope/mtimes.m
// CORA: contSet/@polytope/mtimes.m
// CORA: contSet/@zonoBundle/mtimes.m
// CORA: contSet/@interval/mtimes.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The image holds M x for random matrices M of [M] and points x of the set.
void encloses_products(const std::string &b) {
    Rng rng(8);
    const Interval M = Interval::matrix(Tensor({{0.9, -0.2}, {0.0, 1.0}, {-1.0, 0.5}}),
                                        Tensor({{1.1, 0.2}, {0.0, 2.0}, {-0.5, 0.5}}));
    const Zonotope Z(vec({1.0, 0.5}), Tensor({{1.0, 0.0}, {0.5, 0.5}, {0.0, 0.3}}));
    const ConZonotope cz(Z.center(), Z.generators(), Tensor({{1.0, 1.0, 0.0}}), vec({0.5}));
    const ZonoBundle bundle({Z, Zonotope(vec({1.0, 0.0}), Tensor::eye(2))});
    const Polytope P(cz), V(P.vertices());
    const std::vector<std::pair<Set, Set>> cases = {{cz, cz.linear_map(M)},
                                                    {bundle, bundle.linear_map(M)},
                                                    {P, P.linear_map(M)},
                                                    {V, V.linear_map(M)}};
    // points of the set times matrices of [M]
    for (const auto &[S, image] : cases) {
        const Tensor X = S->rand_point(30, rng);
        for (int k = 0; k < 10; ++k) {
            const Tensor A = M.rand_point(1, rng).squeeze(0);
            const Tensor Y = X.matmul(A.matrix_transpose());
            for (int j = 0; j < 6; ++j) {
                const std::vector<double> d = test::random_direction(rng, 3);
                check(Y.matmul(test::column(d)).max().item() <= test::support(image, d) + 1e-7,
                      b + ": " + S.class_name() + " holds the products");
            }
        }
    }
}

/// [1, 3] times the square by hand; a matrix of one point is the plain image.
void by_hand(const std::string &b) {
    const Polytope P(Interval(vec({-1.0, -1.0}), vec({1.0, 1.0})));
    const Interval M =
        Interval::matrix(Tensor({{1.0, 0.0}, {0.0, 1.0}}), Tensor({{3.0, 0.0}, {0.0, 1.0}}));
    const Tensor d = vec({1.0, 0.0}), e = vec({0.0, 1.0});
    check(test::close(P.linear_map(M).support_function(d).item(), 3.0) &&
              test::close(P.linear_map(M).support_function(e).item(), 1.0),
          b + ": polytope");
    const ConZonotope cz(Zonotope(vec({0.0, 0.0}), Tensor::eye(2)));
    check(test::close(cz.linear_map(M).support_function(d).item(), 3.0), b + ": conZonotope");
    const Tensor A({{1.0, 2.0}, {0.0, 1.0}});
    check(test::close(P.linear_map(Interval::matrix(A, A)).support_function(d).item(),
                      P.linear_map(A).support_function(d).item()),
          b + ": a matrix without width");
    check(Polytope::empty(2).linear_map(M).representsa("emptySet"), b + ": the empty set");
}

/// Wrong sizes and an unbounded polytope.
void refused() {
    const Interval M = Interval::matrix(Tensor({{1.0, 0.0, 1.0}}), Tensor({{1.0, 1.0, 1.0}}));
    const Zonotope Z(vec({0.0, 0.0}), Tensor::eye(2));
    using test::raises;
    check(raises([&] { ConZonotope(Z).linear_map(M); }, Error::dimension_mismatch), "conZonotope");
    check(raises([&] { ZonoBundle::from(Z).linear_map(M); }, Error::dimension_mismatch),
          "zonoBundle");
    check(raises([&] { Polytope(Z).linear_map(M); }, Error::dimension_mismatch), "polytope");
    const Interval N = Interval::matrix(Tensor({{1.0, 0.0}}), Tensor({{1.0, 1.0}}));
    const Polytope half(Tensor({{1.0, 0.0}}), vec({1.0}));
    check(raises([&] { half.linear_map(N); }, Error::not_supported), "an unbounded polytope");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        encloses_products(b);
        by_hand(b);
    });
    refused();
    return test::finish("cont_set interval matrix");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
