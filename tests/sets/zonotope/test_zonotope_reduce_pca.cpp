// test_zonotope_reduce_pca - Zonotope reduce_pca: the box of the generators in their principal axes
//
// More nonzero generators than dimensions become n generators of the box in the axes of G G';
// with at most n nonzero generators the zonotope stays. A hand case on the diagonal, the stated
// property (the result holds the zonotope, in n generators) on random zonotopes, a hand case of a
// higher order, and the errors.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/reduce.m
// CORA: contSet/@zonotope/private/priv_reducePCA.m
// PROPERTY: contSet/@zonotope/private/priv_reducePCA.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Stated property: n generators, the same center, and every support function at least that of Z.
void reduce_property(const std::string &b) {
    Rng rng(17);
    for (int k = 0; k < 10; ++k) {
        const Zonotope Z = Zonotope::generate_random(rng, 3, std::nullopt, 8);
        const Zonotope R = Z.reduce_pca();
        check(R.generators().shape() == std::vector<int64_t>({3, 3}), b + ": n generators");
        check(close(R.center(), Z.center()), b + ": the center stays");
        for (int d = 0; d < 10; ++d) {
            std::vector<double> v(3);
            rng.normal(v.data(), 3, 1.0);
            const Tensor dir = Tensor::from_data(v, {3});
            check(R.support_function(dir).item() >= Z.support_function(dir).item() - 1e-9,
                  b + ": the result holds the zonotope");
        }
    }
}

/// Order 2: the two costliest generators to box stay, the other three become their box.
void order_property(const std::string &b) {
    const Zonotope Z(Tensor({0.0, 0.0}),
                     Tensor({{3.0, 0.0}, {2.0, 2.0}, {0.0, 1.0}, {1.0, -1.0}, {0.5, 0.0}}));
    const Zonotope R = Z.reduce_pca(2);
    check(R.generators().shape() == std::vector<int64_t>({4, 2}), b + ": n * order generators");
    // the diagonal generators score 2 and 1, the axis-aligned ones 0: those are boxed
    check(close(R.generators().take({0, 1}, -2), Tensor({{2.0, 2.0}, {1.0, -1.0}})),
          b + ": the kept generators");
    check(close(R.generators().take({2, 3}, -2).abs().sum(-2, true), Tensor({{3.5, 1.0}}), 1e-12),
          b + ": the box of the others");
    check(close(Z.reduce_pca(4).generators(), Z.generators()), b + ": few enough stay");
    check(close(Z.reduce("pca", 2).generators(), R.generators()), b + ": reduce takes the order");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        // two generators in the plane stay as they are
        const Zonotope two(Tensor({1.0, 2.0}), Tensor({{1.0, 0.0}, {0.5, 1.0}}));
        check(close(two.reduce_pca().generators(), two.generators()), b + ": n generators stay");
        // axis-aligned generators: the box, in the axes (the signs of the axes are free)
        const Zonotope diag(Tensor({0.0, 0.0}), Tensor({{3.0, 0.0}, {1.0, 0.0}, {0.0, 2.0}}));
        const Zonotope R = diag.reduce_pca();
        check(close(R.generators().abs().sum(-2, true), Tensor({{4.0, 2.0}}), 1e-12),
              b + ": the box of the axis-aligned generators");
        reduce_property(b);
        order_property(b);
    });
    check(test::raises([] { Zonotope(Tensor({0.0}), Tensor({{1.0}})).reduce_pca(0); },
                       Error::wrong_value),
          "reduce_pca: order 0");
    ChecksScope off(false);
    check(Zonotope(Tensor({0.0}), Tensor({{1.0}})).reduce_pca().dim() == 1,
          "reduce_pca: valid with the checks off");
    return test::finish("zonotope reduce_pca");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
