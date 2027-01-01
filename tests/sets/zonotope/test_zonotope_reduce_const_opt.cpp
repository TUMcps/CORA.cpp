// test_zonotope_reduce_const_opt - Zonotope::reduce_const_opt

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/private/priv_reduceConstOpt.m
// PROPERTY: contSet/@zonotope/private/priv_reduceConstOpt.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

const char *const kMethods[] = {"constOpt"};

/// Whether R reaches at least as far as Z in random directions and along the axes.
bool covers(const Zonotope &R, const Zonotope &Z, Rng &rng) {
    const int64_t n = Z.dim();
    for (int64_t k = 0; k < 60; ++k) {
        const Tensor d = Tensor::like(Z.center(), rng.normal(std::size_t(n), 1.0), {n});
        const double reach = Z.support_function(d).item();
        if (!(R.support_function(d).item() >= reach - 1e-7 * (1 + std::abs(reach)))) {
            return false;
        }
    }
    return true;
}

/// The hexagon with the generators (1, 0), (0, 1) and (1, 1): no parallelogram around it has less
/// than the area 16.
void hexagon(const std::string &b) {
    const Zonotope Z(vec({1.0, -1.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}}));
    Rng rng(1);
    const Zonotope R = Z.reduce("constOpt", 1);
    check(R.nr_generators() == 2 && covers(R, Z, rng), b + ": constOpt encloses");
    check(std::abs(R.volume().item() - 16.0) < 1e-6, b + ": constOpt finds the area 16");
}

/// Random zonotopes at several orders and sizes are enclosed with at most order * n generators.
void random_sets(const std::string &b) {
    Rng rng(29);
    for (int trial = 0; trial < 6; ++trial) {
        const int64_t n = 2 + trial % 3;
        const int order = 1 + trial % 2;
        Zonotope Z = Zonotope::generate_random(rng, n, std::nullopt, 3 * n + 1);
        if (trial % 3 == 2) {
            Z = Z * (trial == 2 ? 1000.0 : 0.001);
        }
        for (const std::string method : kMethods) {
            const Zonotope R = Z.reduce(method, order);
            check(R.nr_generators() <= order * n, b + ": " + method + ", the order");
            check(covers(R, Z, rng), b + ": " + method + ", an enclosure");
        }
    }
}

/// Few generators stay, dimension 1 is the interval, a flat set and wrong orders.
void edges(const std::string &b) {
    // a square, an interval on the line and a flat set
    const Zonotope Z(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
    const Zonotope line(vec({2.0}), Tensor({{1.0}, {-2.0}, {0.5}}));
    const Zonotope flat(vec({0.0, 0.0}), Tensor({{1.0, 1.0}, {2.0, 2.0}, {0.5, 0.5}}));
    for (const std::string method : kMethods) {
        check(Z.reduce(method, 1).generators().data() == Z.generators().data(),
              b + ": " + method + ", few generators");
        const Zonotope R = line.reduce(method, 1);
        check(R.nr_generators() == 1 && std::abs(R.generators().abs().item() - 3.5) < 1e-9,
              b + ": " + method + " in one dimension");
    }
    check(test::raises([&] { flat.reduce("constOpt", 1); }, Error::not_supported),
          b + ": constOpt of a flat set");
    for (const std::string method : kMethods) {
        check(test::raises([&] { Z.reduce(method, 0); }, Error::wrong_value),
              b + ": " + method + ", order 0");
    }
    const Zonotope batch = Zonotope::stack({flat, flat});
    check(test::raises([&] { batch.reduce_const_opt(1); }, Error::not_supported), b + ": a batch");
    check(test::raises([&] { Z.reduce_const_opt(0); }, Error::wrong_value),
          b + ": order 0, by name");
    ChecksScope off(false);
    check(Z.reduce_const_opt(1).nr_generators() == 2, b + ": with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        hexagon(b);
        random_sets(b);
        edges(b);
    });
    return test::finish("zonotope reduce_const_opt");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
