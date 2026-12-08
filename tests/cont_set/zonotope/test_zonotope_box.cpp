// test_zonotope_box - zonotope box: the box around the zonotope, as a zonotope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/box.m
// PROPERTY: contSet/@zonotope/box.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstdint>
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

/// The center stays, the generators become diag(sum |G|).
void box_of_a_known_zonotope(const std::string &b) {
    const Zonotope Z(vec({1.0, -2.0}), Tensor({{1.0, -2.0}, {-3.0, 0.5}, {0.5, 0.0}}));
    const Zonotope B = Z.box();
    check(close(B.center(), Z.center(), 0), b + ": the center stays");
    check(close(B.generators(), std::vector<double>{4.5, 0, 0, 2.5}, 0), b + ": diag(sum |G|)");
    const Zonotope batch = Zonotope::stack({Z, Z + vec({1.0, 1.0})}).box();
    check(batch.generators().shape() == std::vector<int64_t>({2, 2, 2}), b + ": batch shape");
}

/// Stated property: the box has the interval hull of the zonotope, contains it, and is a box.
void box_has_the_interval_hull(const std::string &b) {
    cora::Rng rng(12);
    const Zonotope Z = Zonotope::generate_random(rng, 4, std::nullopt, 7);
    const Zonotope B = Z.box();
    check(close(B.interval().inf(), Z.interval().inf(), 0) &&
              close(B.interval().sup(), Z.interval().sup(), 0),
          b + ": the same interval hull");
    for (int k = 0; k < 20; ++k) {
        const std::vector<double> d = test::random_direction(rng, 4);
        check(test::support(B, d) >= test::support(Z, d) - 1e-12, b + ": the box contains Z");
    }
    check(B.box().generators().shape() == B.generators().shape(), b + ": a box is its own box");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        box_of_a_known_zonotope(b);
        box_has_the_interval_hull(b);
    });
    ChecksScope off(false);
    const Zonotope Z(vec({0.0}), Tensor({{1.0}, {-2.0}}));
    check(close(Z.box().generators(), std::vector<double>{3}, 0),
          "box: the same with the checks off");
    return test::finish("zonotope box");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
