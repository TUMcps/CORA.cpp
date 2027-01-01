// test_zonotope_hausdorff_distance_to_box - zonotope hausdorff_distance_to_box: distance to the box

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@zonotope/dH2box.m
// PROPERTY: contSet/@zonotope/dH2box.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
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

/// One generator (1, 1): the box has radius (1, 1), every method has a hand-computed value.
void each_method_on_one_generator(const std::string &b) {
    const Zonotope Z(vec({0.0, 0.0}), Tensor({{1.0, 1.0}}));
    check(close(Z.hausdorff_distance_to_box("naive").item(), std::sqrt(2.0), 1e-14), b + ": naive");
    check(close(Z.hausdorff_distance_to_box("wgreedy").item(), 2.0, 1e-14), b + ": wgreedy");
    check(close(Z.hausdorff_distance_to_box("wopt").item(), std::sqrt(2.0), 1e-14), b + ": wopt");
    check(close(Z.hausdorff_distance_to_box("exact").item(), std::sqrt(2.0), 1e-4), b + ": exact");
    check(
        close(Z.hausdorff_distance_to_box().item(), Z.hausdorff_distance_to_box("exact").item(), 0),
        b + ": the default of a plane is exact");
    const Zonotope Z4(vec({0.0, 0.0, 0.0, 0.0}), Tensor({{1.0, 1.0, 1.0, 1.0}}));
    check(close(Z4.hausdorff_distance_to_box().item(), 2.0, 1e-14),
          b + ": the default above 3-D is naive");
    const Zonotope Z1(vec({0.0}), Tensor({{1.0}, {-2.0}}));
    check(close(Z1.hausdorff_distance_to_box("exact").item(), 0.0, 0),
          b + ": a box in one dimension");
}

/// A batch gives one number per member.
void a_batch_gives_a_number_per_member(const std::string &b) {
    const Zonotope Z(vec({0.0, 0.0}), Tensor({{1.0, 1.0}}));
    const Zonotope Z2(vec({0.0, 0.0}), Tensor({{2.0, 0.0}}));
    const Tensor d = Zonotope::stack({Z, Z2}).hausdorff_distance_to_box("wopt");
    check(d.shape() == std::vector<int64_t>({2}), b + ": shape (2)");
    check(close(d.data()[1], 0.0, 1e-14), b + ": a segment along an axis is its box");
}

/// Stated property: the distance is at most the sum of the lengths of the generators (the bound
/// of [Althoff 2010]), and zero for a box.
void bounded_by_the_generator_lengths(const std::string &b) {
    cora::Rng rng(24);
    for (int n = 2; n <= 3; ++n) {
        const Zonotope Z = Zonotope::generate_random(rng, n, std::nullopt, 5);
        double sum = 0;
        const std::vector<double> G = Z.generators().data();
        for (int j = 0; j < 5; ++j) {
            double len = 0;
            for (int i = 0; i < n; ++i) {
                len += G[i * 5 + j] * G[i * 5 + j];
            }
            sum += std::sqrt(len);
        }
        check(Z.hausdorff_distance_to_box("exact").item() <= sum + 1e-9,
              b + ": exact <= sum of lengths");
        check(Z.hausdorff_distance_to_box("naive").item() <= sum + 1e-9,
              b + ": naive <= sum of lengths");
        check(Z.hausdorff_distance_to_box("exact").item() >= 0, b + ": nonnegative");
    }
    const Zonotope box(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 2.0}}));
    // a box has distance 0
    check(close(box.hausdorff_distance_to_box("exact").item(), 0.0, 1e-12),
          b + ": a box has distance 0");
}

/// A matrix zonotope: the distance over the entries of its matrices.
void matrices_by_their_entries(const std::string &b) {
    const Zonotope M = Zonotope::matrix(
        Tensor({{1.0, 2.0, 0.0}, {0.0, 1.0, 1.0}}),
        Tensor::from_data({1.0, 0.0, 2.0, 0.0, 1.0, 0.0, 0.0, 3.0, 0.0, 1.0, 0.0, 1.0}, {2, 2, 3}));
    for (const char *method : {"naive", "wopt"}) {
        check(close(M.hausdorff_distance_to_box(method),
                    M.stacked().hausdorff_distance_to_box(method), 1e-14),
              b + ": a matrix zonotope as its stacked entries, " + method);
    }
}

/// "ell" by hand and as a bound: of [1 0 1; 0 1 1] the first two generators are the unit box (ball
/// radius 1, distance (1 - 1 / sqrt(2)) sqrt(2)), the third is left over with sqrt(2).
void ell_bounds() {
    const Zonotope Z(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}}));
    check(std::abs(Z.hausdorff_distance_to_box("ell").item() -
                   (std::sqrt(2.0) - 1 + std::sqrt(2.0))) < 1e-12,
          "hausdorff_distance_to_box: ell by hand");
    cora::Rng rng(7);
    for (int k = 0; k < 10; ++k) {
        const Zonotope R = Zonotope::generate_random(rng, 2, std::nullopt, 5);
        check(R.hausdorff_distance_to_box("ell").item() >=
                  R.hausdorff_distance_to_box("exact").item() - 1e-12,
              "hausdorff_distance_to_box: ell is at least the distance");
    }
    check(test::raises([&] { (void)Zonotope::stack({Z, Z}).hausdorff_distance_to_box("ell"); },
                       Error::not_supported),
          "hausdorff_distance_to_box: ell of a batch");
}

/// Unknown methods are refused; with the checks off the result is the same.
void checks_and_their_switch() {
    const Zonotope Z(vec({0.0, 0.0}), Tensor({{1.0, 1.0}}));
    check(test::raises([&] { Z.hausdorff_distance_to_box("fast"); }, Error::wrong_value),
          "hausdorff_distance_to_box: unknown method");
    const double on = Z.hausdorff_distance_to_box("wopt").item();
    ChecksScope off(false);
    check(Z.hausdorff_distance_to_box("wopt").item() == on,
          "hausdorff_distance_to_box: checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        each_method_on_one_generator(b);
        a_batch_gives_a_number_per_member(b);
        bounded_by_the_generator_lengths(b);
        matrices_by_their_entries(b);
    });
    ell_bounds();
    checks_and_their_switch();
    return test::finish("zonotope hausdorff_distance_to_box");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
