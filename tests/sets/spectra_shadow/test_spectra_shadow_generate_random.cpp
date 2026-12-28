// test_spectra_shadow_generate_random - random sets
//
//   PROPERTY   the sizes; the variables of the centers of the ellipsoid and the polytope solve the
//              inequality of a set without a polytope part; a degenerate set lies in a plane
//   ERROR      one generator, a degenerate unbounded line, a distribution that is not known

// Authors:       Claude Opus 5.6, Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   28-December-2026
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/generateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "testing.h"

#include <optional>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(4);
    const SpectraShadow S = SpectraShadow::generate_random(rng, 3, std::nullopt, 7, "gamma");
    // the ellipsoid and the polytope with three each, their image with three more, the segment
    check(S.dim() == 3 && S.num_generators() == 10, "the sizes");
    check(close(SpectraShadow::generate_random(rng, std::nullopt, vec({1.0, 2.0})).c(), {1.0, 2.0}),
          "the center");
    const SpectraShadow flat =
        SpectraShadow::generate_random(rng, 2, std::nullopt, 4, "exp", true, true);
    const Tensor &G = flat.generators();
    check(G.matrix_transpose().matmul(G).eigh().first.min().item() < 1e-12, "without volume");
    // of a random size
    check(SpectraShadow::generate_random(rng).dim() >= 1, "random sizes");
    check(
        test::raises([&] { SpectraShadow::generate_random(rng, 2, std::nullopt, 1); },
                     Error::wrong_value) &&
            test::raises(
                [&] {
                    SpectraShadow::generate_random(rng, 1, std::nullopt, 4, "exp", false, true);
                },
                Error::not_supported) &&
            test::raises([&] { SpectraShadow::generate_random(rng, 2, std::nullopt, 4, "normal"); },
                         Error::wrong_value),
        "refused: one generator, a degenerate unbounded line, normal");
    const SpectraShadow open =
        SpectraShadow::generate_random(rng, 2, std::nullopt, 4, "uniform", false, true);
    check(!open.is_bounded() && !open.is_full_dim(), "unbounded and degenerate");
    ChecksScope off(false);
    check(SpectraShadow::generate_random(rng, 2).dim() == 2, "valid with checks off");
    return test::finish("spectra_shadow generate_random");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
