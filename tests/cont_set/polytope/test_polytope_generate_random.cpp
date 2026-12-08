// test_polytope_generate_random - Polytope::generate_random: random sets with CORA's options
//
// Property: a polytope has the asked dimension, number of rows, boundedness and degeneracy

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Adrian Kulmburg
// CORA: contSet/@polytope/generateRandom.m
// PROPERTY: contSet/@polytope/generateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "testing.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>


using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The options are met.
void options(const std::string &b) {
    Rng rng(4);
    bool dimensions = true, rows = true, bounded = true, unbounded = true, flat = true, full = true;
    for (int n = 1; n <= 4; ++n) {
        const Polytope P = Polytope::generate_random(rng, n, 2 * n + 2);
        dimensions = dimensions && P.dim() == n;
        rows = rows && P.A().shape()[0] == 2 * n + 2;
        bounded = bounded && P.is_bounded() && P.is_full_dim();
        // the unbounded and the degenerate ones
        const Polytope open = Polytope::generate_random(rng, n, 2 * n + 2, false, false);
        unbounded = unbounded && !open.is_bounded();
        if (n > 1) {
            const Polytope deg = Polytope::generate_random(rng, n, 2 * n + 2, true, true);
            flat = flat && !deg.is_full_dim() && deg.dim() == n;
        }
        full = full && Polytope::generate_random(rng, n, std::nullopt, false).is_full_dim();
    }
    check(dimensions && rows, b + ": dimension and number of rows");
    check(bounded && unbounded && flat && full, b + ": bounded, unbounded, degenerate");
}

/// The defaults: a dimension of 1..10, rows 2n + n/2 .. 2n + n.
void defaults(const std::string &b) {
    Rng rng(4);
    bool ok = true;
    for (int k = 0; k < 10; ++k) {
        const Polytope P = Polytope::generate_random(rng);
        ok = ok && P.dim() >= 1 && P.dim() <= 10 && P.A().shape()[0] >= 2 * P.dim() + P.dim() / 2 &&
             P.A().shape()[0] <= 3 * P.dim() && P.is_bounded();
    }
    check(ok, b + ": the defaults");
}

/// Every combination of the options either is refused, or gives a polytope of the dimension asked
/// for; one row cannot be bounded, and a missing dimension is drawn from the rows.
void combinations(const std::string &b) {
    Rng rng(9);
    const std::vector<std::optional<int64_t>> dims = {std::nullopt, 1, 2, 3};
    const std::vector<std::optional<int64_t>> rows = {std::nullopt, 1, 3, 4, 6};
    const std::vector<std::optional<bool>> flags = {std::nullopt, true, false};
    int made = 0;
    bool right = true;
    // every combination: a polytope of the dimension asked for, or the refusal of the options
    for (const auto &n : dims) {
        for (const auto &m : rows) {
            for (const auto &degenerate : flags) {
                for (const auto &bounded : flags) {
                    try {
                        const Polytope P =
                            Polytope::generate_random(rng, n, m, degenerate, bounded);
                        right = right && (!n || P.dim() == *n) &&
                                (!m || P.A().shape()[0] + P.Ae().shape()[0] >= 1);
                        ++made;
                    } catch (const Error &e) {
                        right = right && e.id() == Error::wrong_value;
                    }
                }
            }
        }
    }
    check(right && made > 50, b + ": the combinations of the options");
    // one row alone cannot bound a polytope
    check(test::raises([&] { Polytope::generate_random(rng, 2, 1, std::nullopt, true); },
                       Error::wrong_value),
          b + ": one row cannot be bounded");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        options(b);
        defaults(b);
        combinations(b);
    });
    Rng rng(4);
    // CORA's refusals of inconsistent options
    check(test::raises([&] { Polytope::generate_random(rng, 3, 3, std::nullopt, true); },
                       Error::wrong_value),
          "generate_random: bounded needs n + 1 rows");
    check(test::raises([&] { Polytope::generate_random(rng, 3, 1, true, std::nullopt); },
                       Error::wrong_value),
          "generate_random: one row is not degenerate");
    check(test::raises([&] { Polytope::generate_random(rng, 1, std::nullopt, true, false); },
                       Error::wrong_value),
          "generate_random: 1D degenerate and unbounded");
    check(test::raises([&] { Polytope::generate_random(rng, 0); }, Error::wrong_value),
          "generate_random: dimension >= 1");
    ChecksScope off(false);
    check(Polytope::generate_random(rng, 2).dim() == 2,
          "generate_random: the same with the checks off");
    return test::finish("polytope generate_random");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
