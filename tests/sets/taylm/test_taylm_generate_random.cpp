// test_taylm_generate_random - random models

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@taylm/generateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/taylm/taylm.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(2);
    const std::vector<Taylm> x = Taylm::generate_random(rng, 3);
    check(x.size() == 3 && x[0].num_vars() == 3, "one model per coordinate");
    check(!Taylm::generate_random(rng).empty(), "a random dimension");
    check(test::raises([&] { Taylm::generate_random(rng, -1); }, Error::wrong_value),
          "a negative dimension");
    ChecksScope off(false);
    check(Taylm::generate_random(rng, 2).size() == 2, "with the checks off");
    return test::finish("taylm generate random");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
