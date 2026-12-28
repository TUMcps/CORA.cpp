// test_spectra_shadow_noops - the operations that need a semidefinite program
//
//   ERROR      every one of them, by its name

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: there is no solver for semidefinite programs

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "testing.h"

#include <functional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    const SpectraShadow S(Interval(vec({0.0}), vec({1.0})));
    Rng rng(4);
    // the checks do not matter: an operation without an answer never gives one
    for (const bool on : {true, false}) {
        ChecksScope scope(on);
        const std::vector<std::pair<std::string, std::function<void()>>> operations{
            {"center", [&] { S.center(); }},
            {"support_function", [&] { S.support_function(vec({1.0})); }},
            {"support_vector", [&] { S.support_vector(vec({1.0})); }},
            {"interval", [&] { S.interval(); }},
            {"rand_point", [&] { S.rand_point(1, rng); }},
            {"vertices", [&] { S.vertices(); }},
            {"contains", [&] { S.contains(vec({0.5})); }},
            {"representsa", [&] { S.representsa("emptySet"); }},
            {"is_bounded", [&] { S.is_bounded(); }},
            {"is_full_dim", [&] { S.is_full_dim(); }}};
        // each raises the error that names it
        for (const auto &[name, call] : operations) {
            try {
                call();
                check(false, name + " is refused");
            } catch (const Error &e) {
                check(e.id() == Error::not_supported &&
                          std::string(e.what()).find(name) != std::string::npos,
                      name + " is refused by its name");
            }
        }
    }
    check(test::raises([&] { S.interval(); }, Error::not_supported), "an error, not a set");
    ChecksScope off(false);
    check(S.dim() == 1, "the dimension is known");
    return test::finish("spectra_shadow noops");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
