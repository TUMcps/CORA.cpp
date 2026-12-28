// test_taylm_display - the display of a model

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@taylm/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/taylm/taylm.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    const std::vector<Taylm> x = Taylm::from_interval(Interval(vec({1.0}), vec({3.0})));
    const std::string text = display(x[0] * x[0]);
    check(text.find("4*a1 + 1*a1^2") != std::string::npos, "the terms by degree: " + text);
    check(display(Taylm::constant(0.0, 1)).find('0') != std::string::npos, "the zero model");
    check(test::raises([] { Taylm::constant(1.0, -1); }, Error::wrong_value), "no model");
    ChecksScope off(false);
    check(!display(x[0]).empty(), "with the checks off");
    return test::finish("taylm display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
