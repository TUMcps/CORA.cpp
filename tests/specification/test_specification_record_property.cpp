// test_specification_record_property - the texts of random specifications and STL intervals

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: specification/@specification/printSpec.m
// PROPERTY: specification/@specification/printSpec.m
// PROPERTY: specification/@stlInterval/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "cora/specification/stl_interval.h"
#include "record_testing.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::specification;
using test::check;
using test::record::check_texts;
using test::record::field;
using test::record::random;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A safe and an unsafe set, printed with the data of the set.
void specifications(Rng &rng, const std::string &b) {
    const Tensor c = random(rng, {2}), G = random(rng, {3, 2});
    check_texts(Specification::safe_set(Zonotope(c, G)).record(),
                {field("S/center", c), field("S/generators", G)}, "", b + ": safe set");
    const Tensor sup = c + random(rng, {2}).abs();
    check_texts(Specification::unsafe_set(Interval(c, sup)).record(),
                {field("S/inf", c), field("S/sup", sup)}, "", b + ": unsafe set");
}

/// The text of an interval read back: the brackets tell the ends, the numbers the bounds.
void stl_intervals(Rng &rng, const std::string &b) {
    for (int k = 0; k < 16; ++k) {
        const double lo = rng.uniform(0.0, 4.0), hi = lo + rng.uniform(0.5, 4.0);
        const bool left = (k & 1) != 0, right = (k & 2) != 0;
        const std::string text = StlInterval(lo, hi, left, right).to_string();
        const std::vector<double> x = test::record::numbers(text);
        check(x.size() == 2 && test::record::shows(x[0], lo) && test::record::shows(x[1], hi) &&
                  text.front() == (left ? '[' : '(') && text.back() == (right ? ']' : ')'),
              b + ": the text of an STL interval: " + text);
    }
    check(StlInterval::empty().to_string() == "{}", b + ": the empty interval");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        Rng rng(13);
        for (int k = 0; k < 3; ++k) {
            specifications(rng, b);
        }
        stl_intervals(rng, b);
    });
    return test::finish("specification record property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
