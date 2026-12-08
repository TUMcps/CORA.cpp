// test_ellipsoid_display - Ellipsoid::display: the text of an ellipsoid

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //


#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <sstream>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        const Ellipsoid E(vec({1.0, 2.0}), Tensor({{4.0, 0.0}, {0.0, 1.0}}));
        const std::string text = E.display();
        check(text.find("ellipsoid") != std::string::npos &&
                  text.find("dimension: 2") != std::string::npos,
              b + ": the class and the dimension");
        check(text.find("center") != std::string::npos &&
                  text.find("shape matrix") != std::string::npos,
              b + ": the center and the shape matrix");
        std::ostringstream stream;
        stream << E;
        check(stream.str() == text, b + ": operator<< prints the same");
    });
    // no input to get wrong; the same with the checks off
    const Ellipsoid E(Tensor({{1.0}}));
    const std::string on = E.display();
    ChecksScope off(false);
    check(E.display() == on, "display: the same with the checks off");
    return test::finish("ellipsoid display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
