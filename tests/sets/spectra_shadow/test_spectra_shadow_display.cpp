// test_spectra_shadow_display - the text of a spectrahedral shadow
//
//   HAND       the class, the dimension and the fields

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/display.m
// CORA: contSet/@spectraShadow/getPrintSetInfo.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    const std::string s = SpectraShadow::inf(2).display();
    check(s.find("SpectraShadow") != std::string::npos &&
              s.find("dimension 2") != std::string::npos && s.find('G') != std::string::npos,
          "the class and the dimension");
    check(test::raises([] { SpectraShadow(Tensor({1.0})); }, Error::wrong_input_in_constructor),
          "a vector is no stack of matrices");
    ChecksScope off(false);
    check(!SpectraShadow::empty(1).display().empty(), "valid with checks off");
    return test::finish("spectra_shadow display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
