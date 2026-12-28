// vnnlib2cora - the property of a .vnnlib file
//
// Syntax:
//           VnnLibProperty P = vnnlib2cora(file);
//
// Inputs:
//           file - a .vnnlib file, any string
//
// Outputs:
//           P - the property, as parse_vnnlib gives it
//
// See also: cora/nn/vnnlib/vnnlib.h
//
// References: none (the VNN-LIB standard, www.vnnlib.org)

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: converter/neuralnetwork2cora/vnnlib2cora.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/nn/vnnlib/vnnlib.h"

#include <fstream>
#include <ios>
#include <sstream>
#include <string>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The bytes of the file.
std::string aux_text(const std::string &file) {
    std::ifstream stream(file, std::ios::binary);
    if (!stream) {
        CORA_FAIL(Error::file_not_found, "no file " + file);
    }
    std::ostringstream text;
    text << stream.rdbuf();
    return text.str();
}

} // namespace


// ===========================================  MAIN  =========================================== //

VnnLibProperty vnnlib2cora(const std::string &file) {
    // check inputs
    InputChecks checks;

    // 1. the property of the text of the file
    return parse_vnnlib(aux_text(file));
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
