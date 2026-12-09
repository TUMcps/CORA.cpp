// version - the version of the library, vYEAR.MAJOR.MINOR
//
// CMake compiles this file, and only this one, with CORACPP_VERSION, the VERSION of project() in
// CMakeLists.txt ("2027.0.0"); the text adds the "v". A change of the version thus rebuilds this
// file alone.
//
// Syntax:
//           text = version();
//
// Outputs:
//           text - the version, "v2027.0.0"
//
// See also: cora/global/version.h

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: global/macros/CORAVERSION.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/version.h"

#include <string>

#ifndef CORACPP_VERSION
#error "CORACPP_VERSION is set by CMakeLists.txt for this file"
#endif

namespace cora {


// ===========================================  MAIN  =========================================== //

std::string version() {
    // 1. v and the version of the project
    return std::string("v") + CORACPP_VERSION;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
