// version - the version of the library, vYEAR.MAJOR.MINOR
//
// The version has the pattern vYEAR.MAJOR.MINOR; the first release is v2027.0.0, and the uploads
// before it carry .devN (v2027.0.0.dev1, PEP 440). It has one source, CORACPP_VERSION in
// CMakeLists.txt, which only version.cpp is compiled with; the Python package reads it from there
// (cora.version(), cora.__version__ without the "v", the version of the wheel).
//
// Syntax:
//           text = version();
//
// Outputs:
//           text - the version, "v2027.0.0.dev1"
//
// See also: global/help.h, global/banner.h

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: global/macros/CORAVERSION.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <string>

namespace cora {

/// The version of the library, "v2027.0.0.dev1" (vYEAR.MAJOR.MINOR, .devN before the release).
std::string version();

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
