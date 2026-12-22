// lean - the lean backend of Tensor: float64 tensors with the arithmetic of the CORALean oracle
//
// Syntax:
//           BackendScope scope("lean");
//           Tensor t({{1, 2}, {3, 4}});
//           bool b = is_lean(t);
//           bool c = certifies(t);
//
// See also: tensor.h, eigen.h, lean/oracle.h

// Authors:       Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/backend_registry.h"
#include "cora/global/tensor/tensor.h"

#include <memory>

namespace cora {

/// The lean backend of a spec after the name, for `backend("name")` and `BackendScope`; it has
/// neither device nor options, so a spec with either is an error.
std::shared_ptr<Tensor::Backend> lean_backend(const BackendSpec &spec = {});

/// What the lean backend says about itself in the list of backends.
BackendDoc lean_doc();

/// Whether the tensor belongs to the lean backend.
bool is_lean(const Tensor &t);

/// Whether a verdict computed from the tensor is read as a certificate, as on the lean backend: an
/// algorithm without a theorem then does not answer.
bool certifies(const Tensor &t);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
