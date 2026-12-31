// cora - every public header of CORA.cpp in one include
//
// A program that uses the library includes this, or the headers of what it uses. libtorch's
// backend is part of it when the library was built with libtorch (CORACPP_TORCH).
//
// Syntax:
//           #include "cora/cora.h"
//
// See also: docs/architecture.md, CMake: find_package(CORA) and target CORA::cora

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   30-November-2026
// Reviewed:      08-December-2026 (Tobias Ladner)

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

// IWYU pragma: begin_exports
#include "cora/config.h"

// dynamic systems, their problems and algorithms
#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/linear_arx/linear_arx.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/spaceex/spaceex.h"
#include "cora/dynamics/trajectory/trajectory.h"
// sets, the type-erased Set and the binary registry
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/empty_set/empty_set.h"
#include "cora/sets/fullspace/fullspace.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/registry.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/methods.h"
#include "cora/sets/zonotope/reduction_scope.h"
#include "cora/sets/zonotope/zonotope.h"
// matrix sets (an interval matrix is an Interval)
// tensors, backends, errors, settings, plotting and the CORALean oracle
#include "cora/global/backend/eigen.h"
#include "cora/global/backend/lean.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/linprog.h"
#include "cora/global/methods.h"
#include "cora/global/options.h"
#include "cora/global/oracle/con_zonotope_programs.h"
#include "cora/global/oracle/empty_set.h"
#include "cora/global/oracle/exact_time.h"
#include "cora/global/oracle/interval_matrix.h"
#include "cora/global/oracle/krylov.h"
#include "cora/global/oracle/linear_sys.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/polytope_programs.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/oracle/sparse_matrix.h"
#include "cora/global/plot/color.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/rng.h"
#include "cora/global/semidefprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/threads.h"
#include "cora/global/within_tol.h"
// hybrid automata
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
// neural networks and specifications
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/avg_pool2d.h"
#include "cora/nn/layer/linear/batch_norm.h"
#include "cora/nn/layer/linear/conv2d.h"
#include "cora/nn/layer/linear/conv_transpose2d.h"
#include "cora/nn/layer/linear/elementwise_affine.h"
#include "cora/nn/layer/linear/gather.h"
#include "cora/nn/layer/linear/identity.h"
#include "cora/nn/layer/linear/linear.h"
#include "cora/nn/layer/linear/lip_constr_linear.h"
#include "cora/nn/layer/nonlinear/cos.h"
#include "cora/nn/layer/nonlinear/cube.h"
#include "cora/nn/layer/nonlinear/exp.h"
#include "cora/nn/layer/nonlinear/floor.h"
#include "cora/nn/layer/nonlinear/group_sort.h"
#include "cora/nn/layer/nonlinear/inv_sqrt_root.h"
#include "cora/nn/layer/nonlinear/inverse.h"
#include "cora/nn/layer/nonlinear/max_pool2d.h"
#include "cora/nn/layer/nonlinear/product.h"
#include "cora/nn/layer/nonlinear/reciprocal.h"
#include "cora/nn/layer/nonlinear/relu.h"
#include "cora/nn/layer/nonlinear/root.h"
#include "cora/nn/layer/nonlinear/sigmoid.h"
#include "cora/nn/layer/nonlinear/sign.h"
#include "cora/nn/layer/nonlinear/sin.h"
#include "cora/nn/layer/nonlinear/softmax.h"
#include "cora/nn/layer/nonlinear/softplus.h"
#include "cora/nn/layer/nonlinear/square.h"
#include "cora/nn/layer/nonlinear/tanh.h"
#include "cora/nn/layer/other/composite.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/nn_results.h"
#include "cora/nn/neural_network/reduced_network.h"
#include "cora/specification/specification.h"
#ifdef CORACPP_TORCH // NOLINT(backend): the umbrella header includes the torch backend
#include "cora/global/backend/torch.h"
#endif
// IWYU pragma: end_exports

// ---------------------------------------  END OF CODE  ---------------------------------------- //
