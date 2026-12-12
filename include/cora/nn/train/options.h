// options - every options struct of the training of a neural network
//
// This header only includes the header of each options struct (nn/train/options/<name>.h) and is
// for users who want them all; the library and the headers of the training include what they use.
// A method of training has options of its own (PointOptions, SetOptions, MadryOptions,
// GowalOptions, TradesOptions, SabrOptions, held in the variant MethodOptions), next to the
// optimizer's and the trainer's.
//
// Syntax:
//           SetOptions set{.tau = 0.1};
//           TrainOptions train;
//           MethodOptions m = method_of("set");
//
// See also: cora/nn/train/loss.h, cora/nn/train/train.h, docs/nn_training.md
//
// References: none (the headers of the options cite theirs)

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   11-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA keeps the options of all methods in one struct, here one header each

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

// IWYU pragma: begin_exports
#include "cora/nn/train/options/gowal_options.h"
#include "cora/nn/train/options/madry_options.h"
#include "cora/nn/train/options/method_options.h"
#include "cora/nn/train/options/objective.h"
#include "cora/nn/train/options/optimizer_options.h"
#include "cora/nn/train/options/perturbation.h"
#include "cora/nn/train/options/pgd.h"
#include "cora/nn/train/options/point_options.h"
#include "cora/nn/train/options/sabr_options.h"
#include "cora/nn/train/options/set_options.h"
#include "cora/nn/train/options/trades_options.h"
#include "cora/nn/train/options/train_options.h"
// IWYU pragma: end_exports

// ---------------------------------------  END OF CODE  ---------------------------------------- //
