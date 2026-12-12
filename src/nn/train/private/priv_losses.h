// priv_losses - the constructors of the losses of the methods, one per file
//
// Syntax:
//           std::unique_ptr<Loss> loss = priv_set_loss(SetOptions{});
//
// See also: cora/nn/train/loss.h, loss.cpp
//
// References: none (the plumbing of training, see cora/nn/train/train.h for the papers)

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: nn/@neuralNetwork/train.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/train/loss.h"
#include "cora/nn/train/options/gowal_options.h"
#include "cora/nn/train/options/madry_options.h"
#include "cora/nn/train/options/point_options.h"
#include "cora/nn/train/options/sabr_options.h"
#include "cora/nn/train/options/set_options.h"
#include "cora/nn/train/options/trades_options.h"

#include <memory>

namespace cora::nn {

std::unique_ptr<Loss> priv_point_loss(const PointOptions &options);
std::unique_ptr<Loss> priv_set_loss(const SetOptions &options);
std::unique_ptr<Loss> priv_madry_loss(const MadryOptions &options);
std::unique_ptr<Loss> priv_gowal_loss(const GowalOptions &options);
std::unique_ptr<Loss> priv_trades_loss(const TradesOptions &options);
std::unique_ptr<Loss> priv_sabr_loss(const SabrOptions &options);

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
