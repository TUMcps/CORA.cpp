// priv_loss - the loss of the options of a method
//
// Syntax:
//           std::unique_ptr<Loss> loss = make_loss(GowalOptions{});
//
// See also: cora/nn/train/loss.h
//
// References: none (the plumbing of training, see cora/nn/train/train.h for the papers)

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: nn/@neuralNetwork/train.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/train/loss.h"
#include "cora/nn/train/options/gowal_options.h"
#include "cora/nn/train/options/madry_options.h"
#include "cora/nn/train/options/method_options.h"
#include "cora/nn/train/options/point_options.h"
#include "cora/nn/train/options/set_options.h"
#include "cora/nn/train/options/trades_options.h"
#include "nn/train/private/priv_losses.h"

#include <memory>
#include <type_traits>
#include <variant>

namespace cora::nn {


// ===========================================  MAIN  =========================================== //

std::unique_ptr<Loss> make_loss(const MethodOptions &options) {
    // 1. the options checked
    validate(options);
    // 2. the loss of the method the options hold
    return std::visit(
        [](const auto &o) -> std::unique_ptr<Loss> {
            using T = std::decay_t<decltype(o)>;
            if constexpr (std::is_same_v<T, PointOptions>) {
                return priv_point_loss(o);
            } else if constexpr (std::is_same_v<T, SetOptions>) {
                return priv_set_loss(o);
            } else if constexpr (std::is_same_v<T, MadryOptions>) {
                return priv_madry_loss(o);
            } else if constexpr (std::is_same_v<T, GowalOptions>) {
                return priv_gowal_loss(o);
            } else if constexpr (std::is_same_v<T, TradesOptions>) {
                return priv_trades_loss(o);
            } else {
                return priv_sabr_loss(o);
            }
        },
        options);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
