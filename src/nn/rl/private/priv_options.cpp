// priv_options - the checks of the options of reinforcement learning
//
// See cora/nn/rl/options.h: CORA's validateRLoptions raises its errors for a value out of its
// range, and for a set-based critic with an actor that is not set-based.
//
// Syntax:
//           options.validate();
//
// See also: cora/nn/rl/options.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA checks its options in validateRLoptions, here the typed options validate

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/rl/options.h"

#include "cora/global/error.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The poly methods and error orders of a set propagation that the batch propagation has.
void aux_check_propagation(const SetPropagation &p, const char *who) {
    if (!(p.poly_method == "bounds" || p.poly_method == "singh"))
        CORA_FAIL(Error::wrong_field_value,
                  std::string(who) + ": poly_method is 'bounds' or 'singh'");
    if (!(p.approx_error_order == "sequential" || p.approx_error_order == "length"))
        CORA_FAIL(Error::wrong_field_value,
                  std::string(who) + ": approx_error_order is 'sequential' or 'length'");
}

} // namespace


// ===========================================  MAIN  =========================================== //

void AgentOptions::validate() const {
    if (!(gamma >= 0 && gamma <= 1 && tau >= 0 && tau <= 1))
        CORA_FAIL(Error::out_of_domain, "AgentOptions: gamma and tau lie in [0, 1]");
    if (!(batch_size >= 1 && buffer_size >= batch_size))
        CORA_FAIL(Error::out_of_domain, "AgentOptions: 1 <= batch_size <= buffer_size");
    if (!(noise.radius >= 0 && exploration.scale >= 0 && exploration.decay >= -1 &&
          exploration.decay <= 1))
        CORA_FAIL(Error::out_of_domain, "AgentOptions: noise.radius, exploration.scale >= 0 and "
                                        "exploration.decay in [-1, 1]");
    actor.optim.validate();
    critic.optim.validate();
    const auto *set_actor = std::get_if<SetActor>(&actor.method);
    const auto *set_critic = std::get_if<SetCritic>(&critic.method);
    // CORA: a set-based critic needs a set-based actor
    if (set_critic && !set_actor)
        CORA_FAIL(Error::wrong_field_value,
                  "AgentOptions: a set-based critic needs a set-based actor");
    if (set_actor) {
        if (!(set_actor->eta >= 0 && set_actor->omega >= 0 && set_actor->omega <= 1))
            CORA_FAIL(Error::out_of_domain, "SetActor: eta >= 0 and omega in [0, 1]");
        aux_check_propagation(set_actor->propagation, "SetActor");
        if (!(noise.radius > 0 || noise.generators.defined()))
            CORA_FAIL(Error::out_of_domain, "AgentOptions: set-based training needs a noise > 0");
    }
    // the critic's weight of the value set's size
    if (set_critic) {
        if (!(set_critic->eta >= 0))
            CORA_FAIL(Error::out_of_domain,
                      "SetCritic: the weight eta of the size of the value set is not negative");
        aux_check_propagation(set_critic->propagation, "SetCritic");
    }
    if (const auto *attack = std::get_if<AttackActor>(&actor.method))
        if (!(attack->samples >= 1 && attack->alpha > 0 && attack->beta > 0))
            CORA_FAIL(Error::out_of_domain, "AttackActor: samples >= 1, alpha > 0 and beta > 0");
}

// TD3's own options
void Td3Options::validate() const {
    AgentOptions::validate();
    if (!(target_noise >= 0 && target_clip >= 0 && policy_delay >= 1))
        CORA_FAIL(Error::out_of_domain,
                  "Td3Options: target_noise, target_clip >= 0 and policy_delay >= 1");
}

void RlTrainOptions::validate() const {
    if (!(episodes >= 1 && print_freq >= 1 && vis_rate >= 0 && early_stop >= 0))
        CORA_FAIL(Error::out_of_domain,
                  "RlTrainOptions: episodes >= 1, print_freq >= 1, vis_rate >= 0 "
                  "and early_stop >= 0");
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
