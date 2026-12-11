// agent_options_validate - the checks of the options of an agent
//
// Raises Error::out_of_domain if gamma or tau is outside [0, 1], batch_size is below 1 or above
// buffer_size, the noise radius or the exploration scale is negative, the exploration decay is
// outside [-1, 1], a SetActor has a negative eta or an omega outside [0, 1], a SetCritic has a
// negative eta, a set-based actor has no noise (radius 0 and no generators), or an AttackActor has
// no samples or a nonpositive alpha or beta. Raises Error::wrong_field_value if a set-based critic
// has no set-based actor, or a set propagation has another poly_method than "bounds" or "singh" or
// another approx_error_order than "sequential" or "length". The optimizers of the actor and the
// critic are validated as well.
//
// Syntax:
//           agent_options_validate() - AgentOptions::validate, e.g.
//           options.validate();
//
// Inputs:
//           options - the AgentOptions
//
// Outputs:
//           -
//
// See also: td3_options_validate, cora/nn/rl/options.h
//
// References: none (the plumbing of reinforcement learning, see cora/nn/rl/options.h)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA checks its options in validateRLoptions, here the typed options validate

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //


#include "cora/global/error.h"
#include "cora/nn/rl/options/actor_options.h"
#include "cora/nn/rl/options/agent_options.h"
#include "cora/nn/rl/options/critic_options.h"
#include "cora/nn/rl/options/set_propagation.h"

#include <string>
#include <variant>

namespace cora::nn::rl {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The poly methods and error orders of a set propagation that the batch propagation has.
void aux_check_propagation(const SetPropagation &p, const char *who) {
    if (!(p.poly_method == "bounds" || p.poly_method == "singh")) {
        CORA_FAIL(Error::wrong_field_value,
                  std::string(who) + ": poly_method is 'bounds' or 'singh'");
    }
    if (!(p.approx_error_order == "sequential" || p.approx_error_order == "length")) {
        CORA_FAIL(Error::wrong_field_value,
                  std::string(who) + ": approx_error_order is 'sequential' or 'length'");
    }
}

/// Raises if the shared numbers are out of range: gamma and tau, the sizes, the noise, the
/// exploration.
void aux_check_numbers(const AgentOptions &o) {
    if (!(o.gamma >= 0 && o.gamma <= 1 && o.tau >= 0 && o.tau <= 1)) {
        CORA_FAIL(Error::out_of_domain, "AgentOptions: gamma and tau lie in [0, 1]");
    }
    if (!(o.batch_size >= 1 && o.buffer_size >= o.batch_size)) {
        CORA_FAIL(Error::out_of_domain, "AgentOptions: 1 <= batch_size <= buffer_size");
    }
    if (!(o.noise.radius >= 0 && o.exploration.scale >= 0 && o.exploration.decay >= -1 &&
          o.exploration.decay <= 1)) {
        CORA_FAIL(Error::out_of_domain, "AgentOptions: noise.radius, exploration.scale >= 0 and "
                                        "exploration.decay in [-1, 1]");
    }
}

/// Raises if the set-based actor, the set-based critic or the attack has wrong options.
void aux_check_methods(const AgentOptions &o) {
    const auto *set_actor = std::get_if<SetActor>(&o.actor.method);
    const auto *set_critic = std::get_if<SetCritic>(&o.critic.method);
    // a set-based critic needs a set-based actor
    if (set_critic && !set_actor) {
        CORA_FAIL(Error::wrong_field_value,
                  "AgentOptions: a set-based critic needs a set-based actor");
    }
    if (set_actor) {
        if (!(set_actor->eta >= 0 && set_actor->omega >= 0 && set_actor->omega <= 1)) {
            CORA_FAIL(Error::out_of_domain, "SetActor: eta >= 0 and omega in [0, 1]");
        }
        aux_check_propagation(set_actor->propagation, "SetActor");
        if (!(o.noise.radius > 0 || o.noise.generators.defined())) {
            CORA_FAIL(Error::out_of_domain, "AgentOptions: set-based training needs a noise > 0");
        }
    }
    // the critic's weight of the value set's size
    if (set_critic) {
        if (!(set_critic->eta >= 0)) {
            CORA_FAIL(Error::out_of_domain,
                      "SetCritic: the weight eta of the size of the value set is not negative");
        }
        aux_check_propagation(set_critic->propagation, "SetCritic");
    }
    if (const auto *attack = std::get_if<AttackActor>(&o.actor.method)) {
        if (!(attack->samples >= 1 && attack->alpha > 0 && attack->beta > 0)) {
            CORA_FAIL(Error::out_of_domain, "AttackActor: samples >= 1, alpha > 0 and beta > 0");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void AgentOptions::validate() const {
    // 1. the shared numbers
    aux_check_numbers(*this);
    // 2. the actor's optimizer
    actor.optim.validate();
    // 3. the critic's optimizer
    critic.optim.validate();
    // 4. the methods of the actor and the critic
    aux_check_methods(*this);
}

} // namespace cora::nn::rl

// ---------------------------------------  END OF CODE  ---------------------------------------- //
