import socialjax


def make_env(env_kwargs: dict, **overrides):
    return socialjax.make("coin_game", **{**env_kwargs, **overrides})


def split_pickups(info, reward, num_agents):
    """Own-colour and wrong-colour coin pickups this step, per env.

    Reward and eat_own_coins are both scaled by num_agents in the env. Net reward per
    step is own - wrong (+1 per pickup, -2 to the victim of a wrong-colour pickup, so
    each wrong pickup nets -1 overall), hence wrong = own - net.
    """
    own = info["eat_own_coins"].sum(-1) / num_agents
    net = reward.sum(-1) / num_agents
    return own, own - net
