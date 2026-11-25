# rewardopt: learning reward functions that resist goal misgeneralization (SocialJax / Coins)

Inner loop: parameter-shared PPO with MLP policies trained on the ORIGINAL Coins env, with
reward = `true_weight * env_reward + reward_net(local_obs, action)`.
Outer loop: antithetic evolution strategies (score-function estimator) on the reward net's
parameters. Fitness = cooperation (own-colour pickup fraction) of the trained agents on
fuzzed *train* variants, aggregated toward the worst cases (`outer.agg=cvar`). Held-out
variants are logged, never used in the update. Fuzzing is for evaluation only.

Setup (SocialJax is cloned outside the repo; adjust the path):

    source ~/.venv/bin/activate
    export PYTHONPATH=$HOME/third_party/SocialJax:$PWD

Run:

    python scripts/run_baseline.py [key=value ...]               # true reward only, all variants
    python scripts/run_outer.py --config configs/smoke.yaml      # ~1.5 min, mostly compilation
    python scripts/run_outer.py outer.iterations=50              # real run; tensorboard --logdir runs

Layout: `rewardopt/{config,networks,envs,inner,fuzz,evaluate,outer}.py`. New variant generators
plug in through `fuzz.REGISTRY` (a Variant is env_kwargs overrides + a State -> State mutator).
