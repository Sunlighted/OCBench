"""Evaluate a flat BC prior (bc, fbc or csfbc) with full-chunk execution, optionally with scaled flow noise.

`--noise_scale=0` integrates the flow from zero noise (a deterministic, mode-like policy); 1 is ordinary sampling.
`--exec_len` executes only the first steps of each chunk before replanning (receding horizon).
`--train_inits` resets with seeds 0..N-1 (the demonstrations' initial states) instead of random seeds.
"""

import json
import os

import numpy as np
from absl import app, flags

from hier_common import cpu_env_name

FLAGS = flags.FLAGS
flags.DEFINE_string('prior_dir', '', 'Prior directory.')
flags.DEFINE_integer('prior_step', 200000, 'Prior checkpoint step.')
flags.DEFINE_string('env_name', 'block-single-task1-v0', 'Environment name.')
flags.DEFINE_float('noise_scale', 1.0, 'Scale of the flow noise (flow priors).')
flags.DEFINE_bool('train_inits', False, 'Reset with seeds 0..N-1 instead of random seeds.')
flags.DEFINE_integer('num_episodes', 500, 'Episodes.')
flags.DEFINE_integer('num_envs', 50, 'Environments stepped in lockstep.')
flags.DEFINE_integer('seed', 0, 'Random seed.')
flags.DEFINE_integer('max_episode_steps', 0, 'Episode time limit (0: the environment default).')
flags.DEFINE_integer('exec_len', 0, 'Steps executed per chunk before replanning (0: the whole chunk).')


def main(_):
    import gymnasium
    import jax
    import jax.numpy as jnp
    import ocbench  # noqa: F401

    from agents import agents
    from envs.env_utils import ActionNormalizer, wrap_env
    from utils.flax_utils import restore_agent

    np.random.seed(FLAGS.seed)
    with open(os.path.join(FLAGS.prior_dir, 'flags.json')) as f:
        prior_flags = json.load(f)
    config = dict(prior_flags['agent'])
    for key in ('actor_hidden_dims', 'betas'):
        if key in config:
            config[key] = tuple(config[key])
    chunk_len = prior_flags['action_chunk_length']
    env_name = cpu_env_name(FLAGS.env_name)
    norm = np.load(os.path.join(FLAGS.prior_dir, 'action_normalizer.npz'))
    normalizer = ActionNormalizer(norm['q_low'], norm['q_high'], float(norm['clip']), norm['gripper_dims'])
    make_kwargs = dict(max_episode_steps=FLAGS.max_episode_steps) if FLAGS.max_episode_steps else {}
    envs = [wrap_env(gymnasium.make(env_name, **make_kwargs), action_normalizer=normalizer) for _ in range(FLAGS.num_envs)]
    ob_dim, action_dim = envs[0].observation_space.shape[-1], envs[0].action_space.shape[-1]
    name = config['agent_name']
    prior = agents[name].create(0, np.zeros((1, ob_dim), np.float32), np.zeros((1, chunk_len * action_dim), np.float32), config)
    prior = restore_agent(prior, FLAGS.prior_dir, FLAGS.prior_step)
    low, high = np.tile(normalizer.action_low, chunk_len), np.tile(normalizer.action_high, chunk_len)

    @jax.jit
    def act(obs, key):
        if name == 'bc':
            return prior.sample_actions(obs, seed=key)
        noise = FLAGS.noise_scale * jax.random.normal(key, (obs.shape[0], chunk_len * action_dim))
        if name == 'csfbc':
            return prior.decode(obs, noise, jnp.zeros_like(obs), jnp.zeros(obs.shape[0]))
        return prior.compute_flow_actions(obs, noise)

    key = jax.random.PRNGKey(FLAGS.seed)
    # Pick attempts = rising edges of the gripper command (normalized gripper action above 0.5, as for the demos) per episode.
    successes, seed, attempts, lengths, grasps = [], 0, [], [], []
    while len(successes) < FLAGS.num_episodes:
        obs = []
        for env in envs:
            s = seed if FLAGS.train_inits else int(np.random.randint(0, 2**31))
            seed += 1
            obs.append(env.reset(seed=s)[0])
        obs = np.stack(obs).astype(np.float32)
        done = np.zeros(len(envs), bool)
        succ = np.zeros(len(envs), bool)
        closed = np.zeros(len(envs), bool)
        n_att = np.zeros(len(envs), int)
        # Contact onsets after >= 3 contact-free steps (the GSBR `grasps` metric).
        gap = np.full(len(envs), 99)
        n_grasp = np.zeros(len(envs), int)
        steps = np.zeros(len(envs), int)
        while not done.all():
            key, sub = jax.random.split(key)
            chunks = np.clip(np.asarray(act(obs, sub)), low, high).reshape(len(envs), chunk_len, action_dim)
            for i, env in enumerate(envs):
                if done[i]:
                    continue
                for a in chunks[i][: FLAGS.exec_len or chunk_len]:
                    now = a[-1] > 0.5
                    n_att[i] += int(now and not closed[i])
                    closed[i] = now
                    steps[i] += 1
                    ob, _, terminated, truncated, info = env.step(a)
                    contact = float(np.asarray(env.unwrapped.compute_ob_info()['proprio/gripper_contact'])[0]) > 0.5
                    n_grasp[i] += int(contact and gap[i] >= 3)
                    gap[i] = 0 if contact else gap[i] + 1
                    if terminated or truncated:
                        done[i], succ[i] = True, bool(info.get('success', False))
                        break
                obs[i] = ob
        successes += succ.tolist()
        attempts += n_att.tolist()
        grasps += n_grasp.tolist()
        lengths += steps.tolist()
    s = np.array(successes[: FLAGS.num_episodes], float)
    att = np.array(attempts[: FLAGS.num_episodes])
    ln = np.array(lengths[: FLAGS.num_episodes])
    ok = s > 0
    att_hist = {str(k): round(float((att[ok] == k).mean()), 3) for k in range(1, 5)}
    att_hist['5+'] = round(float((att[ok] >= 5).mean()), 3)
    gr = np.array(grasps[: FLAGS.num_episodes])
    gr_hist = {str(k): round(float((gr[ok] == k).mean()), 3) for k in range(0, 5)}
    gr_hist['5+'] = round(float((gr[ok] >= 5).mean()), 3)
    print(json.dumps(dict(prior=os.path.basename(FLAGS.prior_dir.rstrip('/')), noise_scale=FLAGS.noise_scale,
                          exec_len=FLAGS.exec_len,
                          train_inits=FLAGS.train_inits, success=s.mean(), se=s.std() / np.sqrt(len(s)),
                          success_len_median=float(np.median(ln[ok])) if ok.any() else None,
                          attempts_success=att_hist, attempts_mean_success=float(att[ok].mean()) if ok.any() else None,
                          attempts_mean_failure=float(att[~ok].mean()) if (~ok).any() else None,
                          grasps_success=gr_hist, grasps_mean_success=float(gr[ok].mean()) if ok.any() else None,
                          grasps_median_success=float(np.median(gr[ok])) if ok.any() else None,
                          grasps_mean_failure=float(gr[~ok].mean()) if (~ok).any() else None,
                          corr_grasps_length=float(np.corrcoef(gr[ok], ln[ok])[0, 1]) if ok.sum() > 2 else None,
                          corr_attempts_length=float(np.corrcoef(att[ok], ln[ok])[0, 1]) if ok.sum() > 2 else None)), flush=True)


if __name__ == '__main__':
    app.run(main)
