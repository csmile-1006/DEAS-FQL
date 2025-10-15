import glob
import json
import os
import random
import time

import jax
import numpy as np
import tqdm
import wandb
from absl import app, flags
from ml_collections import config_flags

from agents import agents
from envs.env_utils import make_env_and_datasets
from utils.datasets import Dataset, ReplayBuffer
from utils.evaluation import evaluate, flatten
from utils.flax_utils import restore_agent, restore_bc_flow, save_agent
from utils.log_utils import CsvLogger, get_exp_name, get_flag_dict, get_wandb_video, setup_wandb
from utils.smdp import smdp_return_range

FLAGS = flags.FLAGS

flags.DEFINE_string('run_group', 'Debug', 'Run group.')
flags.DEFINE_integer('seed', 0, 'Random seed.')
flags.DEFINE_string('env_name', 'cube-double-play-singletask-v0', 'Environment (dataset) name.')
flags.DEFINE_string('dataset_dir', None, 'Dataset directory.')
flags.DEFINE_integer('dataset_replace_interval', 1000, 'Dataset replace interval.')
flags.DEFINE_integer('num_datasets', None, 'Number of datasets to use.')
flags.DEFINE_string('save_dir', 'exp/', 'Save directory.')
flags.DEFINE_string('restore_path', None, 'Restore path.')
flags.DEFINE_integer('restore_epoch', None, 'Restore epoch.')
flags.DEFINE_string('restore_bc_flow_path', None, 'Restore BC flow path.')
flags.DEFINE_integer('restore_bc_flow_epoch', None, 'Restore BC flow epoch.')

flags.DEFINE_integer('offline_steps', 1000000, 'Number of offline steps.')
flags.DEFINE_integer('online_steps', 0, 'Number of online steps.')
flags.DEFINE_integer('buffer_size', 2000000, 'Replay buffer size.')
flags.DEFINE_integer('log_interval', 5000, 'Logging interval.')
flags.DEFINE_integer('eval_interval', 100000, 'Evaluation interval.')
flags.DEFINE_integer('save_interval', 10000000, 'Saving interval.')

flags.DEFINE_integer('eval_episodes', 50, 'Number of evaluation episodes.')
flags.DEFINE_integer('video_episodes', 0, 'Number of video episodes for each task.')
flags.DEFINE_integer('video_frame_skip', 3, 'Frame skip for videos.')

flags.DEFINE_integer('balanced_sampling', 0, 'Whether to use balanced sampling for online fine-tuning.')

flags.DEFINE_integer('action_sequence', 1, 'Length of action sequence.')
flags.DEFINE_integer(
    'n_action_steps', 1, 'Number of action steps to execute in online interaction. This is only used for online RL.'
)
flags.DEFINE_boolean('normalize_rewards', False, 'Whether to normalize rewards.')
flags.DEFINE_boolean(
    'additional_normalize_rewards', False, 'Whether to additionally normalize rewards according to action sequence.'
)
flags.DEFINE_float('additional_normalize_rewards_scale', 1.0, 'Scale for additional normalization of rewards.')
flags.DEFINE_string('support_type', 'universal', 'Whether to use data-based or smdp-based support for value function.')
flags.DEFINE_float('data_margin', 0.1, 'Margin for data-based support for value function.')

flags.DEFINE_float('discount', 1.0, 'Discount factor.')
flags.DEFINE_integer('nstep', 1, 'Number of steps for n-step return.')
flags.DEFINE_string('project_name', 'fql', 'Project name.')

config_flags.DEFINE_config_file('agent', 'agents/fql.py', lock_config=False)


def main(_):
    # Set up logger.
    exp_name = get_exp_name(FLAGS.seed, use_timestep=True)
    setup_wandb(project=FLAGS.project_name, group=FLAGS.run_group, name=exp_name)

    FLAGS.save_dir = os.path.join(FLAGS.save_dir, FLAGS.env_name, FLAGS.run_group, exp_name)
    os.makedirs(FLAGS.save_dir, exist_ok=True)
    flag_dict = get_flag_dict()
    with open(os.path.join(FLAGS.save_dir, 'flags.json'), 'w') as f:
        json.dump(flag_dict, f)

    # Make environment and datasets.
    config = FLAGS.agent
    if FLAGS.dataset_dir is None:
        datasets = [None]
    else:
        # Dataset directory.
        FLAGS.dataset_dir = os.path.abspath(os.path.expanduser(FLAGS.dataset_dir))
        datasets = [file for file in sorted(glob.glob(f'{FLAGS.dataset_dir}/*.npz')) if '-val.npz' not in file]
    if FLAGS.num_datasets is not None:
        datasets = datasets[: FLAGS.num_datasets]
    dataset_idx = 0
    env, _train_dataset, _val_dataset = make_env_and_datasets(FLAGS.env_name, dataset_path=datasets[dataset_idx])
    if FLAGS.video_episodes > 0:
        assert 'singletask' in FLAGS.env_name, 'Rendering is currently only supported for OGBench environments.'
    if FLAGS.online_steps > 0:
        assert 'visual' not in FLAGS.env_name, 'Online fine-tuning is currently not supported for visual environments.'

    # Initialize agent.
    random.seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)

    # Set up datasets.
    def _define_dataloaders(train_dataset, val_dataset):
        train_dataset = Dataset.create(**train_dataset)
        val_dataset = Dataset.create(**val_dataset)
        if FLAGS.balanced_sampling:
            # Create a separate replay buffer so that we can sample from both the training dataset and the replay buffer.
            example_transition = {k: v[0] for k, v in train_dataset.items()}
            replay_buffer = ReplayBuffer.create(example_transition, size=FLAGS.buffer_size)
        else:
            # Use the training dataset as the replay buffer.
            train_dataset = ReplayBuffer.create_from_initial_dataset(
                dict(train_dataset), size=max(FLAGS.buffer_size, train_dataset.size + 1)
            )
            replay_buffer = train_dataset
        for dataset in [train_dataset, val_dataset, replay_buffer]:
            if dataset is not None:
                dataset.actor_action_sequence = (
                    config['actor_action_sequence'] if 'split' in config['agent_name'] else FLAGS.action_sequence
                )
                dataset.critic_action_sequence = (
                    config['critic_action_sequence'] if 'split' in config['agent_name'] else FLAGS.action_sequence
                )
                dataset.nstep = FLAGS.nstep
                dataset.discount = FLAGS.discount
                dataset.discount2 = config['discount']
                dataset.normalize_rewards = FLAGS.normalize_rewards
                dataset.additional_normalize_rewards = FLAGS.additional_normalize_rewards
                dataset.additional_normalize_rewards_scale = FLAGS.additional_normalize_rewards_scale
                if config['agent_name'] == 'rebrac' or config['agent_name'] == 'sarsa_fql':
                    dataset.return_next_actions = True

        return train_dataset, val_dataset, replay_buffer

    train_dataset, val_dataset, replay_buffer = _define_dataloaders(_train_dataset, _val_dataset)

    if any(x in config['agent_name'] for x in ['deas']):
        support_type = FLAGS.support_type
        r_min, r_max = train_dataset.min_rewards, train_dataset.max_rewards
        L = FLAGS.action_sequence
        H = 1000  # Fixed episode length in ogbench envs
        gamma1 = FLAGS.discount
        gamma2 = config['discount']

        if support_type == 'data_centric':
            print('Using data-centric support for value function')
            stats = train_dataset.stats
            delta = FLAGS.data_margin * stats['delta']
            config['v_min'] = stats['p1'] - delta
            config['v_max'] = stats['p99'] + delta

        elif support_type == 'universal':
            print('Using universal support for value function')
            v_min, v_max = smdp_return_range(r_min, r_max, L, H, gamma1, gamma2)
            config['v_min'] = v_min
            config['v_max'] = v_max

        elif support_type == 'custom':
            assert config['v_min'] is not None and config['v_max'] is not None, 'v_min and v_max must be set'

        else:
            raise ValueError('Invalid support type. Please check the support type to be one of: data, smdp, or custom.')

        print(f'v_min: {config["v_min"]}, v_max: {config["v_max"]}')

    # Create agent.
    example_batch = train_dataset.sample(1)

    agent_class = agents[config['agent_name']]
    agent = agent_class.create(
        FLAGS.seed,
        example_batch['observations'],
        example_batch['actions'],
        config,
    )
    # Restore agent.
    if FLAGS.restore_path is not None:
        agent = restore_agent(agent, FLAGS.restore_path, FLAGS.restore_epoch)
    if FLAGS.restore_bc_flow_epoch is not None:
        agent = restore_bc_flow(agent, FLAGS.restore_bc_flow_path, FLAGS.restore_bc_flow_epoch)

    # Train agent.
    train_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'train.csv'))
    eval_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'eval.csv'))
    first_time = time.time()
    last_time = time.time()

    step = 0
    done = True
    expl_metrics = dict()
    online_rng = jax.random.PRNGKey(FLAGS.seed)
    for i in tqdm.tqdm(
        range(1, FLAGS.offline_steps + FLAGS.online_steps + 1),
        smoothing=0.1,
        dynamic_ncols=True,
    ):
        if i <= FLAGS.offline_steps:
            batch = train_dataset.sample(config['batch_size'])
            agent, update_info = agent.update(batch)
        else:
            # Online fine-tuning.
            online_rng, key = jax.random.split(online_rng)

            if done:
                step = 0
                ob, _ = env.reset()
                if FLAGS.balanced_sampling:
                    replay_buffer.compute_terminal_and_initial_locations()
                else:
                    train_dataset.compute_terminal_and_initial_locations()

            if step % FLAGS.n_action_steps == 0:
                action = agent.sample_actions(observations=ob, temperature=1, seed=key)
                action = np.array(action)
                action = action.copy()

            sub_action = action[step % FLAGS.n_action_steps]
            next_ob, reward, terminated, truncated, info = env.step(sub_action)
            done = terminated or truncated

            if 'antmaze' in FLAGS.env_name and (
                'diverse' in FLAGS.env_name or 'play' in FLAGS.env_name or 'umaze' in FLAGS.env_name
            ):
                # Adjust reward for D4RL antmaze.
                reward = reward - 1.0

            replay_buffer.add_transition(
                dict(
                    observations=ob,
                    actions=sub_action,
                    rewards=reward,
                    terminals=float(done),
                    masks=1.0 - terminated,
                    next_observations=next_ob,
                )
            )
            ob = next_ob

            if done:
                expl_metrics = {f'exploration/{k}': np.mean(v) for k, v in flatten(info).items()}

            step += 1

            # Update agent.
            if FLAGS.balanced_sampling:
                # Half-and-half sampling from the training dataset and the replay buffer.
                dataset_batch = train_dataset.sample(config['batch_size'] // 2)
                replay_batch = replay_buffer.sample(config['batch_size'] // 2)
                batch = {k: np.concatenate([dataset_batch[k], replay_batch[k]], axis=0) for k in dataset_batch}
            else:
                batch = train_dataset.sample(config['batch_size'])

            if config['agent_name'] == 'rebrac':
                agent, update_info = agent.update(batch, full_update=(i % config['actor_freq'] == 0))
            else:
                agent, update_info = agent.update(batch)

        # Log metrics.
        # Log metrics at the first step and every log_interval steps.
        if i == 1 or i % FLAGS.log_interval == 0:
            train_metrics = {f'training/{k}': v for k, v in update_info.items()}
            if val_dataset is not None:
                current_status = None
                if i <= FLAGS.offline_steps:
                    current_status = 'offline'
                else:
                    current_status = 'online'
                train_metrics['training/current_status'] = current_status
                val_batch = val_dataset.sample(config['batch_size'])
                if current_status == 'offline':
                    if 'popart' in config['agent_name']:
                        _, (_, val_info) = agent.total_loss(val_batch, grad_params=None)
                    else:
                        _, val_info = agent.total_loss(val_batch, grad_params=None)
                    train_metrics.update({f'validation/{k}': v for k, v in val_info.items()})
            train_metrics['time/epoch_time'] = (time.time() - last_time) / FLAGS.log_interval
            train_metrics['time/total_time'] = time.time() - first_time
            train_metrics.update(expl_metrics)
            last_time = time.time()
            wandb.log(train_metrics, step=i)
            train_logger.log(train_metrics, step=i)

        # Evaluate agent.
        if FLAGS.eval_interval != 0 and (i == 1 or i % FLAGS.eval_interval == 0):
            # Generate a sequence of power-of-2 action steps up to the maximum sequence length
            if 'split' in config['agent_name']:
                n_action_steps = set([config['critic_action_sequence'], config['actor_action_sequence']])
            else:
                max_action_sequence = FLAGS.action_sequence
                n_action_steps = [max_action_sequence]
            # power_steps = [1 << i for i in range(max_action_sequence.bit_length())]
            # n_action_steps.extend([step for step in power_steps if step <= max_action_sequence])

            # Evaluate each action step sequence length
            for n_a in n_action_steps:
                renders = []
                eval_metrics = {}
                eval_info, trajs, cur_renders = evaluate(
                    agent=agent,
                    env=env,
                    config=config,
                    n_action_steps=n_a,
                    num_eval_episodes=FLAGS.eval_episodes,
                    num_video_episodes=FLAGS.video_episodes,
                    video_frame_skip=FLAGS.video_frame_skip,
                )
                renders.extend(cur_renders)
                for k, v in eval_info.items():
                    eval_metrics[f'evaluation/as{n_a}/{k}'] = v

                if FLAGS.video_episodes > 0:
                    video = get_wandb_video(renders=renders)
                    eval_metrics[f'video/as{n_a}'] = video

                wandb.log(eval_metrics, step=i)
                eval_logger.log(eval_metrics, step=i)

        # Save agent.
        if i % FLAGS.save_interval == 0:
            save_agent(agent, FLAGS.save_dir, i)

        if FLAGS.dataset_replace_interval != 0 and i % FLAGS.dataset_replace_interval == 0 and len(datasets) > 1:
            dataset_idx = (dataset_idx + 1) % len(datasets)
            _train_dataset, _val_dataset = make_env_and_datasets(
                FLAGS.env_name, dataset_path=datasets[dataset_idx], dataset_only=True, cur_env=env
            )
            train_dataset, val_dataset, replay_buffer = _define_dataloaders(_train_dataset, _val_dataset)

    train_logger.close()
    eval_logger.close()


if __name__ == '__main__':
    app.run(main)
