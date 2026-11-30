"""SB3 hooks for trajectory logging and post-update checkpoints."""
from collections import Counter

from stable_baselines3.common.callbacks import BaseCallback

from .metrics import daily_row, summarize_episode
from .ppo import save_checkpoint


class TrainingCallback(BaseCallback):
    def __init__(self, seed, checkpoint_dir, checkpoint_freq, daily_writer, episode_writer):
        super().__init__()
        self.seed = seed
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_freq = checkpoint_freq
        self.daily_writer = daily_writer
        self.episode_writer = episode_writer
        self.completed_episodes = 0
        self.completed_seasons = Counter()
        self.episode = []
        self.completed_cycles = 0
        self.pending_update = False
        self.last_logged_step = 0

    def _on_training_start(self):
        self.last_logged_step = self.num_timesteps

    def _on_step(self):
        info = self.locals['infos'][0]
        done = bool(self.locals['dones'][0])
        truncated = done and info['TimeLimit.truncated']
        after = info['terminal_observation'] if done else self.locals['new_obs'][0]
        raw = self.locals.get('actions')
        row = daily_row(
            self.num_timesteps, self.completed_episodes + 1,
            self.locals['obs_tensor'][0].cpu().numpy(), self.locals['clipped_actions'][0],
            after, info, done and not truncated, truncated,
            raw=None if raw is None else raw[0],
        )
        if self.daily_writer is not None:
            self.daily_writer.writerow(row)
        self.episode.append(row)
        if done:
            if self.episode_writer is not None:
                self.episode_writer.writerow(summarize_episode(self.episode, self.seed))
            self.completed_episodes += 1
            self.completed_seasons[row['season']] += 1
            self.episode.clear()
        return True

    def _on_rollout_end(self):
        self.pending_update = True

    def _on_rollout_start(self):
        self._record_update()

    def _on_training_end(self):
        self._record_update()

    def _record_update(self):
        # PPO optimizes after rollout_end and before the next rollout_start or
        # training_end. Its normal pre-update log dump is disabled by the caller.
        if not self.pending_update:
            return
        self.completed_cycles += 1
        self.model.dump_logs(self.completed_cycles)
        if self.num_timesteps // self.checkpoint_freq > self.last_logged_step // self.checkpoint_freq:
            save_checkpoint(self.model, self.checkpoint_dir)
        self.last_logged_step = self.num_timesteps
        self.pending_update = False

    @property
    def incomplete_episode(self):
        if not self.episode:
            return None
        first, last = self.episode[0], self.episode[-1]
        return {
            'episode_id': first['episode_id'], 'season': first['season'],
            'start_timestep': first['training_timestep'], 'end_timestep': last['training_timestep'],
            'episode_days': len(self.episode), 'status': 'incomplete_at_training_end',
        }
