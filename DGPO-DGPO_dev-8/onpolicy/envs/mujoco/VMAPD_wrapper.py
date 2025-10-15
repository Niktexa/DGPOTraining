import numpy as np
import copy
# import gym
# from gym import spaces
import gymnasium as gym
from gymnasium import spaces


class VMAPDWrapper(object):

    def __init__(self, env, max_z, fix_z):
        super().__init__()
        self.env = env
        self.max_z = max_z
        self.fix_z = fix_z
        self.cur_z = -1
        self.num_agents = 1
        self.z_space = [spaces.Discrete(self.max_z) for _ in range(self.num_agents)]
        self.z_obs_space = [copy.copy(self.env.observation_space[0])]
        self.z_local_obs_space = [copy.copy(self.env.observation_space[0])]


        # New code compatible with gymnasium 
        # Store original spaces
        self.observation_space = []
        self.share_observation_space = []

        # Create expanded observation spaces (can't modify shape in Gymnasium)
        orig_obs_space = self.env.observation_space[0]
        new_shape = (orig_obs_space.shape[0] + self.max_z,)

        # Make new Box with expanded shape
        from gymnasium.spaces import Box
        expanded_obs_space = Box(
            low=np.concatenate([orig_obs_space.low, np.full(self.max_z, -np.inf)]),
            high=np.concatenate([orig_obs_space.high, np.full(self.max_z, np.inf)]),
            dtype=orig_obs_space.dtype
        )

        self.observation_space.append(expanded_obs_space)
        self.share_observation_space.append(expanded_obs_space)
        self.action_space = self.env.action_space  



        # Old code not compatible with gymnasium (edits teh shape property directly, in gymnaisum shape property is read only)
        # self.observation_space = [copy.copy(self.env.observation_space[0])]
        # self.share_observation_space = [copy.copy(self.env.observation_space[0])]
        # self.action_space = self.env.action_space
        # for observation_space in self.observation_space:
        #     observation_space.shape = (observation_space.shape[0] + self.max_z,)
        # for observation_space in self.share_observation_space:
        #     observation_space.shape = (observation_space.shape[0] + self.max_z,)

    #original
    # def reset(self, fix_z=None):
    #     if fix_z is not None:
    #         self.cur_z = fix_z
    #     elif self.fix_z is not None:
    #         self.cur_z = self.fix_z
    #     else:
    #         self.cur_z = np.random.randint(self.max_z) 
    #     obs_n = self.env.reset()
    #     z_vec = np.eye(self.max_z)[self.cur_z]
    #     z_vec = np.expand_dims(z_vec, 0)
    #     z_vec = z_vec.repeat(self.num_agents, 0)
    #     obs_n = np.concatenate([z_vec, np.array(obs_n)], -1)
    #     return obs_n

    #new
    def reset(self, fix_z=None):
        if fix_z is not None:
            self.cur_z = fix_z
        elif self.fix_z is not None:
            self.cur_z = self.fix_z
        else:
            self.cur_z = np.random.randint(self.max_z)
        
        # Get result from env
        result = self.env.reset()
        
        # Handle list structure FIRST (from ToMultiAgent wrapper)
        if isinstance(result, list):
            result = result[0]
        
        # THEN handle Gymnasium tuple format
        if isinstance(result, tuple):
            obs_n, info = result
        else:
            obs_n = result
        
        # Now obs_n should be a plain numpy array
        z_vec = np.eye(self.max_z)[self.cur_z]
        z_vec = np.expand_dims(z_vec, 0)
        z_vec = z_vec.repeat(self.num_agents, 0)
        obs_n = np.concatenate([z_vec, obs_n.reshape(1, -1)], -1)
        return obs_n
    
    def step(self, actions):
        obs_n, reward_n, done_n, info_n = self.env.step(actions)
        z_vec = np.eye(self.max_z)[self.cur_z]
        z_vec = np.expand_dims(z_vec, 0)
        z_vec = z_vec.repeat(self.num_agents, 0)
        obs_n = np.concatenate([z_vec, np.array(obs_n)], -1)
        return obs_n, reward_n, done_n, info_n

    def seed(self, seed):
        # self.env.seed(seed)
        self.env.reset(seed=seed)

    def close(self):
        self.env.close()
        

    def render(self, mode='human'):
        img = self.env.render(mode)
        return img