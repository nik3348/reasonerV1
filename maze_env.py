import numpy as np


class MazeEnv:
    """
    Simple 7x7 grid world maze.

    Layout:
        W W W W W W W
        W S . . . . W
        W W W . W . W
        W . . . W . W
        W . W W . . W
        W . . . . G W
        W W W W W W W

    Cell types (used as one-hot channels):
        0: empty   (passable, no occupant)
        1: wall    (impassable)
        2: agent
        3: goal

    Actions: 0=up, 1=down, 2=left, 3=right
    """

    EMPTY      = 0
    WALL       = 1
    AGENT      = 2
    GOAL       = 3
    NUM_CELL_TYPES = 4
    NUM_ACTIONS    = 4

    DELTAS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right

    def __init__(self):
        # 1 = wall, 0 = passable
        self.base_grid = np.array([
            [1, 1, 1, 1, 1, 1, 1],
            [1, 0, 0, 0, 0, 0, 1],
            [1, 1, 1, 0, 1, 0, 1],
            [1, 0, 0, 0, 1, 0, 1],
            [1, 0, 1, 1, 0, 0, 1],
            [1, 0, 0, 0, 0, 0, 1],
            [1, 1, 1, 1, 1, 1, 1],
        ], dtype=np.int32)

        self.start_pos = (1, 1)
        self.goal_pos  = (5, 5)
        self.agent_pos = self.start_pos

    def reset(self):
        self.agent_pos = self.start_pos
        return self._get_obs()

    def step(self, action):
        dr, dc = self.DELTAS[action]
        r, c   = self.agent_pos
        nr, nc = r + dr, c + dc

        if self.base_grid[nr, nc] == 0:   # not a wall
            self.agent_pos = (nr, nc)

        done   = (self.agent_pos == self.goal_pos)
        reward = 1.0 if done else 0.0
        return self._get_obs(), reward, done

    def _get_obs(self):
        """Return (4, H, W) one-hot observation."""
        H, W = self.base_grid.shape
        obs = np.zeros((self.NUM_CELL_TYPES, H, W), dtype=np.float32)

        obs[self.WALL]  = self.base_grid

        r, c = self.agent_pos
        obs[self.AGENT, r, c] = 1.0

        gr, gc = self.goal_pos
        obs[self.GOAL, gr, gc] = 1.0

        # Empty: passable cells with no occupant
        for i in range(H):
            for j in range(W):
                if (self.base_grid[i, j] == 0
                        and (i, j) != self.agent_pos
                        and (i, j) != self.goal_pos):
                    obs[self.EMPTY, i, j] = 1.0

        return obs

    def render(self):
        symbols = {self.EMPTY: '.', self.WALL: 'W', self.AGENT: 'A', self.GOAL: 'G'}
        grid = np.argmax(self._get_obs(), axis=0)
        for row in grid:
            print(' '.join(symbols[int(v)] for v in row))
        print()
