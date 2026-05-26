import copy

import numpy as np


class MazeEnv:
    """
    7x7 randomly generated maze.

    A new maze is produced on every reset() using depth-first search (recursive
    backtracking), which guarantees the goal is always reachable from the agent's
    start position.

    Generation outline:
      1. Start with a fully-walled 7x7 grid.
      2. Treat odd-coordinate interior cells as nodes; carve passages between
         them by removing the wall at the midpoint.
      3. DFS visits every node exactly once, so the result is a perfect maze
         (fully connected, no loops).
      4. Agent start and goal are placed on two distinct passable cells chosen
         uniformly at random from the full set of carved cells and passages.

    Cell types (one-hot channels):
        0: empty  (passable, no occupant)
        1: wall   (impassable)
        2: agent
        3: goal

    Actions: 0=up, 1=down, 2=left, 3=right
    """

    EMPTY = 0
    WALL = 1
    AGENT = 2
    GOAL = 3
    NUM_CELL_TYPES = 4
    NUM_ACTIONS = 4

    DELTAS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right

    def __init__(self, size: int = 7, seed: int | None = None):
        assert size >= 5 and size % 2 == 1, "size must be odd and >= 5"
        self.size = size
        self.rng = np.random.default_rng(seed)

        # Populated by reset()
        self.base_grid: np.ndarray
        self.start_pos: tuple[int, int]
        self.goal_pos: tuple[int, int]
        self.agent_pos: tuple[int, int]

        self.reset()

    # ── Public interface ──────────────────────────────────────────────────────

    def reset(self) -> np.ndarray:
        """Generate a new maze and return the initial observation."""
        self._generate_maze()
        self.agent_pos = self.start_pos
        return self._get_obs()

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        dr, dc = self.DELTAS[action]
        r, c = self.agent_pos
        nr, nc = r + dr, c + dc

        if self.base_grid[nr, nc] == self.EMPTY:
            self.agent_pos = (nr, nc)

        done = self.agent_pos == self.goal_pos
        reward = 1.0 if done else 0.0
        return self._get_obs(), reward, done

    def clone(self) -> "MazeEnv":
        """Return a deep copy that shares no mutable state with this env."""
        return copy.deepcopy(self)

    def render(self) -> None:
        symbols = {self.EMPTY: ".", self.WALL: "W", self.AGENT: "A", self.GOAL: "G"}
        grid = np.argmax(self._get_obs(), axis=0)
        for row in grid:
            print(" ".join(symbols[int(v)] for v in row))
        print()

    # ── Internal ──────────────────────────────────────────────────────────────

    def _generate_maze(self) -> None:
        """DFS maze generation. Populates base_grid, start_pos, goal_pos."""
        H = W = self.size
        grid = np.ones((H, W), dtype=np.int32)  # start fully walled

        # Nodes sit at odd interior coordinates
        nodes = [(r, c) for r in range(1, H - 1, 2) for c in range(1, W - 1, 2)]

        # DFS from a random starting node
        start_idx = int(self.rng.integers(len(nodes)))
        sr, sc = nodes[start_idx]
        visited = {(sr, sc)}
        stack = [(sr, sc)]
        grid[sr, sc] = self.EMPTY

        while stack:
            r, c = stack[-1]
            neighbors = []
            for dr, dc in [(-2, 0), (2, 0), (0, -2), (0, 2)]:
                nr, nc = r + dr, c + dc
                if 1 <= nr < H - 1 and 1 <= nc < W - 1 and (nr, nc) not in visited:
                    neighbors.append((nr, nc))

            if neighbors:
                nr, nc = neighbors[int(self.rng.integers(len(neighbors)))]
                # Carve the wall between current node and chosen neighbor
                grid[(r + nr) // 2, (c + nc) // 2] = self.EMPTY
                grid[nr, nc] = self.EMPTY
                visited.add((nr, nc))
                stack.append((nr, nc))
            else:
                stack.pop()

        self.base_grid = grid

        # Place agent start and goal on two distinct passable cells
        passable = [
            (r, c) for r in range(H) for c in range(W) if grid[r, c] == self.EMPTY
        ]
        idxs = self.rng.choice(len(passable), size=2, replace=False)
        self.start_pos = passable[int(idxs[0])]
        self.goal_pos = passable[int(idxs[1])]

    def _get_obs(self) -> np.ndarray:
        """Return (4, H, W) one-hot observation."""
        H, W = self.base_grid.shape
        obs = np.zeros((self.NUM_CELL_TYPES, H, W), dtype=np.float32)

        obs[self.WALL] = self.base_grid

        r, c = self.agent_pos
        gr, gc = self.goal_pos
        obs[self.AGENT, r, c] = 1.0
        obs[self.GOAL, gr, gc] = 1.0

        for i in range(H):
            for j in range(W):
                if (
                    self.base_grid[i, j] == self.EMPTY
                    and (i, j) != self.agent_pos
                    and (i, j) != self.goal_pos
                ):
                    obs[self.EMPTY, i, j] = 1.0

        return obs
