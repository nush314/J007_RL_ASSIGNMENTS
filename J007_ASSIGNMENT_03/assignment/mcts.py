from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple
from gridworld import MDP, State, Action, sample_next_state_and_reward
@dataclass
class MCTSConfig:
    gamma: float = 0.95
    c_uct: float = 1.4
    rollouts: int = 200
    max_depth: int = 200
class Node:
    def __init__(self, state: State, parent: Optional[Tuple["Node", Action]] = None) -> None:
        self.state = state
        self.parent = parent
        self.children: Dict[Action, Node] = {}
        self.visits = 0
        self.value_sum = 0.0
    @property
    def q(self) -> float:
        return 0.0 if self.visits == 0 else self.value_sum / float(self.visits)
class MCTS:
    def __init__(self, mdp: MDP, cfg: MCTSConfig, rng=None, heuristic=None) -> None:
        self.mdp = mdp
        self.cfg = cfg
        self.rng = rng
        self.heuristic = heuristic
        if self.rng is None:
            import random
            self.rng = random.Random(0)
    def search(self, root_state: State) -> Action:
        root = Node(root_state)
        for _ in range(self.cfg.rollouts):
            # YOUR CODE HERE: one MCTS iteration (selection, expansion, rollout, backprop)
            node = root
            path = []
            
            # Selection
            while not self.mdp.is_terminal(node.state):
                actions = list(self.mdp.actions(node.state))
                if not actions:
                    break
                untried = [a for a in actions if a not in node.children]
                if untried:
                    # Expansion
                    action = self.rng.choice(untried)
                    next_state, reward = sample_next_state_and_reward(self.mdp, node.state, action, self.rng)
                    child = Node(next_state, parent=(node, action))
                    node.children[action] = child
                    path.append((node, action, child))
                    node = child
                    break
                else:
                    # Select best child using UCT
                    best_action = None
                    best_score = float('-inf')
                    for action in actions:
                        child = node.children[action]
                        if child.visits == 0:
                            score = float('inf')
                        else:
                            score = child.q + self.cfg.c_uct * math.sqrt(math.log(node.visits) / (1.0 + child.visits))
                        if score > best_score:
                            best_score = score
                            best_action = action
                    path.append((node, best_action, node.children[best_action]))
                    node = node.children[best_action]
            
            # Rollout
            state = node.state
            rollout_return = 0.0
            discount = 1.0
            depth = 0
            while not self.mdp.is_terminal(state) and depth < self.cfg.max_depth:
                actions = list(self.mdp.actions(state))
                if not actions:
                    break
                action = self.rng.choice(actions)
                state, reward = sample_next_state_and_reward(self.mdp, state, action, self.rng)
                rollout_return += discount * reward
                discount *= self.cfg.gamma
                depth += 1
            
            # Backpropagation
            G = rollout_return
            for i in range(len(path) - 1, -1, -1):
                parent_node, action, child_node = path[i]
                reward = 0.0
                for t in self.mdp.transitions(parent_node.state, action):
                    if t.next_state == child_node.state:
                        reward = t.reward
                        break
                G = reward + self.cfg.gamma * G
                child_node.visits += 1
                child_node.value_sum += G
            root.visits += 1
        # choose action with most visits
        best_a = None
        best_v = -1
        for a, ch in root.children.items():
            if ch.visits > best_v:
                best_v = ch.visits
                best_a = a
        if best_a is None:
            actions = list(self.mdp.actions(root_state))
            if not actions:
                raise RuntimeError("MCTS on terminal state")
            best_a = actions[0]
        return best_a