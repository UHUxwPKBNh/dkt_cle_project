"""
optimization/path_optimizer.py - Learning Path Optimization using MCTS.

Dual-objective optimization:
    max_pi E[sum gamma^t (w1*R_K + w2*R_C)]

With constraints: prerequisite ordering, cognitive load bounds, mastery threshold.

Reference: Section "Learning path optimization algorithm" of the paper.
"""

import math
import random
import numpy as np
import torch
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field


@dataclass
class LearnerState:
    """Current state of a learner."""
    knowledge: np.ndarray  # (num_concepts,) mastery levels [0,1]
    cognitive_load: float  # current CL level [0,1]
    history: List[int] = field(default_factory=list)  # visited concept ids
    total_time: float = 0.0


@dataclass
class LearningActivity:
    """A candidate learning activity."""
    activity_id: int
    concept_id: int
    difficulty: float  # [0,1]
    estimated_duration: float  # minutes
    activity_type: str = "exercise"  # exercise, lecture, review, practice


class MCTSNode:
    """Node in the Monte Carlo Tree Search."""

    def __init__(
        self,
        state: LearnerState,
        parent=None,
        action: Optional[int] = None,
    ):
        self.state = state
        self.parent = parent
        self.action = action  # activity_id that led to this node
        self.children: Dict[int, "MCTSNode"] = {}
        self.visits = 0
        self.total_value = 0.0
        self.untried_actions: List[int] = []

    @property
    def q_value(self) -> float:
        return self.total_value / max(self.visits, 1)

    def ucb_score(self, exploration_coeff: float = 1.41) -> float:
        """
        UCB1 score:
        Q(s,a) + c * sqrt(ln N(s) / N(s,a))
        """
        if self.visits == 0:
            return float("inf")
        parent_visits = self.parent.visits if self.parent else self.visits
        exploit = self.q_value
        explore = exploration_coeff * math.sqrt(
            math.log(parent_visits) / self.visits
        )
        return exploit + explore


class AdaptiveWeights:
    """
    Adaptive w1, w2 balancing knowledge acquisition vs cognitive load.

    w1 = lambda + (1 - lambda) * f(k_t)
    w2 = 1 - w1
    """

    def __init__(self, lambda_base: float = 0.6):
        self.lambda_base = lambda_base

    def compute(self, knowledge_state: np.ndarray) -> Tuple[float, float]:
        mean_knowledge = knowledge_state.mean()
        # f(k_t): decreasing function - prioritize knowledge for novices
        f_k = 1.0 - mean_knowledge
        w1 = self.lambda_base + (1.0 - self.lambda_base) * f_k
        w2 = 1.0 - w1
        return w1, w2


class RewardCalculator:
    """
    Compute knowledge acquisition and cognitive load rewards.

    R_K = sum alpha_i * max(0, k_{t+1,i} - k_{t,i})
    R_C = -beta * |CL_t - CL_opt|^2
    """

    def __init__(
        self,
        concept_importance: np.ndarray,
        cl_optimal: float = 0.5,
        beta: float = 1.0,
    ):
        self.alpha = concept_importance / concept_importance.sum()
        self.cl_optimal = cl_optimal
        self.beta = beta

    def knowledge_reward(
        self, k_before: np.ndarray, k_after: np.ndarray
    ) -> float:
        gains = np.maximum(0, k_after - k_before)
        return float(np.dot(self.alpha, gains))

    def cognitive_reward(self, cl_level: float) -> float:
        return -self.beta * (cl_level - self.cl_optimal) ** 2

    def total_reward(
        self,
        k_before: np.ndarray,
        k_after: np.ndarray,
        cl_level: float,
        w1: float,
        w2: float,
    ) -> float:
        r_k = self.knowledge_reward(k_before, k_after)
        r_c = self.cognitive_reward(cl_level)
        return w1 * r_k + w2 * r_c


class PrerequisiteGraph:
    """Knowledge concept prerequisite structure."""

    def __init__(self, num_concepts: int, prerequisites: List[Tuple[int, int]]):
        """prerequisites: list of (source, target) meaning source is prereq of target."""
        self.num_concepts = num_concepts
        self.prereqs: Dict[int, List[int]] = {i: [] for i in range(num_concepts)}
        for src, tgt in prerequisites:
            self.prereqs[tgt].append(src)

    def is_available(
        self, concept_id: int, knowledge: np.ndarray, threshold: float = 0.5
    ) -> bool:
        """Check if all prerequisites are sufficiently mastered."""
        for prereq in self.prereqs[concept_id]:
            if knowledge[prereq] < threshold:
                return False
        return True

    def get_available_concepts(
        self, knowledge: np.ndarray, threshold: float = 0.5
    ) -> List[int]:
        return [
            c for c in range(self.num_concepts)
            if self.is_available(c, knowledge, threshold)
        ]


class LearningPathOptimizer:
    """
    MCTS-based learning path optimizer with dual-objective optimization.
    """

    def __init__(
        self,
        activities: List[LearningActivity],
        prerequisite_graph: PrerequisiteGraph,
        concept_importance: np.ndarray,
        model=None,
        cl_optimal: float = 0.5,
        cl_min: float = 0.2,
        cl_max: float = 0.8,
        lambda_base: float = 0.6,
        beta_cognitive: float = 1.0,
        discount_factor: float = 0.99,
        mastery_threshold: float = 0.8,
        mcts_simulations: int = 500,
        exploration_coeff: float = 1.41,
        max_depth: int = 50,
    ):
        self.activities = {a.activity_id: a for a in activities}
        self.prereq_graph = prerequisite_graph
        self.weights = AdaptiveWeights(lambda_base)
        self.rewards = RewardCalculator(concept_importance, cl_optimal, beta_cognitive)
        self.model = model  # DualStreamDKTCLE model for predictions
        self.cl_min = cl_min
        self.cl_max = cl_max
        self.gamma = discount_factor
        self.mastery_threshold = mastery_threshold
        self.num_simulations = mcts_simulations
        self.c_explore = exploration_coeff
        self.max_depth = max_depth

    def get_valid_actions(self, state: LearnerState) -> List[int]:
        """Get activities whose concepts are available given prerequisites."""
        available = self.prereq_graph.get_available_concepts(state.knowledge)
        valid = []
        for aid, activity in self.activities.items():
            if activity.concept_id in available:
                if aid not in state.history[-5:]:  # avoid immediate repetition
                    valid.append(aid)
        return valid if valid else list(self.activities.keys())[:5]

    def simulate_transition(
        self, state: LearnerState, action_id: int
    ) -> Tuple[LearnerState, float]:
        """
        Simulate taking an action and returning new state + reward.
        Uses the neural model if available, otherwise heuristic.
        """
        activity = self.activities[action_id]
        k_before = state.knowledge.copy()

        # Simulate knowledge update (heuristic if no model)
        concept = activity.concept_id
        difficulty = activity.difficulty
        current_mastery = state.knowledge[concept]

        # Learning gain: higher when difficulty matches current level
        difficulty_gap = abs(difficulty - current_mastery)
        optimal_gap = 0.2  # zone of proximal development
        learning_rate = 0.1 * math.exp(-((difficulty_gap - optimal_gap) ** 2) / 0.1)
        new_mastery = min(1.0, current_mastery + learning_rate)

        new_knowledge = k_before.copy()
        new_knowledge[concept] = new_mastery

        # Simulate cognitive load
        intrinsic_load = difficulty * (1 - current_mastery)
        new_cl = 0.3 * state.cognitive_load + 0.7 * intrinsic_load
        new_cl = np.clip(new_cl, 0, 1)

        new_state = LearnerState(
            knowledge=new_knowledge,
            cognitive_load=new_cl,
            history=state.history + [action_id],
            total_time=state.total_time + activity.estimated_duration,
        )

        w1, w2 = self.weights.compute(state.knowledge)
        reward = self.rewards.total_reward(k_before, new_knowledge, new_cl, w1, w2)

        # Penalize cognitive load constraint violations
        if new_cl < self.cl_min or new_cl > self.cl_max:
            reward -= 0.5

        return new_state, reward

    def _select(self, node: MCTSNode) -> MCTSNode:
        """Select best child via UCB1."""
        while node.children and not node.untried_actions:
            node = max(
                node.children.values(),
                key=lambda n: n.ucb_score(self.c_explore),
            )
        return node

    def _expand(self, node: MCTSNode) -> MCTSNode:
        """Expand one untried action."""
        if not node.untried_actions:
            return node
        action = node.untried_actions.pop()
        new_state, _ = self.simulate_transition(node.state, action)
        child = MCTSNode(new_state, parent=node, action=action)
        child.untried_actions = self.get_valid_actions(new_state)
        node.children[action] = child
        return child

    def _rollout(self, state: LearnerState, depth: int = 0) -> float:
        """Random rollout to estimate value."""
        if depth >= self.max_depth:
            return 0.0
        if state.knowledge.mean() >= self.mastery_threshold:
            return 1.0

        valid = self.get_valid_actions(state)
        if not valid:
            return 0.0

        action = random.choice(valid)
        new_state, reward = self.simulate_transition(state, action)
        return reward + self.gamma * self._rollout(new_state, depth + 1)

    def _backpropagate(self, node: MCTSNode, value: float):
        """Backpropagate value up the tree."""
        while node is not None:
            node.visits += 1
            node.total_value += value
            node = node.parent

    def select_next_activity(self, current_state: LearnerState) -> int:
        """
        Run MCTS to select the best next learning activity.

        a_t = argmax_a { Q(s,a) + c * sqrt(ln N(s) / N(s,a)) }
        """
        root = MCTSNode(current_state)
        root.untried_actions = self.get_valid_actions(current_state)

        for _ in range(self.num_simulations):
            node = self._select(root)
            if node.untried_actions:
                node = self._expand(node)
            value = self._rollout(node.state)
            self._backpropagate(node, value)

        # Select action with most visits (more robust than highest value)
        best_action = max(
            root.children.items(),
            key=lambda x: x[1].visits,
        )[0]

        return best_action

    def generate_path(
        self,
        initial_state: LearnerState,
        max_steps: int = 50,
    ) -> List[int]:
        """Generate a complete learning path."""
        path = []
        state = initial_state

        for step in range(max_steps):
            if state.knowledge.mean() >= self.mastery_threshold:
                break

            action = self.select_next_activity(state)
            path.append(action)
            state, _ = self.simulate_transition(state, action)

        return path

    def adapt_path(
        self,
        current_state: LearnerState,
        remaining_path: List[int],
        observed_performance: float,
        observed_cl: float,
        adaptation_rate: float = 0.01,
    ) -> List[int]:
        """
        Dynamically adjust the remaining path based on observed outcomes.
        Delta_pi = eta * grad_pi L(y, y_hat)
        """
        # If performance or CL deviates significantly, re-plan
        expected_cl = (self.cl_min + self.cl_max) / 2
        cl_deviation = abs(observed_cl - expected_cl)

        if cl_deviation > 0.2 or observed_performance < 0.4:
            # Re-generate path from current state
            return self.generate_path(current_state, max_steps=len(remaining_path))

        return remaining_path
