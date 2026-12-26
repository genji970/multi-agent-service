import importlib.util
import unittest
from unittest.mock import Mock

from ours.synthesis import evaluate_set, problem, reward, synthesize


class SyntheticData(unittest.TestCase):
    def test_verifier_and_reward(self):
        for kind, answer in zip(
            ("slice", "filter", "index", "difference", "minimum", "lookup"),
            [9, 6, 4, 1, 1, 3],
        ):
            rng = Mock()
            rng.randrange.return_value = 2
            task = problem(kind, [1, 2, 3, 4, 5], rng)
            self.assertEqual(task.answer, answer)
            self.assertEqual(reward(str(answer), answer), 1)
            self.assertLess(reward(str(answer + 1), answer), 1)
            self.assertEqual(reward(f"{answer} or 2", answer), 0)

    def test_recursion_and_holdout(self):
        policy = Mock()
        policy.propose.side_effect = lambda text, n: list(range(1, n + 1))
        parent = {"kind": "filter", "values": [39, 3, 4, 5, 6]}
        task = synthesize(policy, 42, 8, parent)
        self.assertIn("39", policy.propose.call_args.args[0])
        self.assertIn(39, task.values)
        self.assertEqual(task.kind, parent["kind"])
        for unseen in evaluate_set(42, 16):
            self.assertTrue(set(unseen.values).isdisjoint(task.values))
        policy.propose.side_effect = lambda text, n: [1] * n
        with self.assertRaises(ValueError):
            synthesize(policy, 42, 0, None)


@unittest.skipUnless(
    importlib.util.find_spec("torch"), "Install requirements-train.txt"
)
class Grpo(unittest.TestCase):
    def test_clipped_objective(self):
        import torch

        from ours.grpo import Policy, advantages, objective

        self.assertEqual(advantages([1, 1]).tolist(), [0, 0])
        self.assertEqual(advantages([0, 1]).tolist(), [-1, 1])
        self.assertEqual(Policy.update(None, [], [0.1, 0.1]), [])
        old = torch.tensor([-3.0])
        current = torch.tensor([-2.0], requires_grad=True)
        loss = objective(current, old, old, 1, 0.2, 0)
        self.assertAlmostEqual(loss.item(), -1.2, places=5)
        loss.backward()
        self.assertEqual(current.grad.item(), 0)
        self.assertGreater(
            objective(current, old, old, 1, 0.2, 0.04).item(), loss.item()
        )

    def test_upload_and_resume_boundary(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from agent_core.settings import settings
        from ours.pipeline import train

        cfg = settings.model_copy(
            update={"GRPO_GROUPS_PER_ROUND": 2, "GRPO_EVAL_SIZE": 1}
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("ours.pipeline.Policy") as policy,
        ):
            hub = Mock(root=Path(tmp))
            hub.pull.return_value = None
            model = policy.return_value
            model.propose.side_effect = lambda text, n: list(range(1, n + 1))
            model.generate.return_value = [(None, 0, "0"), (None, 0, "1")]
            model.update.return_value = [1.0]
            (hub.root / "upload-request").touch()
            state = train(hub, cfg, 1, lambda: False)
            self.assertEqual(hub.upload.call_count, 2)
            self.assertFalse((hub.root / "upload-request").exists())
            hub.pull.return_value = {"step": 2, "grpo": state}
            train(hub, cfg, 1, lambda: True)
            self.assertEqual(hub.save.call_args.args[2], 3)
            self.assertEqual(hub.save.call_args.args[-1]["updates"], 3)
