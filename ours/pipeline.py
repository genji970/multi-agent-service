"""Generate, verify, optimize, evaluate and feed failures into the next round."""

import json
from dataclasses import asdict
from statistics import mean

import torch

from .grpo import Policy
from .synthesis import evaluate_set, reward, synthesize


def evaluate(policy, cfg):
    scores = []
    for task in evaluate_set(cfg.GRPO_SEED, cfg.GRPO_EVAL_SIZE):
        answer = policy.generate(task.question, 1, cfg.GRPO_MAX_NEW_TOKENS, False)[0][2]
        scores.append(reward(answer, task.answer) == 1)
    return mean(scores)


def log(path, **record):
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def train(hub, cfg, rounds, stopping, sync=True):
    state = hub.pull() if sync else None
    size = cfg.GRPO_GROUPS_PER_ROUND
    step = state["step"] if state else 0
    progress = {
        "version": 1,
        "seed": cfg.GRPO_SEED,
        "size": size,
        "parents": [],
        "candidates": [],
        "updates": 0,
    }
    if state:
        saved = state.get("grpo", {})
        if any(saved.get(k) != progress[k] for k in ("version", "seed", "size")):
            raise ValueError(
                "Incompatible checkpoint. Restore its original seed and round size."
            )
        progress = saved
    policy = Policy(hub, state, cfg)
    target = (step // size + rounds) * size
    metrics = hub.root / "metrics.jsonl"
    baseline = evaluate(policy, cfg)
    log(metrics, group=step, event="start", eval_accuracy=baseline)
    print(f"Start group={step} eval_accuracy={baseline:.3f}", flush=True)
    initial_updates = progress["updates"]
    while step < target:
        torch.manual_seed(cfg.GRPO_SEED + step)
        offset = step % size
        parents = progress["parents"]
        parent = (
            parents[(offset // 2) % len(parents)]
            if parents and offset % 2 == 0
            else None
        )
        task = synthesize(policy, cfg.GRPO_SEED, step, parent)
        rollouts = policy.generate(
            task.question, cfg.GRPO_GROUP_SIZE, cfg.GRPO_MAX_NEW_TOKENS, True
        )
        scores = [reward(row[2], task.answer) for row in rollouts]
        norms = policy.update(rollouts, scores)
        accuracy = mean(s == 1 for s in scores)
        progress["updates"] += len(norms)
        step += 1
        if accuracy < 1:
            progress["candidates"].append(
                {
                    "kind": task.kind,
                    "values": task.values,
                    "accuracy": accuracy,
                    "group": step,
                }
            )
        log(
            hub.root / "rollouts.jsonl",
            group=step,
            source="policy",
            parent=parent["group"] if parent else None,
            task=asdict(task),
            completions=[r[2] for r in rollouts],
            rewards=scores,
            grad_norms=norms,
        )
        print(
            f"Group {step} {task.kind} reward={mean(scores):.3f} correct={accuracy:.2f} updates={len(norms)}",
            flush=True,
        )
        boundary = step % size == 0
        if boundary:
            # Mixed-success prompts carry useful comparisons. Keep some hard ones too.
            ranked = sorted(
                progress["candidates"], key=lambda x: abs(x["accuracy"] - 0.5)
            )
            progress["parents"] = ranked[: max(1, (size + 1) // 2)]
            progress["candidates"] = []
            accuracy = evaluate(policy, cfg)
            log(
                metrics,
                event="round",
                group=step,
                eval_accuracy=accuracy,
                optimizer_updates=progress["updates"],
                round=step // size,
            )
            print(f"Round {step // size} eval_accuracy={accuracy:.3f}", flush=True)
        request = hub.root / "upload-request"
        final = step == target or stopping()
        if final or boundary or step % cfg.TRAIN_SAVE_STEPS == 0 or request.exists():
            hub.save(policy.model, policy.optimizer, step, policy.revision, progress)
            if sync and (request.exists() or final):
                hub.upload()
                request.unlink(missing_ok=True)
                print(f"Synced {hub.repo}/latest group={step}", flush=True)
        if final:
            break
    if progress["updates"] == initial_updates:
        print(
            "No reward variation: no optimizer updates. Increase the group size or vary tasks."
        )
    return progress
