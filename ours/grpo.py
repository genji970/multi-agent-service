"""Single-GPU GRPO with a frozen base reference and a trainable LoRA policy."""

import torch
from torch.nn import functional as F


def advantages(rewards):
    scores = torch.tensor(rewards, dtype=torch.float32)
    return (scores - scores.mean()) / scores.std(unbiased=False).clamp_min(1e-6)


def objective(current, old, reference, advantage, clip, beta):
    ratio = (current - old).exp()
    surrogate = torch.minimum(
        ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage
    )
    delta = reference - current
    kl = torch.expm1(delta) - delta
    return (beta * kl - surrogate).mean()


class Policy:
    def __init__(self, hub, state, cfg):
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("Run training on a CUDA GPU")
        self.cfg = cfg
        self.revision = (
            state["revision"] if state else hub.api.model_info(hub.model).sha
        )
        kwargs = {"revision": self.revision, "token": hub.api.token}
        self.tokenizer = AutoTokenizer.from_pretrained(hub.model, **kwargs)
        torch.manual_seed(cfg.GRPO_SEED)
        base = AutoModelForCausalLM.from_pretrained(
            hub.model, device_map={"": 0}, dtype=torch.bfloat16, **kwargs
        )
        if state:
            self.model = PeftModel.from_pretrained(
                base, str(hub.latest), is_trainable=True
            )
        else:
            self.model = get_peft_model(
                base,
                LoraConfig(
                    task_type="CAUSAL_LM",
                    r=8,
                    lora_alpha=16,
                    lora_dropout=0.0,
                    target_modules=["q_proj", "v_proj"],
                ),
            )
        # Eval mode disables stochastic dropout, while autograd still trains adapters.
        self.model.eval()
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(self.params, lr=cfg.TRAIN_LEARNING_RATE)
        if state:
            self.optimizer.load_state_dict(
                torch.load(
                    hub.latest / "optimizer.pt", map_location="cpu", weights_only=True
                )
            )
        self.pad = self.tokenizer.eos_token_id

    @torch.no_grad()
    def generate(self, question, count, length, sample):
        prefix = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            add_generation_prompt=True,
            return_tensors="pt",
        ).to("cuda")
        start = prefix.size(1)
        if start + length > self.cfg.TRAIN_MAX_LENGTH:
            raise ValueError("Increase TRAIN_MAX_LENGTH for the synthesis prompts")
        # No top-k or nucleus filtering. Rollout and optimization use the same policy.
        tokens = self.model.generate(
            input_ids=prefix,
            attention_mask=torch.ones_like(prefix),
            use_cache=True,
            do_sample=sample,
            num_return_sequences=count,
            max_new_tokens=length,
            pad_token_id=self.pad,
            temperature=1.0,
            top_p=1.0,
            top_k=0 if sample else 50,
        )
        eos = self.model.generation_config.eos_token_id
        endings = torch.as_tensor(eos, device=tokens.device).flatten()
        result = []
        for sequence in tokens:
            ends = torch.isin(sequence[start:], endings).nonzero()
            if ends.numel():
                sequence = sequence[: start + int(ends[0, 0]) + 1]
            text = self.tokenizer.decode(sequence[start:], skip_special_tokens=True)
            result.append((sequence.unsqueeze(0), start, text))
        return result

    @torch.no_grad()
    def propose(self, question, size):
        # Constrain every numeric slot to a unique, single-token decimal integer.
        # Punctuation is supplied by the template, never interpreted as program code.
        prefix = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], add_generation_prompt=True
        )
        prefix.extend(self.tokenizer.encode("[", add_special_tokens=False))
        comma = self.tokenizer.encode(",", add_special_tokens=False)
        candidates = {}
        for number in range(1, 40):
            ids = self.tokenizer.encode(str(number), add_special_tokens=False)
            if len(ids) == 1:
                candidates[ids[0]] = number
        if len(candidates) < size:
            raise ValueError(
                "The tokenizer needs single-token integers for list synthesis"
            )
        values = []
        for _ in range(size):
            if len(prefix) > self.cfg.TRAIN_MAX_LENGTH:
                raise ValueError("Increase TRAIN_MAX_LENGTH for the synthesis prompts")
            logits = (
                self.model(
                    input_ids=torch.tensor([prefix], device="cuda"),
                    use_cache=False,
                    logits_to_keep=1,
                )
                .logits[0, -1]
                .float()
            )
            allowed = list(candidates)
            pos = torch.multinomial(logits[allowed].softmax(0), 1).item()
            token = allowed[pos]
            values.append(candidates.pop(token))
            prefix.extend([token, *comma])
        return values

    def logp(self, sequence, start, text):
        length = sequence.size(1) - start
        logits = (
            self.model(input_ids=sequence, use_cache=False, logits_to_keep=length + 1)
            .logits[0, :-1]
            .float()
        )
        return -F.cross_entropy(logits, sequence[0, start:], reduction="none")

    def update(self, rollouts, rewards):
        if len(set(rewards)) == 1:
            return []
        adv = advantages(rewards).to("cuda")
        with torch.no_grad():
            old = [self.logp(*row) for row in rollouts]
            with self.model.disable_adapter():
                reference = [self.logp(*row) for row in rollouts]
        norms = []
        for _ in range(self.cfg.GRPO_EPOCHS):
            self.optimizer.zero_grad(set_to_none=True)
            # Sequence-wise accumulation keeps peak memory independent of group size.
            for i, row in enumerate(rollouts):
                loss = objective(
                    self.logp(*row),
                    old[i],
                    reference[i],
                    adv[i],
                    self.cfg.GRPO_CLIP,
                    self.cfg.GRPO_KL_BETA,
                )
                (loss / len(rollouts)).backward()
            norm = torch.nn.utils.clip_grad_norm_(
                self.params, 1.0, error_if_nonfinite=True
            )
            self.optimizer.step()
            norms.append(float(norm))
        return norms
