"""Architecture-independent policy adapter, inheritance and Monte Carlo policy gradients.

Only neural runs import torch. RL uses a shared policy. Hybrid uses a separate
optimizer per rabbit. Neither the simulation nor the display depends on torch.
"""

from collections import defaultdict
from copy import deepcopy
from time import perf_counter

from animals import RABBIT_TURNS, Action
from brain import FEATURE_COUNT

# The network outputs one score (logit) per allowed turn. Rabbit speed is constant.
ACTION_SIZE = len(RABBIT_TURNS)


class Trainer:
    def __init__(self, config, model_factory=None):
        default_model = model_factory is None
        if model_factory is None:
            from rabbit_model import build_model

            model_factory = build_model
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "Neural runs require PyTorch and a model in rabbit_model.py"
            ) from exc

        self.torch = torch
        self.batch_genomes = (default_model
                              and hasattr(torch.nn, "attention")
                              and hasattr(torch.nn.attention, "sdpa_kernel"))
        self.c = config
        self.individual = config.learning in ("evolution", "hybrid")
        self.learn = config.learning in ("rl", "hybrid")
        self.generator = torch.Generator().manual_seed(config.seed)
        # Keep sampling independent of the mutation sequence.
        self.turn_rng = torch.Generator().manual_seed(config.seed ^ 0x5455524E)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed)
            self.base = model_factory(feature_count=FEATURE_COUNT, history=config.history).cpu()
        if config.load_weights:
            weights = torch.load(config.load_weights, map_location="cpu", weights_only=True)
            self.base.load_state_dict(weights)
        # Keep stochastic layers disabled during both action sampling and likelihood replay.
        self.base.eval()
        self.models = {}
        self._population = None
        self.optimizers = {}
        if not self.individual:
            self._register(0, self.base)
        self.buffers = defaultdict(list)
        self.pending = {}
        self.retired = {}
        self.champion = None
        self.best_rank = None
        self.updates = 0
        self.update_seconds = 0.0
        self.intervals = 0
        # Optional observer, called with each training batch just before the update.
        # Signature: on_batch(rabbits, windows, choices, rewards, returns). See batch_generator.py.
        self.on_batch = None

    def _register(self, key, model):
        self._population = None
        self.models[key] = model
        if self.learn:
            self.optimizers[key] = self.torch.optim.Adam(
                model.parameters(), lr=self.c.learning_rate
            )

    def add(self, uid, parent=None, *, mutation_std=None):
        """Founders vary around the seed model. Children inherit the current parent."""
        if not self.individual:
            return
        sigma = self.c.mutation_std if mutation_std is None else mutation_std
        child = deepcopy(self.base if parent is None else self.models[parent])
        with self.torch.no_grad():
            for p in child.parameters():
                if p.requires_grad:
                    noise = self.torch.randn(p.shape, dtype=p.dtype, generator=self.generator)
                    p.add_(noise, alpha=sigma)
        self._register(uid, child)

    def _logits(self, key, windows):
        torch = self.torch
        x = torch.zeros((len(windows), self.c.history, FEATURE_COUNT), dtype=torch.float32)
        valid = torch.zeros(x.shape[:2], dtype=torch.bool)
        for i, window in enumerate(windows):
            x[i, -len(window) :] = torch.as_tensor(window, dtype=x.dtype)
            valid[i, -len(window) :] = True
        outputs = self.models[key](x, valid)
        if (
            not isinstance(outputs, torch.Tensor)
            or outputs.shape != (len(windows), ACTION_SIZE)
            or not outputs.is_floating_point()
            or not torch.isfinite(outputs).all()
        ):
            raise ValueError(
                f"Model must return a finite floating tensor of shape [batch, {ACTION_SIZE}]"
            )
        return outputs

    def _population_logits(self, ids, windows):
        """Vectorize the same Transformer forward over independent, frozen genomes."""
        from torch.nn.attention import SDPBackend, sdpa_kernel

        torch = self.torch
        if self._population is None or self._population[0] != ids:
            # Stack only on membership changes. Invalidate on birth and capture.
            params = zip(*(self.models[i].parameters() for i in ids))
            weights = {name: torch.stack(group)
                       for (name, _), group in zip(self.base.named_parameters(), params, strict=True)}
            self._population = (ids, weights)
        lengths = torch.tensor([len(windows[i]) for i in ids])
        valid = torch.arange(self.c.history) >= self.c.history - lengths[:, None]
        pad = (0.0,) * FEATURE_COUNT
        x = torch.tensor([([pad] * (self.c.history - len(windows[i])) + list(windows[i]))
                          for i in ids], dtype=torch.float32)

        def predict(params, observation, mask):
            return torch.func.functional_call(self.base, params, (observation[None], mask[None]))[0]

        # Fused CPU kernels currently fall back to a loop under vmap.
        previous = torch.backends.mha.get_fastpath_enabled()
        try:
            torch.backends.mha.set_fastpath_enabled(False)
            with sdpa_kernel(SDPBackend.MATH):
                logits = torch.vmap(predict)(self._population[1], x, valid)
        finally:
            torch.backends.mha.set_fastpath_enabled(previous)
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite population logits")
        # Batched arithmetic can round differently. Resolve close turns with the
        # original single-rabbit path, including exact ties.
        top = logits.topk(2).values
        close = torch.isclose(top[:, 0], top[:, 1], atol=1e-6, rtol=1e-5)
        for j in close.nonzero().flatten().tolist():
            logits[j] = self._logits(ids[j], [windows[ids[j]]])[0]
        return logits

    def actions(self, windows):
        """Pick one of the 8 turns per rabbit.

        While learning, sample from the softmax of the logits (this is the exploration).
        Evolution optionally samples at a chosen temperature. Frozen evaluation uses argmax.
        """
        torch = self.torch
        ids = list(windows)
        if not ids:
            return {}
        with torch.no_grad():
            if self.c.rescue and self.batch_genomes and len(ids) >= 8:
                logits = self._population_logits(ids, windows)
            elif self.individual:
                logits = torch.cat([self._logits(uid, [windows[uid]]) for uid in ids])
            else:
                logits = self._logits(0, list(windows.values()))
            if self.learn:
                choices = torch.multinomial(logits.softmax(dim=-1), 1, generator=self.generator)
                choices = choices.squeeze(1)
            elif self.c.rescue and self.c.temperature > 0:
                centered = logits - logits.amax(dim=-1, keepdim=True)
                probs = (centered / self.c.temperature).softmax(dim=-1)
                choices = torch.multinomial(probs, 1, generator=self.turn_rng).squeeze(1)
            else:
                choices = logits.argmax(dim=-1)
            choices = choices.tolist()
            if self.learn:
                for uid, choice in zip(ids, choices):
                    self.pending[uid] = (windows[uid], choice)
            return {
                uid: Action(self.c.rabbit_speed, RABBIT_TURNS[choice])
                for uid, choice in zip(ids, choices)
            }

    def outcome(self, uid, reward):
        if self.learn:
            window, choice = self.pending.pop(uid)
            self.buffers[uid].append((window, choice, reward))

    def retire(self, uid, rank):
        """Release a dead rabbit only after its last transition has been handled."""
        if self.c.rescue:
            # Pure continuous evolution never needs a dead model for gradients or ranking.
            self._population = None
            del self.models[uid]
        elif self.individual:
            self.retired[uid] = rank

    def _update(self, key, ids):
        """Truncated REINFORCE, with no bootstrap and separate returns per trajectory."""
        torch = self.torch
        rabbits, windows, choices, rewards, returns = [], [], [], [], []
        for uid in ids:
            value = 0.0
            for window, choice, reward in reversed(self.buffers.pop(uid, [])):
                value = reward + self.c.discount * value
                rabbits.append(uid)
                windows.append(window)
                choices.append(choice)
                rewards.append(reward)
                returns.append(value)
        if not windows:
            return
        if self.on_batch is not None:
            self.on_batch(rabbits, windows, choices, rewards, returns)
        logits = self._logits(key, windows)
        distribution = torch.distributions.Categorical(logits=logits)
        logp = distribution.log_prob(torch.tensor(choices))
        loss = -(logp * torch.tensor(returns, dtype=logp.dtype)).mean()
        if not torch.isfinite(loss):
            raise ValueError("Non-finite policy loss")
        optimizer = self.optimizers[key]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.models[key].parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        self.updates += 1

    def _consider(self, uid, rank):
        if (
            self.c.save_results
            and self.c.save_weights
            and (self.best_rank is None or rank > self.best_rank)
        ):
            self.best_rank = rank
            self.champion = deepcopy(self.models[uid].state_dict())

    def end_interval(self, final=False):
        """Only update after every action drawn from the previous policy has closed."""
        if self.pending:
            raise RuntimeError("An action is missing its reward")
        start = perf_counter()
        self.intervals += 1
        flush = final or self.intervals >= self.c.rollout_steps
        if self.learn:
            if self.individual:
                for uid in list(self.buffers):
                    if flush or uid in self.retired:
                        self._update(uid, [uid])
            elif flush:
                self._update(0, list(self.buffers))
        if flush:
            self.intervals = 0
        for uid, rank in self.retired.items():
            self._consider(uid, rank)
            del self.models[uid]
            self.optimizers.pop(uid, None)
        self.retired.clear()
        self.update_seconds += perf_counter() - start

    def save(self, directory, ranks):
        """Write a weights-only warm start. No environment or optimizer is serialized."""
        if directory is None or not self.c.save_weights:
            return
        if self.individual:
            for uid, rank in ranks.items():
                self._consider(uid, rank)
            weights = self.champion
        else:
            weights = self.base.state_dict()
        if weights is not None:
            self.torch.save(weights, directory / "weights.pt")
