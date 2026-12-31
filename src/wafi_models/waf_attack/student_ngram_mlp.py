"""Hashed byte n-gram Student: feature bags -> pooled embedding -> two-layer MLP.

A value is scored as the maximum over its decoded views and windows. Training optimises that same maximum
(multiple-instance learning), so a long value labelled "attack" does not teach every harmless window to look bad.
"""

from __future__ import annotations

import json
import random
import time
import urllib.parse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from wafi_models.common.calibration import (
    calibrate_fpr_thresholds,
    fit_temperature_binary,
    sigmoid,
)
from wafi_models.common.data import load_ml_split
from wafi_models.common.metrics import evaluate_predictions
from wafi_models.common.normalize import split_model_prefix
from wafi_models.waf_attack.features import FeatureSpec, _bags_for_inputs, featurize
from wafi_models.waf_attack.mutate import TRAIN_REWRITES, NoiseSource, embed_in_noise


NUM_LANGS = 13
Bags = Tuple[np.ndarray, np.ndarray, np.ndarray]


class WafiAttackStudent(nn.Module):
    """Sum and element-wise maximum of n-gram vectors, followed by a small MLP with a linear shortcut.

    Vectors start near zero and the sum is only divided by the root of the n-gram count. An n-gram that training
    never saw therefore adds almost nothing, and a value without evidence stays near the benign bias. Rescaling the
    pooled vector to unit length would instead blow that leftover noise up to a full-strength signal.
    """

    def __init__(self, num_buckets: int = 65536, embed_dim: int = 64, hidden_dim: int = 96, *, init_std: float = 0.01) -> None:
        super().__init__()
        self.emb = nn.Embedding(num_buckets, embed_dim)
        nn.init.normal_(self.emb.weight, std=init_std)
        self.fc1 = nn.Linear(2 * embed_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1 + NUM_LANGS)
        self.skip = nn.Linear(2 * embed_dim, 1 + NUM_LANGS, bias=False)

    def forward(self, indices: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        ends = torch.cat([offsets[1:], offsets.new_tensor([len(indices)])])
        count = (ends - offsets).clamp(min=1).unsqueeze(1).to(self.emb.weight.dtype)
        total = F.embedding_bag(indices, self.emb.weight, offsets, mode="sum") / count.sqrt()
        pooled = torch.cat([total, F.embedding_bag(indices, self.emb.weight, offsets, mode="max")], dim=-1)
        return self.fc2(F.silu(self.fc1(pooled))) + self.skip(pooled)


def drop_ngrams(indices: torch.Tensor, offsets: torch.Tensor, rate: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Remove a random share of every bag so that no single n-gram can carry a decision."""
    if rate <= 0:
        return indices, offsets
    keep = torch.rand(len(indices), device=indices.device) >= rate
    lens = torch.diff(offsets, append=offsets.new_tensor([len(indices)]))
    bag = torch.repeat_interleave(torch.arange(len(offsets), device=offsets.device), lens)
    lens = torch.bincount(bag[keep], minlength=len(offsets))
    return indices[keep], torch.cumsum(lens, 0) - lens


class BagStore:
    """All bags of a text collection on one device, with fast random access by text."""

    def __init__(self, parts: Iterable[Bags], device: torch.device) -> None:
        flats, lens, counts = zip(*parts)
        self.device = device
        self.flat = torch.from_numpy(np.concatenate(flats)).to(device)
        self.bag_len = torch.from_numpy(np.concatenate(lens)).to(device)
        self.bag_start = torch.cumsum(self.bag_len, 0) - self.bag_len
        self.text_bags = torch.from_numpy(np.concatenate(counts)).to(device)
        self.text_start = torch.cumsum(self.text_bags, 0) - self.text_bags

    def __len__(self) -> int:
        return len(self.text_bags)

    @staticmethod
    def _ranges(starts: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
        ends = torch.cumsum(lens, 0)
        return torch.arange(int(ends[-1]), device=lens.device) + torch.repeat_interleave(starts - (ends - lens), lens)

    def gather(self, ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(n-gram indices, bag offsets, owner text position of every bag)`."""
        counts = self.text_bags[ids]
        bags = self._ranges(self.text_start[ids], counts)
        lens = self.bag_len[bags]
        owners = torch.repeat_interleave(torch.arange(len(ids), device=self.device), counts)
        return self.flat[self._ranges(self.bag_start[bags], lens)], torch.cumsum(lens, 0) - lens, owners


def _max_per_text(out: torch.Tensor, owners: torch.Tensor, n: int) -> torch.Tensor:
    index = owners.unsqueeze(1).expand_as(out)
    return torch.full((n, out.shape[1]), -torch.inf, device=out.device, dtype=out.dtype).scatter_reduce(
        0, index, out, reduce="amax", include_self=False
    )


@torch.no_grad()
def _score_store(model: WafiAttackStudent, store: BagStore, batch: int = 2048) -> np.ndarray:
    model.eval()
    out: List[np.ndarray] = []
    for i in range(0, len(store), batch):
        ids = torch.arange(i, min(i + batch, len(store)), device=store.device)
        idx, offs, owners = store.gather(ids)
        out.append(_max_per_text(model(idx, offs)[:, :1], owners, len(ids))[:, 0].float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def too_short(texts: Sequence[str], min_value_chars: int) -> np.ndarray:
    """Inputs whose URL-decoded value has fewer characters than the model may judge.

    Two or three characters such as `||` or `0:` say nothing about intent, but one of them in a cookie blocks every
    request of a site. The rule engine still inspects them.
    """
    return np.array([len(urllib.parse.unquote_plus(split_model_prefix(t)[1])) < min_value_chars for t in texts], dtype=bool)


class StudentScorer:
    """Loads an exported Student and turns `[SLOT:..] [METHOD:..] value` inputs into calibrated probabilities."""

    def __init__(self, model_dir: Path, device: torch.device, pool: Optional[ProcessPoolExecutor] = None) -> None:
        self.config = json.loads((model_dir / "student_config.json").read_text("utf-8"))
        self.spec = FeatureSpec.from_config(self.config["features"])
        m = self.config["model"]
        self.model = WafiAttackStudent(
            self.spec.num_buckets, m["embed_dim"], m["hidden_dim"]
        ).to(device)
        self.model.load_state_dict({k: v.float() for k, v in load_file(model_dir / self.config["weights_file"]).items()})
        self.temperature = float(self.config["temperature"])
        self.thresholds: Dict[str, float] = self.config["thresholds"]
        self.min_value_chars = int((self.config.get("scoring") or {}).get("min_value_chars", 0))
        self.device, self.pool = device, pool

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        parts = featurize(texts, self.spec, pool=self.pool)
        scores = [sigmoid(_score_store(self.model, BagStore([p], self.device)) / self.temperature) for p in parts]
        if not scores:
            return np.zeros(0, dtype=np.float32)
        return np.where(too_short(texts, self.min_value_chars), 0.0, np.concatenate(scores))


_WORKER: Dict[str, Any] = {}


def _init_worker(benign_values: List[str], spec: FeatureSpec, aug: Dict[str, Any]) -> None:
    _WORKER.update(noise=NoiseSource(benign_values), spec=spec, aug=aug)


def _augmented_bags(job: Tuple[int, List[str]]) -> Bags:
    seed, texts = job
    rng, noise, aug = random.Random(seed), _WORKER["noise"], _WORKER["aug"]
    p_noise, p_long = float(aug.get("noise_prob", 0.0)), float(aug.get("long_noise_prob", 0.0))
    p_rewrite = float(aug.get("rewrite_prob", 0.0))
    out: List[str] = []
    for t in texts:
        prefix, value = split_model_prefix(t)
        if rng.random() < p_rewrite:
            value = rng.choice(TRAIN_REWRITES)(value, rng)
        x = rng.random()
        if x < p_long:
            target = rng.randint(400, int(aug.get("long_noise_max_chars", 4096)))
            while len(value) < target:
                value = embed_in_noise(value, noise, rng, len(value) + 400)
        elif x < p_long + p_noise:
            value = embed_in_noise(value, noise, rng, len(value) + int(aug.get("noise_max_chars", 260)))
        out.append(prefix + value)
    return _bags_for_inputs((out, _WORKER["spec"]))


def export_student(model: WafiAttackStudent, out_dir: Path) -> Dict[str, Any]:
    """Write `f16` weights and a per-row symmetric `int8` embedding table."""
    out_dir.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    half = {k: v.to(torch.float16) if v.ndim == 2 else v for k, v in state.items()}
    save_file(half, out_dir / "student_model.safetensors")
    table = state["emb.weight"]
    scale = (table.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-8)
    quant = torch.round(table / scale).clamp(-127, 127).to(torch.int8)
    save_file(
        {**half, "emb.weight": quant, "emb.scale": scale.squeeze(1).to(torch.float16)},
        out_dir / "student_model_int8.safetensors",
    )
    mib = {f.stem: round(f.stat().st_size / (1 << 20), 2) for f in out_dir.glob("student_model*.safetensors")}
    return {"weights_file": "student_model.safetensors", "weights_mib": mib}


def run_train_student(cfg: Dict[str, Any], *, repo_root: Path) -> Dict[str, Any]:
    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    local = (repo_root / cfg["local_data_dir"]).resolve() if cfg.get("local_data_dir") else None
    data_dir = local if local and local.is_dir() else None
    splits = {
        s: load_ml_split(data_dir=data_dir, hf_repo=cfg.get("dataset_repo"), split=s)
        for s in ("train", "val", "locked_holdout", "eval_temporal")
    }
    spec = FeatureSpec.from_config(cfg.get("features") or {})
    tr, mcfg, aug = cfg["training"], cfg["model"], cfg.get("augmentation") or {}
    seed = int(tr.get("seed", 1))
    torch.manual_seed(seed)

    rows = splits["train"]
    texts = [r["model_input"] for r in rows]
    y = torch.tensor([float(r["label"]) for r in rows], device=device)
    w = torch.tensor([float(r.get("sample_weight", 1.0)) for r in rows], device=device)
    langs = torch.tensor(
        [[float((int(r.get("lang_mask", 0)) >> b) & 1) for b in range(NUM_LANGS)] for r in rows], device=device
    )
    model = WafiAttackStudent(
        spec.num_buckets, mcfg["embed_dim"], mcfg["hidden_dim"], init_std=float(mcfg.get("init_std", 0.01))
    ).to(device)
    epochs, batch = int(tr["epochs"]), int(tr["batch_size"])
    steps = epochs * ((len(rows) + batch - 1) // batch)
    opt = torch.optim.AdamW(model.parameters(), lr=float(tr["learning_rate"]), weight_decay=float(tr["weight_decay"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=float(tr["learning_rate"]), total_steps=steps, pct_start=0.1)
    gamma = float(tr.get("focal_gamma", 1.0))
    drop, smooth = float(tr.get("ngram_dropout", 0.0)), float(tr.get("label_smoothing", 0.0))
    target = y * (1 - 2 * smooth) + smooth

    benign = [r["value"] for r in rows if not int(r["label"])]
    chunk = 2000
    workers = int(tr.get("workers", 12))
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(benign, spec, aug)) as pool:
        for ep in range(epochs):
            jobs = [(hash((seed, ep, i)) & 0x7FFFFFFF, texts[i : i + chunk]) for i in range(0, len(texts), chunk)]
            store = BagStore(pool.map(_augmented_bags, jobs), device)
            model.train()
            total = 0.0
            for ids in torch.randperm(len(rows), device=device).split(batch):
                idx, offs, owners = store.gather(ids)
                idx, offs = drop_ngrams(idx, offs, drop)
                out = _max_per_text(model(idx, offs), owners, len(ids))
                bce = F.binary_cross_entropy_with_logits(out[:, 0], target[ids], reduction="none")
                focal = (1.0 - torch.exp(-bce)).clamp(min=1e-6) ** gamma
                loss = (focal * bce * w[ids]).mean() + 0.3 * F.binary_cross_entropy_with_logits(out[:, 1:], langs[ids])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()
                total += float(loss.detach()) * len(ids)
            print(f"[student] epoch {ep + 1}/{epochs} loss={total / len(rows):.4f} bags={len(store.bag_len):,}", flush=True)
            del store

        logits = {
            s: _score_store(model, BagStore(featurize([r["model_input"] for r in rs], spec, pool=pool), device))
            for s, rs in splits.items()
            if s != "train" and rs
        }

    scoring = {"min_value_chars": int((cfg.get("scoring") or {}).get("min_value_chars", 0))}
    val_y = np.array([int(r["label"]) for r in splits["val"]], dtype=np.int32)
    temperature = fit_temperature_binary(logits["val"], val_y)
    probs = {
        s: np.where(too_short([r["model_input"] for r in splits[s]], scoring["min_value_chars"]), 0.0, sigmoid(lg / temperature))
        for s, lg in logits.items()
    }
    thresholds = calibrate_fpr_thresholds(probs["val"], val_y)
    out_dir = (repo_root / cfg["output_dir"]).resolve()
    report = {
        "version": cfg["version"],
        "dataset_snapshot_id": cfg.get("dataset_snapshot_id", "unknown"),
        "seed": seed,
        "features": spec.to_config(),
        "model": {k: mcfg[k] for k in ("embed_dim", "hidden_dim")},
        "augmentation": aug,
        "scoring": scoring,
        **export_student(model, out_dir),
        "temperature": round(temperature, 5),
        "thresholds": {k: round(v, 6) for k, v in thresholds.items()},
        "elapsed_sec": round(time.monotonic() - t0, 1),
        **{
            s: evaluate_predictions(s, splits[s], p, thresholds, include_error_samples=False)
            for s, p in probs.items()
        },
    }
    (out_dir / "student_config.json").write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    return report
