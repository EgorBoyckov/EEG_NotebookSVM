"""Двухэтапное обучение и перенос SHU-MI → Stroke-MI. Запуск из ноутбука или CLI."""

import argparse
import ast
import copy
import importlib.util
import json
import os
import sys

import h5py
import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from resources import ROOT, DATA_URL, fetch, reve_files, stroke_data

os.environ.setdefault("HF_HOME", str(ROOT / ".hf"))
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
from transformers import AutoModel

RESULTS = ROOT / "results" / "transfer"
WEIGHTS = ROOT / "checkpoints" / "transfer"
PREVIOUS = ROOT.parent / "second iteration" / "results" / "paired_cs"
SEEDS = (42, 137, 2026)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BF16 = DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()
BATCH = 32
SHU_URL = DATA_URL.split("caches/")[0] + (
    "caches/reve/figshare_shudb/motor_imagery_left_right_2class/"
    "event_motor_imagery_left_right_2class_tmax4.0_tmin0.0_reve_ceegmax_32-84bc5ce0.hdf5"
)


def dataset(source=False, labram=False):
    """Фиксированный отбор итерации 2. У обеих выборок оставляем интервал 1–4 с."""
    name = "figshare_shudb" if source else "figshare_stroke"
    audit = pd.read_csv(PREVIOUS / name / "selection.csv", index_col="epoch").sort_index()
    data = audit[audit["решение"] == "Включена"].copy()
    assert data.signal_group.is_unique and data.signal_group.notna().all()
    if source:
        path = fetch("shu-reve.hdf5", SHU_URL,
                     "ca68f08847dd5f40fc9e773bbf58a0362713d5433b06d4ff8cd8cb0cb1ca9569")
        assert len(data) == 9576 and data.subject.nunique() == 25
    else:
        path = labram_data() if labram else stroke_data()
        assert len(data) == 1760 and data.subject.nunique() == 44
        assert (pd.crosstab(data.subject, data.y) == 20).all().all()
        groups = np.array_split(np.sort(audit.subject.unique()), 5)
        data["fold"] = data.subject.map({s: i for i, ids in enumerate(groups, 1) for s in ids})
    with h5py.File(path) as h5:
        assert h5.attrs["sfreq"] == 200 and h5["data"].shape[-1] == (801 if source else 601)
        for col, code in enumerate(("left", "right")):
            assert code in json.loads(h5.attrs["label_map"])[str(col)].lower()
        assert np.array_equal(audit.index, np.arange(len(audit)))
        assert np.array_equal(audit.source, h5["epoch_meta/source_group"].asstr()[:])
        assert np.array_equal(audit.y, h5["epoch_meta/event_code"][:])
        names = json.loads(h5.attrs["ch_names"])
        channels = [ch for ch in names if source or ch != "CPz"]
        picks = [names.index(ch) for ch in channels]
        x = np.empty((len(data), len(channels), 601), dtype=np.float32)
        # Читаем последовательными блоками, не загружаем все дубли в память.
        for start in range(0, len(audit), 256):
            lo, hi = data.index.searchsorted([start, start + 256])
            if hi > lo:
                block = h5["data"][start:start + 256, :, -601:]
                x[lo:hi] = block[data.index[lo:hi] - start][:, picks]
    assert np.isfinite(x).all() and (np.ptp(x, axis=2) > 0).all()
    y = torch.tensor(data.y.to_numpy(), device=DEVICE, dtype=torch.long)
    return data, channels, torch.from_numpy(x), y


def load_reve(channels):
    path, bank = reve_files()
    names = json.loads((bank / "config.json").read_text())["position_names"]
    pos = load_file(bank / "model.safetensors")["embedding"][[names.index(c) for c in channels]]
    assert pos.unique(dim=0).shape == (len(channels), 3)
    model, info = AutoModel.from_pretrained(path, local_files_only=True, trust_remote_code=True,
                                            output_loading_info=True)
    assert not any(info.values()) and len(model.transformer.layers) == 22
    return model.eval().to(DEVICE).requires_grad_(False), pos.to(DEVICE)


def amp():
    return torch.autocast(DEVICE.type, dtype=torch.bfloat16, enabled=BF16)


@torch.no_grad()
def extract(encoder, pos, signals, depths, offsets=(0, 41), augment=False):
    """Кэшируем только выходы неизменяемой части REVE, отдельно для каждого сдвига."""
    buffers = {}
    rng = torch.Generator(device=DEVICE).manual_seed(4103)
    for view, offset in enumerate(offsets):
        for start in range(0, len(signals), 64):
            batch = signals[start:start + 64, :, offset:offset + 560].to(DEVICE)
            if augment:
                shape = (len(batch), len(pos), 1)
                gain = 0.9 + 0.2 * torch.rand(shape, device=DEVICE, generator=rng)
                keep = torch.rand(shape, device=DEVICE, generator=rng) >= 0.08
                noise = torch.randn(batch.shape, device=DEVICE, generator=rng)
                batch = (gain * batch + 0.05 * noise) * keep
            with amp():
                layers = encoder(batch, pos.expand(len(batch), -1, -1), return_output=True)
            for depth in depths:
                tokens = layers[22 - depth]
                if depth not in buffers:
                    buffers[depth] = tokens.new_empty(len(offsets), len(signals), *tokens.shape[1:])
                buffers[depth][view, start:start + len(batch)] = tokens
    return buffers


class Adapter(nn.Module):
    """LoRA ранга 8, масштаб alpha/r = 1. Исходная проекция заморожена."""
    def __init__(self, base, rank=8):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x))


class Tail(nn.Module):
    def __init__(self, encoder, n_channels, depth, dropout, lora=False):
        super().__init__()
        self.blocks = copy.deepcopy(encoder.transformer.layers[22 - depth:]).requires_grad_(not lora)
        if lora:
            for attn, _ in self.blocks:
                attn.to_qkv = Adapter(attn.to_qkv)
                attn.to_out = Adapter(attn.to_out)
        self.register_buffer("query", encoder.cls_query_token.detach().clone())
        self.head = nn.Sequential(nn.LayerNorm(512), nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(n_channels * 512, 2))

    def forward(self, x):
        for attention, ffn in self.blocks:
            x = x + attention(x)
            x = x + ffn(x)
        # Тот же attention pooling по трём окнам каждого канала, что в базовом опыте.
        patches = x.reshape(-1, 3, 512)
        weights = (self.query @ patches.transpose(-2, -1) / 512**0.5).softmax(-1)
        return self.head((weights @ patches).view(len(x), -1, 512))


def optimizer(model, lr, wd):
    groups = [{"params": model.head.parameters(), "lr": 1e-4}]
    tail = [p for p in model.blocks.parameters() if p.requires_grad]
    if tail:
        groups.append({"params": tail, "lr": lr})
    return torch.optim.AdamW(groups, weight_decay=wd, fused=DEVICE.type == "cuda")


def train_epoch(model, opt, cache, labels, train, augmented=None):
    model.train()
    loss_sum = torch.zeros((), device=DEVICE)
    shuffled = train[torch.randperm(len(train), device=DEVICE)]
    for ids in shuffled.split(BATCH):
        view = torch.randint(len(cache), (len(ids),), device=DEVICE)
        batch = cache[view, ids]
        if augmented is not None:
            mask = torch.rand((len(ids), 1, 1), device=DEVICE) < 0.5
            batch = torch.where(mask, augmented[view, ids], batch)
        opt.zero_grad(set_to_none=True)
        with amp():
            loss = F.cross_entropy(model(batch), labels[ids])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        loss_sum += loss.detach() * len(ids)
    return loss_sum.item() / len(train)


@torch.no_grad()
def logits(model, cache, ids):
    model.eval()
    out = []
    with amp():
        for batch in ids.split(64):
            tokens = cache[:, batch].flatten(0, 1)
            out.append(model(tokens).float().view(len(cache), len(batch), 2).mean(0))
    return torch.cat(out)


def train_source():
    """Независимый источник. Фиксированный бюджет, без доступа к Stroke-MI."""
    data, names, signals, labels = dataset(source=True)
    encoder, pos = load_reve(names)
    cache = extract(encoder, pos, signals, (0, 4), offsets=(20,))
    ids = torch.arange(len(data), device=DEVICE)
    rows = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        head = Tail(encoder, len(names), 0, 0.4).to(DEVICE)
        model = Tail(encoder, len(names), 4, 0.4).to(DEVICE)
        for depth, net, epochs in [(0, head, 3), (4, model, 3)]:
            if depth:
                net.head.load_state_dict(head.head.state_dict())
            opt = optimizer(net, 3e-6, 0.01)
            for epoch in range(1, epochs + 1):
                loss = train_epoch(net, opt, cache[depth], labels, ids)
                rows.append(dict(seed=seed, depth=depth, epoch=epoch, train_loss=loss))
                print(f"SHU {seed} • {depth} • {epoch} • {loss:.4f}", flush=True)
        assert not torch.equal(model.blocks[0][0].to_qkv.weight, encoder.transformer.layers[-4][0].to_qkv.weight)
        save_file(model.blocks.state_dict(), WEIGHTS / f"shu-{seed}.safetensors")
    pd.DataFrame(rows).to_csv(RESULTS / "source.csv", index=False)

# Основной вариант определён до тестирования. Поиск меняет один параметр за раз.
GRID = {
    "last4": (3e-6, 0.4, 0.01),
    "lr1": (1e-6, 0.4, 0.01),
    "lr5": (5e-6, 0.4, 0.01),
    "drop50": (3e-6, 0.5, 0.01),
    "wd05": (3e-6, 0.4, 0.05),
}


def split_indices(data, fold):
    group = torch.tensor(data.fold.to_numpy(), device=DEVICE)
    test, val = group == fold, group == fold % 5 + 1
    split = [torch.where(m)[0] for m in (~(test | val), val, test)]
    people = [set(data.subject.iloc[i.cpu().numpy()]) for i in split]
    assert sum(map(len, people)) == len(set.union(*people)) == 44
    return split


def fit_stage(model, features, labels, split, lr, wd, seed, augmented=None):
    """Тестовая часть не участвует в подборе эпохи или параметров."""
    torch.manual_seed(seed)
    train, val = split[:2]
    opt = optimizer(model, lr, wd)
    trace = []
    best = (-1, -float("inf"))
    trainable = [p for p in model.blocks.parameters() if p.requires_grad]
    if trainable:
        before = trainable[-1].detach().clone()
    for epoch in range(1, 13):
        loss = train_epoch(model, opt, features, labels, train, augmented)
        scores = logits(model, features, val)
        # В Stroke-MI у каждого участника по 20 проб каждого класса.
        ba = (scores.argmax(1) == labels[val]).sum().item() / len(val)
        ce = F.cross_entropy(scores, labels[val]).item()
        assert np.isfinite(ce)
        trace.append(dict(epoch=epoch, train_loss=loss, val_loss=ce, val_BA=ba))
        if (ba, -ce) > best:
            best, chosen = (ba, -ce), epoch
            state = copy.deepcopy(model.state_dict())
        if epoch - chosen == 4:
            break
    model.load_state_dict(state)
    if trainable:
        assert not torch.equal(before, trainable[-1])
    record = dict(epoch=chosen, val_BA=best[0], val_loss=-best[1],
                  parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    return record, trace


def run_reve():
    data, names, signals, labels = dataset()
    encoder, pos = load_reve(names)
    cache = extract(encoder, pos, signals, (0, 2, 4, 8))
    aug = extract(encoder, pos, signals, (4,), augment=True)[4]
    # Независимая сверка разрезанного и полного энкодеров.
    with torch.no_grad(), amp():
        reference = encoder(signals[:64, :, :560].to(DEVICE), pos.expand(64, -1, -1))
        assert torch.equal(cache[0][0, :64], reference.flatten(1, 2))
    for seed in SEEDS:
        source = copy.deepcopy(encoder)
        source.transformer.layers[-4:].load_state_dict(load_file(WEIGHTS / f"shu-{seed}.safetensors"))
        adapted = extract(source, pos, signals, (0,))[0]
        for fold in range(1, 6):
            split = split_indices(data, fold)
            trial_seed = seed + fold
            rows, traces, tests = [], [], []
            folder = WEIGHTS / f"seed-{seed}-fold-{fold}"
            folder.mkdir(exist_ok=True)

            def fit(method, base, features, depth, head=None, lr=3e-6, drop=0.4, wd=0.01):
                torch.manual_seed(trial_seed)
                net = Tail(base, len(names), depth, drop, lora=method == "lora").to(DEVICE)
                if head is not None:
                    net.head.load_state_dict(head.state_dict())
                record, trace = fit_stage(net, features, labels, split, lr, wd, trial_seed,
                                          aug if method == "augment" else None)
                tag = dict(seed=seed, fold=fold, method=method)
                record.update(tag, depth=depth, lr=lr if depth else 0, dropout=drop, weight_decay=wd)
                rows.append(record)
                traces.extend(dict(**tag, **epoch) for epoch in trace)
                return net, record

            def evaluate(method, net, features, chosen):
                probs = logits(net, features, split[2]).softmax(1)[:, 1].cpu().numpy()
                tests.append(test_rows(data, split[2], seed, method, probs, chosen))
                if method in ("last4", "last8", "transfer", "tuned"):
                    save_file(net.state_dict(), folder / f"{method}.safetensors")

            frozen, _ = fit("frozen", encoder, cache[0], 0)
            evaluate("frozen", frozen, cache[0], "frozen")
            for method, depth in [("last2", 2), ("last8", 8), ("lora", 4), ("augment", 4)]:
                lr = 1e-4 if method == "lora" else 3e-6
                net, _ = fit(method, encoder, cache[depth], depth, frozen.head, lr=lr)
                evaluate(method, net, cache[depth], method)

            best = (-1, -float("inf"))
            for candidate, (lr, drop, wd) in GRID.items():
                net, record = fit(candidate, encoder, cache[4], 4, frozen.head, lr, drop, wd)
                if candidate == "last4":
                    default = net
                score = record["val_BA"], -record["val_loss"]
                if score > best:
                    best, winner, tuned = score, candidate, net
            evaluate("last4", default, cache[4], "last4")
            evaluate("tuned", tuned, cache[4], winner)

            # У SHU другой монтаж. Переносим только 4 блока, голову учим с нуля.
            warm, _ = fit("source_head", source, adapted, 0)
            net, _ = fit("transfer", source, cache[4], 4, warm.head)
            evaluate("transfer", net, cache[4], "transfer")
            save_fold(folder, tests, rows, traces)
            print(f"REVE • seed {seed} • фолд {fold} • выбор {winner}", flush=True)
        del adapted, source
    collect("reve")


def test_rows(data, ids, seed, method, probs, chosen):
    frame = data.iloc[ids.cpu().numpy()][["subject", "y", "fold"]].reset_index()
    assert np.isfinite(probs).all()
    return frame.assign(seed=seed, method=method, selected=chosen, p_right=probs,
                        pred=(probs > 0.5).astype(int))


def save_fold(folder, tests, rows, traces):
    for name, frame in [("predictions", pd.concat(tests)), ("runs", pd.DataFrame(rows)),
                        ("history", pd.DataFrame(traces))]:
        frame.to_csv(folder / f"{name}.csv", index=False)


def collect(model):
    prefix = "labram-" if model == "labram" else ""
    for name in ("predictions", "runs", "history"):
        files = [WEIGHTS / f"{prefix}seed-{seed}-fold-{fold}" / f"{name}.csv"
                 for seed in SEEDS for fold in range(1, 6)]
        pd.concat([pd.read_csv(p) for p in files]).to_csv(RESULTS / f"{model}_{name}.csv", index=False)

LABRAM_GIT = "https://raw.githubusercontent.com/935963004/LaBraM/1151c3ee921fc4ba5787fc923517672efc426257/"


def labram_data():
    # EEG-Arena уже перевела сигнал в единицы по 100 мкВ.
    return fetch("stroke-labram.hdf5", DATA_URL.replace("reve", "labram"),
                 "b1e1ef1660bacbf7ab449feaca485c96aa914d6a44489aeda2c16427ca12623d")


def load_labram(names):
    path = fetch("modeling_finetune.py", LABRAM_GIT + "modeling_finetune.py",
                 "7b3514c9a661ebd417a2dd9834a9f2fab0a2e518c8212c73ebebaaa165c29d88")
    utils = fetch("utils.py", LABRAM_GIT + "utils.py",
                  "c5ad729bd57ab31e04572f426d94f7fb164ef0fbfd1f7076da6bf8dfbd833e32")
    file = fetch("labram-base.pth", LABRAM_GIT + "checkpoints/labram-base.pth",
                 "7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c")
    # Читаем только словарь названий из utils. Нулевой индекс принадлежит CLS.
    tree = ast.parse(utils.read_text(encoding="utf-8"))
    vocabulary = next(ast.literal_eval(node.value) for node in tree.body
                      if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "standard_1020")
    indices = [0] + [vocabulary.index(ch.upper()) + 1 for ch in names]
    spec = importlib.util.spec_from_file_location("modeling_finetune", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    base = module.labram_base_patch200_200(num_classes=0, init_values=0.1, use_mean_pooling=False)
    allowed = [argparse.Namespace, np.dtype, np.dtypes.Float64DType,
               (np._core.multiarray.scalar, "numpy.core.multiarray.scalar")]
    with torch.serialization.safe_globals(allowed):
        state = torch.load(file, map_location="cpu", weights_only=True)["model"]
    base.load_state_dict({k: state["student." + k] for k in base.state_dict()}, strict=True)
    return base.to(DEVICE).eval().requires_grad_(False), indices


class LabramTail(nn.Module):
    def __init__(self, base, n_channels, depth):
        super().__init__()
        self.blocks = copy.deepcopy(base.blocks[12 - depth:]).requires_grad_(True)
        self.norm = copy.deepcopy(base.norm)
        self.head = nn.Sequential(nn.LayerNorm(200), nn.Flatten(), nn.Dropout(0.4),
                                  nn.Linear(n_channels * 200, 2))

    def forward(self, tokens):
        for block in self.blocks:
            tokens = block(tokens)
        channels = self.norm(tokens[:, 1:]).reshape(len(tokens), -1, 3, 200).mean(2)
        return self.head(channels)


@torch.no_grad()
def labram_features(base, indices, x):
    # Сохраняем входы девятого блока и выходы двенадцатого до нормировки.
    middle, last = [], []
    hooks = [base.blocks[7].register_forward_hook(lambda m, args, out: middle.append(out)),
             base.blocks[11].register_forward_hook(lambda m, args, out: last.append(out))]
    try:
        for batch in x.split(64):
            patches = batch[:, :, :600].reshape(len(batch), len(indices) - 1, 3, 200).to(DEVICE)
            with amp():
                output = base(patches, input_chans=indices, return_patch_tokens=True)
                assert torch.equal(output, base.norm(last[-1])[:, 1:])
    finally:
        for hook in hooks:
            hook.remove()
    return {0: torch.cat(last).unsqueeze(0), 4: torch.cat(middle).unsqueeze(0)}


def run_labram():
    data, names, signals, labels = dataset(labram=True)
    base, indices = load_labram(names)
    cache = labram_features(base, indices, signals)
    for seed in SEEDS:
        for fold in range(1, 6):
            split = split_indices(data, fold)
            folder = WEIGHTS / f"labram-seed-{seed}-fold-{fold}"
            folder.mkdir(exist_ok=True)
            rows, traces, tests = [], [], []
            for depth, method in [(0, "labram_frozen"), (4, "labram4")]:
                torch.manual_seed(seed + fold)
                model = LabramTail(base, len(names), depth).to(DEVICE)
                if depth:
                    model.head.load_state_dict(warm)
                record, trace = fit_stage(model, cache[depth], labels, split, 3e-6, 0.01, seed + fold)
                if not depth:
                    warm = model.head.state_dict()
                tag = dict(seed=seed, fold=fold, method=method)
                rows.append(dict(**record, **tag, depth=depth))
                traces.extend(dict(**tag, **epoch) for epoch in trace)
                probs = logits(model, cache[depth], split[2]).softmax(1)[:, 1].cpu().numpy()
                tests.append(test_rows(data, split[2], seed, method, probs, method))
            save_fold(folder, tests, rows, traces)
            print(f"LaBraM • seed {seed} • фолд {fold}", flush=True)
    collect("labram")


def verify_weights():
    """Повторно получаем прогнозы из сохранённых блоков и классификаторов."""
    data, names, signals, labels = dataset()
    encoder, pos = load_reve(names)
    features = extract(encoder, pos, signals, (4, 8))
    saved = pd.read_csv(RESULTS / "reve_predictions.csv")
    runs = pd.read_csv(RESULTS / "reve_runs.csv")
    models = {d: Tail(encoder, len(names), d, 0.4).to(DEVICE) for d in (4, 8)}
    checked = 0
    for seed in SEEDS:
        for fold in range(1, 6):
            folder = WEIGHTS / f"seed-{seed}-fold-{fold}"
            _, val, test = split_indices(data, fold)
            for method in ("last4", "last8", "transfer", "tuned"):
                depth = 8 if method == "last8" else 4
                model = models[depth]
                model.load_state_dict(load_file(folder / f"{method}.safetensors"))
                expected = saved[(saved.seed == seed) & (saved.fold == fold) & (saved.method == method)]
                assert np.array_equal(data.index[test.cpu().numpy()], expected.epoch)
                probs = logits(model, features[depth], test).softmax(1)[:, 1].cpu().numpy()
                np.testing.assert_allclose(probs, expected.p_right, atol=1e-6)
                choice = expected.selected.unique().item()
                target = runs[(runs.seed == seed) & (runs.fold == fold) & (runs.method == choice)]
                score = (logits(model, features[depth], val).argmax(1) == labels[val]).sum().item() / len(val)
                assert abs(score - target.val_BA.item()) < 1e-6
                checked += 1
    print(f"Проверено наборов весов REVE: {checked}")


def run(stage):
    RESULTS.mkdir(parents=True, exist_ok=True)
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    if stage in ("source", "all"):
        train_source()
    if stage in ("reve", "all"):
        run_reve()
    if stage in ("labram", "all"):
        run_labram()
    if stage == "verify":
        verify_weights()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("all", "source", "reve", "labram", "verify"),
                        default="all", nargs="?")
    run(parser.parse_args().stage)
