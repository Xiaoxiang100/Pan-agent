"""Training and historical NewPan reduced-resolution scoring."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import socket
import subprocess
import sys
import time
from typing import Callable

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


HERE = Path(__file__).resolve().parent
NEWPAN = HERE / "newpan"
METRIC_HASHES = {
    "metrics.py": "3f13d4bbacbbdd8b431aaa1158a2cd5c4c3e56096a245237c5abdc2199bb6baf",
    "demo_deep_methods_cli.py": "c4b7983992b5c946ff8f4a2d91b294dd673009420a06c9a37c00809404d2ad22",
}


@dataclass(frozen=True)
class DatasetSpec:
    root: Path
    train_images: int
    test_images: int


@dataclass(frozen=True)
class Recipe:
    epochs: int = 300
    batch_size: int = 4
    workers: int = 0
    seed: int = 123
    lr: float = 4e-4
    eta_min: float = 1e-6
    weight_decay: float = 1e-6
    clip_norm: float = 1.0
    eval_every: int = 5
    augmentation: str = "none"
    device: str = "cuda:0"
    loss: str = "l1"
    optimizer: str = "adamw"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
        return digest.hexdigest()


class Patches(Dataset):
    """Use historical PIL bicubic and ToTensor semantics for aligned 128px pairs."""

    def __init__(self, split: Path, expected_count: int, augmentation: str = "none",
                 seed: int = 123, *, cache: bool = False):
        self.split = split
        self.augmentation = augmentation
        self.seed = seed
        self.epoch = 0
        self.cache = {} if cache else None
        self.names = self._tiffs("ms")
        pan_names = self._tiffs("pan")
        if len(self.names) != expected_count or set(self.names) != set(pan_names):
            raise ValueError(f"{split}: expected {expected_count} matched MS/PAN pairs, "
                             f"found {len(self.names)} MS and {len(pan_names)} PAN")
        # Match by name regardless of the order used by the storage backend.
        # Keep the historical MS listing order unless an explicit order is supplied.
        order_file = split.parent / f"{split.name}_order.txt"
        if order_file.is_file():
            ordered = order_file.read_text().splitlines()
            if len(ordered) != expected_count or set(ordered) != set(self.names):
                raise ValueError(f"Invalid split order file: {order_file}")
            self.names = ordered

    def _tiffs(self, modality: str) -> list[str]:
        folder = self.split / modality
        return [path.name for path in folder.iterdir()
                if path.is_file() and path.suffix.lower() in {".tif", ".tiff"}]

    @staticmethod
    def image_tensor(image: Image.Image, bands: int) -> torch.Tensor:
        array = np.array(image)
        if bands == 1 and array.ndim == 2:
            array = array[:, :, None]
        if array.ndim != 3 or array.shape[2] != bands or array.dtype != np.uint8:
            raise ValueError(f"Expected uint8 with {bands} bands, got {array.shape} {array.dtype}")
        chw = torch.from_numpy(array).permute(2, 0, 1).contiguous()
        return chw.to(torch.float32).div_(255)

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, index: int):
        name = self.names[index]
        if self.cache is None:
            tensors = self._read(name)
        else:
            if name not in self.cache:
                self.cache[name] = self._read(name)
            tensors = self.cache[name]
        if self.augmentation == "d4":
            operation = random.Random((self.seed + 1) * 1_000_003
                                      + self.epoch * 1_000_033 + index * 1_000_037).randrange(8)
            tensors = tuple(self._d4(item, operation) for item in tensors)
        return (*tensors, name)

    def _read(self, name: str):
        with Image.open(self.split / "ms" / name) as ms, Image.open(self.split / "pan" / name) as pan:
            if ms.size != (128, 128) or pan.size != ms.size:
                raise ValueError(f"{self.split}/{name}: expected 128x128 MS and PAN")
            # The historical loader crops and retains the *stored* image mode.
            # In particular PIL bicubic on an RGBA image has mode-specific semantics.
            ms = ms.crop((0, 0, 128, 128))
            pan = pan.crop((0, 0, 128, 128))
            lms = ms.resize((32, 32), Image.Resampling.BICUBIC)
            bms = lms.resize((128, 128), Image.Resampling.BICUBIC)
            return (self.image_tensor(ms, 4), self.image_tensor(lms, 4),
                    self.image_tensor(pan, 1), self.image_tensor(bms, 4))

    @staticmethod
    def _d4(value: torch.Tensor, operation: int) -> torch.Tensor:
        if operation < 4:
            return torch.rot90(value, operation, (-2, -1)) if operation else value
        if operation == 4:
            return value.flip(-1)
        if operation == 5:
            return value.flip(-2)
        transposed = value.transpose(-2, -1)
        return transposed.flip((-2, -1)) if operation == 6 else transposed


def build_model(name: str) -> torch.nn.Module:
    if not name.isidentifier():
        raise ValueError(f"Invalid model module: {name}")
    return importlib.import_module(f"models.{name}").build()


def initialize(seed: int, device: torch.device) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if device.type == "cuda":
        if torch.cuda.device_count() != 1 or device.index not in {None, 0}:
            raise RuntimeError("Expose exactly one assigned GPU, then use cuda:0")
        torch.cuda.set_device(0)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False


def prepare_formal_eval(device: torch.device) -> None:
    # Match the old exporter, which starts in a fresh interpreter.
    if device.type == "cuda":
        if torch.cuda.device_count() != 1 or device.index not in {None, 0}:
            raise RuntimeError("Expose exactly one assigned GPU, then use cuda:0")
        torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False


def load_checkpoint(model: torch.nn.Module, checkpoint: Path) -> dict:
    packet = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = packet["net"]
    if state and all(key.startswith("module.") for key in state):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    return packet


def validate_prediction(prediction, target):
    if prediction.shape != target.shape:
        raise ValueError(f"Expected the model to return {tuple(target.shape)}, "
                         f"got {tuple(prediction.shape)}")
    return prediction


def dataset_digest(dataset: Patches) -> str:
    return hashlib.sha256(("\n".join(dataset.names) + "\n").encode()).hexdigest()


def software_versions() -> dict:
    versions = {}
    for name in ("torch", "torchvision", "numpy", "Pillow", "scipy",
                 "opencv-python", "opencv-python-headless", "mamba-ssm", "causal-conv1d"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {"python": platform.python_version(), "python_executable": sys.executable,
            "packages": versions, "torch_cuda": torch.version.cuda}


def evaluation_metrics(output_dir: Path, prediction_dir: Path, ground_truth: Path,
                       names: list[str]) -> dict:
    for name, expected in METRIC_HASHES.items():
        if sha256(NEWPAN / name) != expected:
            raise RuntimeError(f"Historical NewPan file has changed: {name}")
    if set(path.name for path in prediction_dir.iterdir()) != set(names):
        raise RuntimeError("Prediction filenames differ from the required full split")
    if set(path.name for path in ground_truth.iterdir() if path.is_file()) != set(names):
        raise RuntimeError("Ground-truth directory has files outside the required split")
    score = output_dir / "newpan_metrics.json"
    command = [sys.executable, str(NEWPAN / "demo_deep_methods_cli.py"),
               "--gt-dir", str(ground_truth), "--prediction-dir", str(prediction_dir),
               "--output", str(score)]
    with (output_dir / "evaluation.log").open("w") as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    result = json.loads(score.read_text())
    if result["images"] != len(names) or not all(
        math.isfinite(value) for value in result["metrics"].values()
    ):
        raise RuntimeError("Incomplete split or non-finite NewPan metrics")
    files = [{"name": name, "gt_sha256": sha256(ground_truth / name),
              "prediction_sha256": sha256(prediction_dir / name)} for name in sorted(names)]
    write_json(output_dir / "score_manifest.json", {"source_sha256": METRIC_HASHES,
               "command": command, "software": software_versions(), "files": files})
    return result


def evaluate(spec: DatasetSpec, model_name: str, checkpoint: Path, output_dir: Path, *,
             device: str = "cuda:0",
             model_factory: Callable[[], torch.nn.Module] | None = None) -> dict:
    """Reload a checkpoint and export the complete split via historical NewPan."""
    device = torch.device(device)
    prepare_formal_eval(device)
    out = output_dir.resolve()
    out.mkdir(parents=True)
    predictions = out / "predictions"
    predictions.mkdir()
    dataset = Patches(spec.root / "test128", spec.test_images)
    loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)
    model = (model_factory or (lambda: build_model(model_name)))()
    packet = load_checkpoint(model, checkpoint)
    epoch = int(packet["epoch"])
    del packet
    model = model.to(device).eval()
    started = time.monotonic()
    with torch.inference_mode():
        for target, lms, pan, bms, names in loader:
            prediction = validate_prediction(model(lms.to(device), bms.to(device), pan.to(device)), target)
            if not torch.isfinite(prediction).all():
                raise RuntimeError("Non-finite prediction")
            arrays = np.uint8(prediction.clamp(0, 1).cpu().numpy().transpose(0, 2, 3, 1) * 255)
            for array, name in zip(arrays, names):
                Image.fromarray(array, mode="CMYK").save(predictions / name)
    write_json(out / "inference_manifest.json", {
        "model": model_name, "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
        "checkpoint_epoch": epoch, "images": len(dataset), "split_order_sha256": dataset_digest(dataset),
        "device": str(device), "wall_seconds": time.monotonic() - started,
        "conversion": "prediction.clamp(0,1) * 255 -> np.uint8",
    })
    result = evaluation_metrics(out, predictions, dataset.split / "ms", dataset.names)
    (out / "COMPLETE").write_text(now() + "\n")
    return result


def validation_psnr(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> float:
    """Use floating-point validation only to pick bestPSNR before final NewPan."""
    model.eval()
    scores = []
    with torch.inference_mode():
        for target, lms, pan, bms, _ in loader:
            prediction = validate_prediction(model(lms.to(device), bms.to(device), pan.to(device)), target)
            mse = (prediction - target.to(device)).square().flatten(1).mean(1)
            scores.extend((-10.0 * torch.log10(mse.clamp_min(1e-12))).tolist())
    return sum(scores) / len(scores)


def save_checkpoint(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(data, temporary)
    temporary.replace(path)


def _charbonnier(prediction, target):
    return ((prediction - target).square() + 1e-6).sqrt().mean()


def restore_main(path, dataset, model_name, model, optimizer, recipe, data):
    parent = path.parent.parent
    meta = json.loads((parent / "recipe.json").read_text())
    result = json.loads((parent / "result.json").read_text())
    packet = load_checkpoint(model, path)
    start, limit = packet["epoch"], meta["recipe"]["epochs"]
    if (dataset not in {"gf2", "wv3"} or meta.get("resume") or meta["dataset"] != dataset
            or not (parent / "COMPLETE").is_file() or path.name != "bestPSNR.pth"
            or packet["dataset"] != dataset or packet["model"] != model_name
            or packet["recipe"] != meta["recipe"] or result["checkpoint_epoch"] != start
            or not 1 <= start < limit or not 1 <= recipe.epochs <= min(20, limit - start)
            or any(data[k] != meta["data"][k] for k in ("train_order_sha256", "test_order_sha256"))):
        raise ValueError("Invalid main checkpoint, split order or resume length")
    optimizer.load_state_dict(packet["optimizer"])
    for group in optimizer.param_groups:
        group["initial_lr"] = group["lr"] = recipe.lr
    return dict(checkpoint=str(path), checkpoint_sha256=sha256(path), start_epoch=start,
                max_epochs=limit, selection="NewPan PSNR")


def train(spec: DatasetSpec, recipe: Recipe, model_name: str, run_dir: Path, *,
          model_factory: Callable[[], torch.nn.Module] | None = None,
          final_only: bool = False, metadata: dict | None = None,
          training_loss: Callable | None = None, resume: Path | None = None) -> dict:
    """Train from scratch or run a bounded continuation in a separate directory."""
    satellite = spec.root.name.lower().removesuffix("_data")
    run_dir = run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir()
    status_path = run_dir / "status.json"
    device = torch.device(recipe.device)
    wall_start = time.monotonic()
    status = {"state": "starting", "model": model_name, "epoch": 0, "epochs": recipe.epochs,
              "pid": os.getpid(), "host": socket.gethostname(), "started_at": now(),
              "device": recipe.device, "gpu_selection": os.environ.get("CUDA_VISIBLE_DEVICES")}
    def update(**fields):
        status.update(fields, updated_at=now(), wall_seconds=round(time.monotonic() - wall_start, 1))
        if device.type == "cuda" and torch.cuda.is_initialized():
            status.update(peak_cuda_allocated_mib=round(torch.cuda.max_memory_allocated(device) / 2**20, 1),
                          peak_cuda_reserved_mib=round(torch.cuda.max_memory_reserved(device) / 2**20, 1))
        write_json(status_path, status)

    def log(message: str):
        print(message, flush=True)
        with (run_dir / "train.log").open("a") as stream:
            stream.write(f"{now()} {message}\n")

    update()
    try:
        if min(recipe.epochs, recipe.batch_size, recipe.eval_every) < 1 or recipe.workers < 0:
            raise ValueError("epochs, batch_size and eval_every must be positive; workers must be non-negative")
        if satellite == "wv3" and recipe.augmentation != "none":
            raise ValueError("WV3 requires --augmentation none")
        if resume and final_only:
            raise ValueError("Resume requires scoring every epoch")
        if recipe.augmentation not in {"none", "d4"}:
            raise ValueError("Unsupported augmentation")
        if not 0 <= recipe.eta_min <= recipe.lr or min(recipe.lr, recipe.clip_norm) <= 0:
            raise ValueError("Invalid learning rate schedule or gradient clipping")
        initialize(recipe.seed, device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        dataset = Patches(spec.root / "train128", spec.train_images, recipe.augmentation,
                          recipe.seed, cache=recipe.workers == 0)
        val_data = Patches(spec.root / "test128", spec.test_images, cache=True)
        loader = DataLoader(dataset, batch_size=recipe.batch_size, shuffle=False,
                            num_workers=recipe.workers, pin_memory=device.type == "cuda",
                            generator=torch.Generator().manual_seed(recipe.seed))
        val_loader = DataLoader(val_data, batch_size=4, shuffle=False, num_workers=0)
        model = (model_factory or (lambda: build_model(model_name)))().to(device)
        parameters = sum(p.numel() for p in model.parameters())
        optimizer_class = {"adamw": torch.optim.AdamW, "adam": torch.optim.Adam}[recipe.optimizer]
        optimizer = optimizer_class(model.parameters(), lr=recipe.lr, weight_decay=recipe.weight_decay)
        data = dict(root=str(spec.root), train_images=spec.train_images, test_images=spec.test_images,
                    train_order_sha256=dataset_digest(dataset), test_order_sha256=dataset_digest(val_data))
        origin = restore_main(resume, satellite, model_name, model, optimizer, recipe, data) if resume else None
        start = origin["start_epoch"] if origin else 0
        end = start + recipe.epochs
        # The last continued epoch uses eta_min. A single step uses the starting rate.
        period = max(1, recipe.epochs - 1) if resume else recipe.epochs
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=period, eta_min=recipe.eta_min)
        loss_fn = training_loss or {"l1": F.l1_loss, "mse": F.mse_loss,
                                    "charbonnier": _charbonnier}[recipe.loss]
        (run_dir / "train_order.txt").write_text("\n".join(dataset.names) + "\n")
        (run_dir / "test_order.txt").write_text("\n".join(val_data.names) + "\n")
        write_json(run_dir / "recipe.json", {"model": model_name, "recipe": asdict(recipe),
                   "dataset": satellite, "data": data, "resume": origin,
                   "parameter_count": parameters, "software": software_versions(),
                   "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                   "source": metadata or {}, "final_only": final_only})
        best_psnr = -math.inf
        best_epoch = None
        update(state="training", parameters=parameters, steps_per_epoch=len(loader), dataset=satellite,
               total_steps=len(loader) * end, epoch=start, epochs=end, resume_from_epoch=start or None)
        log(f"model={model_name} params={parameters:,} train={len(dataset)} test={len(val_data)} "
            f"steps/epoch={len(loader)} device={device} augmentation={recipe.augmentation}")
        next_update = time.monotonic() + 10
        last_path = checkpoint_dir / "last.pth"
        best_path = checkpoint_dir / "bestPSNR.pth"
        for epoch in range(start + 1, end + 1):
            epoch_started = time.monotonic()
            lr = optimizer.param_groups[0]["lr"]
            model.train()
            dataset.epoch = epoch
            total = torch.zeros((), dtype=torch.float64, device=device)
            for step, (target, lms, pan, bms, _) in enumerate(loader, 1):
                target, lms, pan, bms = [item.to(device, non_blocking=True)
                                         for item in (target, lms, pan, bms)]
                optimizer.zero_grad(set_to_none=True)
                prediction = validate_prediction(model(lms, bms, pan), target)
                loss = loss_fn(prediction, target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), recipe.clip_norm, error_if_nonfinite=True)
                optimizer.step()
                total += loss.detach().double() * target.shape[0]
                if time.monotonic() >= next_update:
                    update(state="training", active_epoch=epoch, batch=step,
                           global_step=(epoch - 1) * len(loader) + step,
                           running_loss=round(float(loss.detach()), 7))
                    next_update = time.monotonic() + 10
            if not resume or epoch < end:
                scheduler.step()
            train_loss = float(total / len(dataset))
            if not math.isfinite(train_loss):
                raise RuntimeError("Non-finite training loss")
            record = {"epoch": epoch, "global_step": epoch * len(loader), "learning_rate": lr,
                      "loss": train_loss, "seconds": round(time.monotonic() - epoch_started, 2)}
            checkpoint = {"net": model.state_dict(), "model": model_name, "epoch": epoch, "dataset": satellite,
                          "recipe": asdict(recipe), "global_step": record["global_step"],
                          "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()}
            if not final_only and (resume or epoch == 1 or epoch % recipe.eval_every == 0 or epoch == end):
                update(state="validating", active_epoch=epoch, global_step=record["global_step"])
                psnr = validation_psnr(model, val_loader, device)
                if not math.isfinite(psnr):
                    raise RuntimeError("Non-finite validation PSNR")
                record["val_psnr_float"] = psnr
                if not resume and psnr > best_psnr:
                    best_psnr, best_epoch = psnr, epoch
                    save_checkpoint(best_path, checkpoint)
            if resume:
                epoch_path = checkpoint_dir / f"epoch_{epoch:04d}.pth"
                save_checkpoint(epoch_path, checkpoint)
                if epoch == end:
                    shutil.copyfile(epoch_path, last_path)
            else:
                save_checkpoint(last_path, checkpoint)
            with (run_dir / "epochs.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            val_text = f" val_psnr={record['val_psnr_float']:.4f}" if "val_psnr_float" in record else ""
            log(f"epoch={epoch}/{end} steps={record['global_step']} loss={train_loss:.7f}"
                f"{val_text} seconds={record['seconds']:.2f}")
            update(state="training", epoch=epoch, global_step=record["global_step"], loss=train_loss,
                   best_epoch=best_epoch, best_val_psnr_float=best_psnr if best_epoch else None)

        chosen = last_path if final_only else best_path
        del checkpoint, optimizer, scheduler, model
        update(state="scoring")
        if resume:
            # Score after training so formal evaluation never changes training RNG or cuDNN flags.
            for epoch in range(start + 1, end + 1):
                update(active_epoch=epoch, scored_epochs=epoch - start - 1)
                path = checkpoint_dir / f"epoch_{epoch:04d}.pth"
                out = run_dir / "epoch_scores" / path.stem
                score = evaluate(spec, model_name, path, out, device=str(device), model_factory=model_factory)
                with (run_dir / "resume_scores.jsonl").open("a") as stream:
                    stream.write(json.dumps(dict(epoch=epoch, checkpoint=str(path.relative_to(run_dir)),
                                 sha256=sha256(path), metrics=score["metrics"], images=score["images"])) + "\n")
                psnr = score["metrics"]["psnr"]
                log(f"NewPan epoch={epoch} psnr={psnr:.6f}")
                if psnr > best_psnr:
                    best_psnr, best_epoch, result = psnr, epoch, score
                    shutil.copyfile(path, best_path)
                update(best_epoch=best_epoch, best_newpan_psnr=best_psnr, scored_epochs=epoch - start)
            (run_dir / "score").symlink_to(f"epoch_scores/epoch_{best_epoch:04d}", target_is_directory=True)
        else:
            result = evaluate(spec, model_name, chosen, run_dir / "score", device=str(device),
                              model_factory=model_factory)
        result["checkpoint"] = chosen.name
        result["checkpoint_epoch"] = recipe.epochs if final_only else best_epoch
        result["parameters"] = parameters
        metrics = " ".join(f"{name}={value:.6f}" for name, value in result["metrics"].items())
        log(f"NewPan images={result['images']} {metrics}")
        write_json(run_dir / "result.json", result)
        (run_dir / "COMPLETE").write_text(now() + "\n")
        update(state="complete", newpan=result["metrics"], evaluated_images=result["images"])
        return result
    except (Exception, KeyboardInterrupt) as error:
        update(state="failed", error=f"{type(error).__name__}: {error}")
        log(status["error"])
        raise
