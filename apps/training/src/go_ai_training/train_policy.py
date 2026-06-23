from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

from .data import PolicyTensorDataset, load_policy_dataset
from .generate_dataset import DEFAULT_DATASET_PATH
from .model import TinyPolicyNetwork, masked_policy_logits


TRAINING_APP_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT_PATH = TRAINING_APP_ROOT / "models" / "policy_9x9_tiny.pt"


@dataclass(frozen=True, slots=True)
class EpochMetrics:
    loss: float
    accuracy: float


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the tiny Go policy network.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--validation-split", type=float, default=0.2)
    parser.add_argument("--output", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    return parser


def run_epoch(
    *,
    model: TinyPolicyNetwork,
    dataloader: DataLoader[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> EpochMetrics:
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    if optimizer is None:
        model.eval()
    else:
        model.train()

    for planes, legal_masks, targets in dataloader:
        planes = planes.to(device)
        legal_masks = legal_masks.to(device)
        targets = targets.to(device)

        if optimizer is not None:
            optimizer.zero_grad()

        with torch.set_grad_enabled(optimizer is not None):
            logits = model(planes)
            masked_logits = masked_policy_logits(logits, legal_masks)
            loss = criterion(masked_logits, targets)

            if optimizer is not None:
                loss.backward()
                optimizer.step()

        predictions = masked_logits.argmax(dim=1)
        total_loss += loss.item() * targets.shape[0]
        total_correct += int((predictions == targets).sum().item())
        total_examples += int(targets.shape[0])

    return EpochMetrics(
        loss=total_loss / total_examples,
        accuracy=total_correct / total_examples,
    )


def main() -> None:
    args = build_parser().parse_args()
    torch.manual_seed(args.seed)

    bundle = load_policy_dataset(args.dataset)
    dataset = PolicyTensorDataset(bundle)

    validation_size = max(1, int(len(dataset) * args.validation_split))
    training_size = len(dataset) - validation_size
    if training_size <= 0:
        raise ValueError("Dataset is too small for the requested validation split.")

    train_dataset, validation_dataset = random_split(
        dataset,
        [training_size, validation_size],
        generator=torch.Generator().manual_seed(args.seed),
    )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    validation_loader = DataLoader(validation_dataset, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyPolicyNetwork(input_planes=bundle.num_planes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    print("Training policy network")
    print("=======================")
    print(f"Dataset: {args.dataset}")
    print(f"Training examples: {training_size}")
    print(f"Validation examples: {validation_size}")
    print(f"Device: {device}")
    print()

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            device=device,
        )
        validation_metrics = run_epoch(
            model=model,
            dataloader=validation_loader,
            optimizer=None,
            device=device,
        )

        print(
            f"Epoch {epoch:02d} | "
            f"train loss={train_metrics.loss:.4f} accuracy={train_metrics.accuracy:.3f} | "
            f"val loss={validation_metrics.loss:.4f} accuracy={validation_metrics.accuracy:.3f}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "board_size": bundle.board_size,
            "num_planes": bundle.num_planes,
        },
        args.output,
    )
    print()
    print(f"Saved checkpoint to: {args.output}")


if __name__ == "__main__":
    main()
