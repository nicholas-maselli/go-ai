# Go AI Training

This package is the first neural-network step for the Go AI project.

Right now it focuses on three things:

- encoding a `GameState` into tensors
- defining a small convolutional policy network
- running a forward pass that scores Go moves
- generating heuristic self-play policy data
- training a tiny policy network with supervised learning

## Why This Exists

The `apps/game` package knows the rules of Go.

The `apps/training` package is where we start teaching a model to look at those
positions numerically.

That separation is important:

- the game engine stays the source of truth
- the model only consumes encoded board states
- later we can add training loops, self-play, datasets, and evaluation here

## Step 1

The first model is intentionally small:

- input planes describe the board and whose turn it is
- a tiny CNN produces move logits
- the output size is `board_size * board_size + 1`
- the extra output is the `pass` move

## Run The Demo

From the repo root:

```bash
uv run --project apps/training go-ai-policy-demo
```

That will:

1. build a sample 9x9 Go position
2. encode it into tensors
3. run a forward pass through the neural network
4. mask illegal moves
5. print the top predicted moves

## Generate Training Data

The first dataset generator uses the current heuristic Go bot as a teacher.
It creates `(position, target move)` examples from heuristic self-play.

```bash
uv run --project apps/training go-ai-generate-policy-data
```

You can customize it:

```bash
uv run --project apps/training go-ai-generate-policy-data --num-examples 512 --seed 42
```

By default it writes a compressed dataset to:

```text
apps/training/data/generated/heuristic_policy_9x9_256.npz
```

## Train The Policy Model

Once you have a dataset, train the tiny policy network with:

```bash
uv run --project apps/training go-ai-train-policy
```

That script:

1. loads the generated dataset
2. splits it into train and validation sets
3. masks illegal moves
4. optimizes cross-entropy loss
5. saves a checkpoint

The default checkpoint path is:

```text
apps/training/models/policy_9x9_tiny.pt
```

## Run The Tests

```bash
uv run --project apps/training python -m unittest discover -s apps/training/tests
```
