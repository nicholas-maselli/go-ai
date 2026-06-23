# Go AI

A small monorepo for building a Go game and AI system with:

- `apps/game`: a Python Go engine and JSON API
- `apps/training`: neural-network training experiments
- `apps/web`: a Next.js frontend for playing in the browser

## Why This Structure

The repo started as a single Python app, but splitting it into a monorepo makes the boundaries cleaner:

- the Go rules and AI stay in Python where experimentation is easy
- the web app can grow independently with a better frontend toolchain
- future additions like training jobs, bots, or analysis tools fit naturally

## Project Layout

```text
apps/
  game/
    pyproject.toml
    src/go_ai/
    tests/
  training/
    pyproject.toml
    src/go_ai_training/
    tests/
  web/
    app/
    package.json
package.json
README.md
```

## Running The Backend

From the repo root:

```bash
uv run --project apps/game python -m go_ai.server
```

The Python API runs on `http://127.0.0.1:8000`.

To play against the trained neural checkpoint instead of the heuristic bot, run
the backend from the training project so the model dependencies are available:

```bash
uv run --project apps/training python -m go_ai.server
```

## Running The Web App

Install frontend dependencies once:

```bash
bun install
```

Then start the Next.js app:

```bash
bun run dev:web
```

Open `http://127.0.0.1:3000`.

The web app expects the Python API at `http://127.0.0.1:8000` by default. You can override it with:

```bash
NEXT_PUBLIC_GO_API_BASE_URL=http://127.0.0.1:8000
```

On Windows PowerShell:

```powershell
$env:NEXT_PUBLIC_GO_API_BASE_URL = "http://127.0.0.1:8000"
```

## Testing The Python App

```bash
uv run --project apps/game python -m unittest discover -s apps/game/tests
```

## First Neural Step

The first neural-network milestone now lives in `apps/training`.

It does three things:

- encodes Go positions into tensors
- defines a tiny CNN policy model
- runs a demo forward pass that scores moves
- generates heuristic training data
- trains a small supervised policy model

Run the demo with:

```bash
uv run --project apps/training go-ai-policy-demo
```

Run the training-package tests with:

```bash
uv run --project apps/training python -m unittest discover -s apps/training/tests
```

Generate a first policy dataset with:

```bash
uv run --project apps/training go-ai-generate-policy-data
```

Train the tiny policy model with:

```bash
uv run --project apps/training go-ai-train-policy
```

## Notes

- The AI is intentionally simple and readable, not a strong competitive engine yet.
- The backend keeps a single in-memory game state per running process.
- The Next.js board is designed to scale much more naturally across laptop and mobile layouts.
- The neural package is intentionally tiny for now so the learning path stays approachable.
- In the UI you can choose either `Heuristic AI` or `Neural AI (9x9)` when starting a game.
