"use client";

import { useEffect, useState } from "react";

type PlayerColor = "black" | "white";
type BoardCell = "B" | "W" | ".";
type AiMode = "heuristic" | "neural";

type GameState = {
  size: number;
  board: BoardCell[][];
  next_player: PlayerColor;
  captures: {
    black: number;
    white: number;
  };
  consecutive_passes: number;
  move_count: number;
  game_over: boolean;
  last_move: {
    row: number;
    col: number;
    is_pass: boolean;
  } | null;
  score: {
    black_score: number;
    white_score: number;
    winner: string;
  };
  human_color: PlayerColor;
  ai_enabled: boolean;
  ai_mode: AiMode;
  available_ai_modes: AiMode[];
  message: string;
};

const API_BASE_URL =
  process.env.NEXT_PUBLIC_GO_API_BASE_URL ?? "http://127.0.0.1:8000";

function starPointsForSize(size: number): Array<[number, number]> {
  if (size === 9) {
    return [
      [2, 2],
      [2, 6],
      [4, 4],
      [6, 2],
      [6, 6],
    ];
  }
  if (size === 13) {
    return [
      [3, 3],
      [3, 6],
      [3, 9],
      [6, 3],
      [6, 6],
      [6, 9],
      [9, 3],
      [9, 6],
      [9, 9],
    ];
  }
  return [
    [3, 3],
    [3, 9],
    [3, 15],
    [9, 3],
    [9, 9],
    [9, 15],
    [15, 3],
    [15, 9],
    [15, 15],
  ];
}

async function apiRequest<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });

  const data = (await response.json()) as T & { error?: string };
  if (!response.ok) {
    throw new Error(data.error ?? "Request failed");
  }

  return data;
}

export function GoApp() {
  const [game, setGame] = useState<GameState | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [boardSize, setBoardSize] = useState(9);
  const [humanColor, setHumanColor] = useState<PlayerColor>("black");
  const [aiEnabled, setAiEnabled] = useState(true);
  const [aiMode, setAiMode] = useState<AiMode>("heuristic");

  useEffect(() => {
    void refreshState();
  }, []);

  async function refreshState() {
    try {
      setError(null);
      const nextGame = await apiRequest<GameState>("/api/state");
      setGame(nextGame);
      setBoardSize(nextGame.size);
      setHumanColor(nextGame.human_color);
      setAiEnabled(nextGame.ai_enabled);
      setAiMode(nextGame.ai_mode);
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Unable to load the game state.",
      );
    }
  }

  async function runAction(action: () => Promise<void>) {
    try {
      setBusy(true);
      setError(null);
      await action();
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Something went wrong.",
      );
    } finally {
      setBusy(false);
    }
  }

  async function startNewGame() {
    await runAction(async () => {
      const nextGame = await apiRequest<GameState>("/api/new-game", {
        method: "POST",
        body: JSON.stringify({
          board_size: boardSize,
          human_color: humanColor,
          ai_enabled: aiEnabled,
          ai_mode: aiMode,
        }),
      });
      setGame(nextGame);
    });
  }

  async function playMove(row: number, col: number) {
    await runAction(async () => {
      const nextGame = await apiRequest<GameState>("/api/move", {
        method: "POST",
        body: JSON.stringify({ row, col }),
      });
      setGame(nextGame);
    });
  }

  async function passTurn() {
    await runAction(async () => {
      const nextGame = await apiRequest<GameState>("/api/pass", {
        method: "POST",
        body: JSON.stringify({}),
      });
      setGame(nextGame);
    });
  }

  const currentTurn = game?.next_player ?? "black";
  const humanTurn = game ? !game.ai_enabled || game.next_player === game.human_color : false;
  const starPoints = starPointsForSize(game?.size ?? boardSize);

  return (
    <main className="page-shell">
      <section className="hero">
        <p className="eyebrow">Python Engine · Next.js UI</p>
        <h1>Go AI</h1>
        <p className="lede">
          A small monorepo for exploring Go rules, local AI play, and a cleaner
          browser interface.
        </p>
      </section>

      <section className="workspace">
        <aside className="panel controls">
          <div className="panel-heading">
            <p className="section-label">Session</p>
            <h2>Game Setup</h2>
          </div>

          <label className="field">
            <span>Board size</span>
            <select
              value={boardSize}
              onChange={(event) => setBoardSize(Number(event.target.value))}
              disabled={busy}
            >
              <option value={9}>9 x 9</option>
              <option value={13}>13 x 13</option>
              <option value={19}>19 x 19</option>
            </select>
          </label>

          <label className="field">
            <span>Your color</span>
            <select
              value={humanColor}
              onChange={(event) => setHumanColor(event.target.value as PlayerColor)}
              disabled={busy}
            >
              <option value="black">Black</option>
              <option value="white">White</option>
            </select>
          </label>

          <label className="field">
            <span>Opponent</span>
            <select
              value={aiMode}
              onChange={(event) => setAiMode(event.target.value as AiMode)}
              disabled={busy || !aiEnabled}
            >
              <option value="heuristic">Heuristic AI</option>
              <option value="neural">Neural AI (9x9)</option>
            </select>
          </label>

          <label className="checkbox">
            <input
              type="checkbox"
              checked={aiEnabled}
              onChange={(event) => setAiEnabled(event.target.checked)}
              disabled={busy}
            />
            <span>Play against AI</span>
          </label>

          <div className="actions">
            <button className="button button-primary" onClick={() => void startNewGame()} disabled={busy}>
              New Game
            </button>
            <button
              className="button button-secondary"
              onClick={() => void passTurn()}
              disabled={busy || !game || game.game_over || !humanTurn}
            >
              Pass
            </button>
          </div>

          <div className="status-card">
            <p className="section-label">Status</p>
            <p className="status-text">
              {error ?? game?.message ?? "Loading game state..."}
            </p>
          </div>
        </aside>

        <section className="panel board-panel">
          <div className="board-header">
            <div>
              <p className="section-label">Current turn</p>
              <h2>{currentTurn[0].toUpperCase() + currentTurn.slice(1)}</h2>
            </div>
            <div className="legend">
              <span>
                <i className="legend-stone stone-black" />
                Black
              </span>
              <span>
                <i className="legend-stone stone-white" />
                White
              </span>
            </div>
          </div>

          <div className="board-viewport">
            <div
              className="board-frame"
              style={{ ["--board-size" as string]: String(game?.size ?? boardSize) }}
            >
              <div className="board-surface">
                <div className="board-lines" aria-hidden="true" />
                <div
                  className="board-points"
                  style={{
                    gridTemplateColumns: `repeat(${game?.size ?? boardSize}, 1fr)`,
                    gridTemplateRows: `repeat(${game?.size ?? boardSize}, 1fr)`,
                  }}
                >
                  {(game?.board ?? []).map((boardRow, row) =>
                    boardRow.map((cell, col) => {
                      const isStarPoint = starPoints.some(
                        ([starRow, starCol]) => starRow === row && starCol === col,
                      );
                      const isLastMove =
                        game?.last_move &&
                        !game.last_move.is_pass &&
                        game.last_move.row === row &&
                        game.last_move.col === col;

                      return (
                        <button
                          key={`${row}-${col}`}
                          type="button"
                          className={`intersection ${isLastMove ? "last-move" : ""}`}
                          aria-label={`Row ${row + 1}, Column ${col + 1}`}
                          disabled={busy || !game || game.game_over || !humanTurn}
                          onClick={() => void playMove(row, col)}
                        >
                          <span className="intersection-core">
                            {isStarPoint && cell === "." ? <span className="star-point" /> : null}
                            {cell === "B" ? <span className="stone stone-black" /> : null}
                            {cell === "W" ? <span className="stone stone-white" /> : null}
                          </span>
                        </button>
                      );
                    }),
                  )}
                </div>
              </div>
            </div>
          </div>
        </section>

        <aside className="panel stats">
          <div className="panel-heading">
            <p className="section-label">Overview</p>
            <h2>Board State</h2>
          </div>

          <div className="metric-grid">
            <article>
              <span>Moves</span>
              <strong>{game?.move_count ?? 0}</strong>
            </article>
            <article>
              <span>Passes</span>
              <strong>{game?.consecutive_passes ?? 0}</strong>
            </article>
            <article>
              <span>Black Captures</span>
              <strong>{game?.captures.black ?? 0}</strong>
            </article>
            <article>
              <span>White Captures</span>
              <strong>{game?.captures.white ?? 0}</strong>
            </article>
          </div>

          <div className="score-card">
            <p className="section-label">Area estimate</p>
            <p>
              Black {game?.score.black_score.toFixed(1) ?? "0.0"} · White{" "}
              {game?.score.white_score.toFixed(1) ?? "6.5"}
            </p>
          </div>

          <p className="footnote">
            Two consecutive passes end the game. White receives komi.
          </p>
        </aside>
      </section>
    </main>
  );
}
