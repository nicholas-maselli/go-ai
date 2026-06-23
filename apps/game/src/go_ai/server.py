from __future__ import annotations

import argparse
import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .ai import GoAiPlayer
from .game import GameState, IllegalMoveError, Stone
from .neural_policy import DEFAULT_POLICY_CHECKPOINT, AiPlayer, NeuralPolicyPlayer


AI_MODE_HEURISTIC = "heuristic"
AI_MODE_NEURAL = "neural"
SUPPORTED_AI_MODES = (AI_MODE_HEURISTIC, AI_MODE_NEURAL)


class GameController:
    def __init__(self, model_path: Path = DEFAULT_POLICY_CHECKPOINT) -> None:
        self._lock = threading.Lock()
        self.game = GameState(size=9)
        self.human_color = Stone.BLACK
        self.ai_enabled = True
        self.ai_mode = AI_MODE_HEURISTIC
        self.model_path = model_path
        self.ai_player: AiPlayer = GoAiPlayer(color=Stone.WHITE)

    def get_state(self) -> dict[str, object]:
        with self._lock:
            state = self.game.to_dict()
            state["human_color"] = self.human_color.label
            state["ai_enabled"] = self.ai_enabled
            state["ai_mode"] = self.ai_mode
            state["available_ai_modes"] = list(SUPPORTED_AI_MODES)
            state["message"] = self._message_for_state()
            return state

    def new_game(
        self,
        board_size: int,
        human_color: str,
        ai_enabled: bool,
        ai_mode: str,
    ) -> dict[str, object]:
        with self._lock:
            self.game = GameState(size=board_size)
            if human_color not in {"black", "white"}:
                raise IllegalMoveError("Human color must be 'black' or 'white'.")
            if ai_mode not in SUPPORTED_AI_MODES:
                raise IllegalMoveError(
                    f"AI mode must be one of: {', '.join(SUPPORTED_AI_MODES)}."
                )
            self.human_color = Stone.BLACK if human_color == "black" else Stone.WHITE
            self.ai_enabled = ai_enabled
            self.ai_mode = ai_mode
            ai_color = self.human_color.opponent
            self.ai_player = self._build_ai_player(ai_color)

            if self.ai_enabled and self.game.next_player != self.human_color:
                self._play_ai_turn()

            return self._state_payload()

    def play_human_move(self, row: int, col: int) -> dict[str, object]:
        with self._lock:
            self._ensure_human_turn()
            self.game.play_move(row, col)
            if self.ai_enabled:
                self._play_ai_turn()
            return self._state_payload()

    def pass_turn(self) -> dict[str, object]:
        with self._lock:
            self._ensure_human_turn()
            self.game.pass_turn()
            if self.ai_enabled and not self.game.game_over:
                self._play_ai_turn()
            return self._state_payload()

    def _ensure_human_turn(self) -> None:
        if self.game.game_over:
            raise IllegalMoveError("The game is already over.")
        if self.ai_enabled and self.game.next_player != self.human_color:
            raise IllegalMoveError("It is not the human player's turn.")

    def _play_ai_turn(self) -> None:
        while self.ai_enabled and not self.game.game_over and self.game.next_player != self.human_color:
            move = self.ai_player.select_move(self.game)
            if move.is_pass:
                self.game.pass_turn()
            else:
                self.game.play_move(move.row, move.col)

    def _state_payload(self) -> dict[str, object]:
        payload = self.game.to_dict()
        payload["human_color"] = self.human_color.label
        payload["ai_enabled"] = self.ai_enabled
        payload["ai_mode"] = self.ai_mode
        payload["available_ai_modes"] = list(SUPPORTED_AI_MODES)
        payload["message"] = self._message_for_state()
        return payload

    def _build_ai_player(self, ai_color: Stone) -> AiPlayer:
        if not self.ai_enabled or self.ai_mode == AI_MODE_HEURISTIC:
            return GoAiPlayer(color=ai_color)
        if self.ai_mode == AI_MODE_NEURAL:
            return NeuralPolicyPlayer(checkpoint_path=self.model_path)
        raise IllegalMoveError(f"Unsupported AI mode: {self.ai_mode}")

    def _message_for_state(self) -> str:
        if self.game.game_over:
            score = self.game.score_game()
            if score.winner == "tie":
                return "Game over. The result is a tie."
            if score.winner == "black":
                return f"Game over. Black wins {score.black_score:.1f} to {score.white_score:.1f}."
            return f"Game over. White wins {score.white_score:.1f} to {score.black_score:.1f}."

        if self.ai_enabled:
            if self.game.next_player == self.human_color:
                return f"Your turn as {self.human_color.label} against {self.ai_mode} AI."
            return f"{self.ai_mode.title()} AI is thinking."
        return f"{self.game.next_player.label.title()} to move."


class GoRequestHandler(BaseHTTPRequestHandler):
    server_version = "GoAIServer/0.1"

    @property
    def controller(self) -> GameController:
        return self.server.controller  # type: ignore[attr-defined]

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self._write_cors_headers()
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in {"/", "/api", "/api/health"}:
            self._write_json(
                HTTPStatus.OK,
                {
                    "service": "go-ai-api",
                    "status": "ok",
                },
            )
            return
        if path == "/api/state":
            self._write_json(HTTPStatus.OK, self.controller.get_state())
            return

        self._write_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            payload = self._read_json_body()
            if path == "/api/new-game":
                state = self.controller.new_game(
                    board_size=int(payload.get("board_size", 9)),
                    human_color=str(payload.get("human_color", "black")).lower(),
                    ai_enabled=bool(payload.get("ai_enabled", True)),
                    ai_mode=str(payload.get("ai_mode", AI_MODE_HEURISTIC)).lower(),
                )
                self._write_json(HTTPStatus.OK, state)
                return
            if path == "/api/move":
                state = self.controller.play_human_move(
                    row=int(payload["row"]),
                    col=int(payload["col"]),
                )
                self._write_json(HTTPStatus.OK, state)
                return
            if path == "/api/pass":
                self._write_json(HTTPStatus.OK, self.controller.pass_turn())
                return
            self._write_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
        except IllegalMoveError as exc:
            self._write_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except (KeyError, TypeError, ValueError) as exc:
            self._write_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid request: {exc}"})

    def _read_json_body(self) -> dict[str, object]:
        content_length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(content_length) if content_length else b"{}"
        if not raw:
            return {}
        return json.loads(raw.decode("utf-8"))

    def _write_json(self, status: HTTPStatus, payload: dict[str, object]) -> None:
        encoded = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self._write_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _write_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Vary", "Origin")

    def log_message(self, format: str, *args: object) -> None:
        return


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the local Go AI JSON API server.")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind to.")
    parser.add_argument("--port", default=8000, type=int, help="Port to listen on.")
    parser.add_argument(
        "--model-path",
        default=str(DEFAULT_POLICY_CHECKPOINT),
        help="Path to a trained neural policy checkpoint.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    server = ThreadingHTTPServer((args.host, args.port), GoRequestHandler)
    server.controller = GameController(model_path=Path(args.model_path))  # type: ignore[attr-defined]
    print(f"Serving Go AI API on http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
