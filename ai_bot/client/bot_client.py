import asyncio
import logging
import os
import sys
import time
import random
import re
from typing import Any, Dict, Optional, AsyncIterator

# Resolve proto import path (project_root/proto)
CURRENT_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
PROTO_DIR = os.path.join(PROJECT_ROOT, "proto")
if PROTO_DIR not in sys.path:
    sys.path.insert(0, PROTO_DIR)

import grpc  # type: ignore

# Generated from proto/arena.proto (make sure you've run proto/generate.py)
import arena_pb2  # type: ignore
import arena_pb2_grpc  # type: ignore

logger = logging.getLogger("ai_bot.client.bot_client")


def _alnum_only(name: str, fallback: str = "bot") -> str:
    """Keep only [a-zA-Z0-9]; some servers reject '-', '_' etc."""
    name = (name or "").strip()
    name = re.sub(r"[^a-zA-Z0-9]", "", name)
    return name or fallback


def _rand_base36(nchars: int = 12) -> str:
    alphabet = "0123456789abcdefghijklmnopqrstuvwxyz"
    return "".join(random.choice(alphabet) for _ in range(max(1, nchars)))


def _compact_uid() -> str:
    """Short alnum uid: <time%1e6 base36><pid%1e5 base36><rand6>"""
    def b36(n: int) -> str:
        if n <= 0: return "0"
        s = ""; chars = "0123456789abcdefghijklmnopqrstuvwxyz"
        while n:
            n, r = divmod(n, 36)
            s = chars[r] + s
        return s
    t = int(time.time()) % 1_000_000
    pid = os.getpid() % 100_000
    return f"{b36(t)}{b36(pid)}{_rand_base36(6)}"


class BotClient:
    """
    gRPC bot client for ArenaBattleService with RPCs:
      - RegisterBot(BotRegistration) -> RegistrationResponse
      - PlayGame(stream Action) <-> (stream Observation)   [bidirectional streaming]
      - SendEvent(GameEvent) -> GameEvent                  [unused here]
      - GetStats(BotRegistration) -> GameStats             [unused here]
    """

    def __init__(self, server_addr: str, bot_name: str, model: Any, bot_id: Optional[int] = None):
        self.server_addr = server_addr
        self.bot_name = bot_name
        self.model = model
        self._explicit_bot_id = bot_id  # may be ignored if proto lacks this field

        self._channel: Optional[grpc.aio.Channel] = None
        self._stub: Optional[arena_pb2_grpc.ArenaBattleServiceStub] = None
        self._bot_id: Optional[int] = None  # from RegistrationResponse.bot_id

        # internal queue that feeds the PlayGame request-stream with Action messages
        self._action_q: "asyncio.Queue[arena_pb2.Action]" = asyncio.Queue()

    async def connect_and_play(self, host: str, port: int) -> None:
        addr = f"{host}:{port}"
        logger.info(f"Connecting to server at {addr} ...")
        self._channel = grpc.aio.insecure_channel(addr)
        self._stub = arena_pb2_grpc.ArenaBattleServiceStub(self._channel)

        # 1) Register (robust collision handling with optional explicit id)
        await self._register()

        # 2) Start the bidi stream: provide an async generator of Action messages,
        #    and iterate over incoming Observation messages.
        async def action_generator() -> AsyncIterator[arena_pb2.Action]:
            while True:
                action = await self._action_q.get()
                yield action

        # Kick off the bidi stream (response-iterator)
        response_stream = self._stub.PlayGame(action_generator())

        # 3) For each Observation, decide an Action and push to queue
        try:
            async for obs_msg in response_stream:
                obs_dict = self._observation_to_dict(obs_msg)
                action_dict = self.model.act(obs_dict)  # your CNN model
                action_msg = self._dict_to_action(action_dict)
                await self._action_q.put(action_msg)
        finally:
            await self._cleanup()

    # ---------------- Registration (robust) ----------------
    async def _sleep_backoff(self, attempt: int):
        await asyncio.sleep(min(0.5 + 0.1 * attempt, 2.0) + random.random() * 0.1)

    async def _try_register(self, candidate: str):
        """Try a single RegisterBot call. Returns (success, message, bot_id)."""
        # Our proto has: BotRegistration { string player_id = 1; string bot_name = 2; }
         # Always send a non-empty player_id. If --bot-id was given, use it as the player_id.
        player_id = (
             str(self._explicit_bot_id).strip()
             if self._explicit_bot_id is not None
             else candidate
         )
        if not player_id:
             # last-resort unique string
             player_id = candidate or _compact_uid()[:24]
        req = arena_pb2.BotRegistration(player_id=player_id, bot_name=candidate)

        resp = await self._stub.RegisterBot(req)
        success = bool(getattr(resp, "success", True))
        message = str(getattr(resp, "message", ""))
        bot_id = getattr(resp, "bot_id", None)
        return success, message, bot_id

    async def _register(self) -> None:
        """Register with the server; try numeric, then fully-random alnum names; support explicit bot_id."""
        assert self._stub is not None

        base = _alnum_only(self.bot_name, fallback="bot")[:24]

        # Phase 0: if explicit id is provided, try base once first
        if self._explicit_bot_id is not None:
            success, message, bot_id = await self._try_register(base)
            if success:
                self.bot_name, self._bot_id = base, bot_id
                logger.info(f"Registered bot '{self.bot_name}' (bot_id={self._bot_id}) via explicit ID")
                return
            if not any(k in message.lower() for k in ("already", "exist", "duplicate", "in use")):
                raise RuntimeError(f"Registration failed: {message}")

        # Phase 1: quick numeric suffix attempts
        candidate = base
        for attempt in range(1, 8):
            success, message, bot_id = await self._try_register(candidate)
            if success:
                self.bot_name, self._bot_id = candidate, bot_id
                logger.info(f"Registered bot '{self.bot_name}' (bot_id={self._bot_id})")
                return

            lower_msg = message.lower()
            if any(k in lower_msg for k in ("already", "exist", "duplicate", "in use")):
                candidate = f"{base}{attempt}"[:32]
                await self._sleep_backoff(attempt)
                continue

            raise RuntimeError(f"Registration failed: {message}")

        # Phase 2: fully-random alphanumeric names (replace base entirely)
        for attempt in range(1, 33):
            candidate = _rand_base36(16 if attempt <= 16 else 24)
            success, message, bot_id = await self._try_register(candidate)
            if success:
                self.bot_name, self._bot_id = candidate, bot_id
                logger.info(f"Registered bot '{self.bot_name}' (bot_id={self._bot_id})")
                return

            lower_msg = message.lower()
            if any(k in lower_msg for k in ("already", "exist", "duplicate", "in use")):
                await self._sleep_backoff(attempt)
                continue

            raise RuntimeError(f"Registration failed: {message}")

        # Phase 3: compact UID (time+pid+rand)
        for attempt in range(1, 17):
            candidate = _compact_uid()[:24]
            success, message, bot_id = await self._try_register(candidate)
            if success:
                self.bot_name, self._bot_id = candidate, bot_id
                logger.info(f"Registered bot '{self.bot_name}' (bot_id={self._bot_id})")
                return

            lower_msg = message.lower()
            if any(k in lower_msg for k in ("already", "exist", "duplicate", "in use")):
                await self._sleep_backoff(attempt)
                continue

            raise RuntimeError(f"Registration failed: {message}")

        raise RuntimeError(
            f"Could not acquire a unique bot name (base='{base}'). "
            "Server keeps reporting collisions even with randomized alphanumeric variants."
        )

    async def _cleanup(self) -> None:
        if self._channel is not None:
            await self._channel.close()
        logger.info("Disconnected.")

    # ---------- Conversions ----------
    def _observation_to_dict(self, obs: arena_pb2.Observation) -> Dict[str, Any]:
        """Convert Observation to the dict expected by CNNModel."""
        def get(obj, path, default=None):
            cur = obj
            for p in path.split("."):
                if not hasattr(cur, p):
                    return default
                cur = getattr(cur, p)
            return cur

        return {
            "tick": int(get(obs, "tick", 0)),
            "self_pos": {
                "x": float(get(obs, "self_pos.x", 0.0)),
                "y": float(get(obs, "self_pos.y", 0.0)),
            },
            "self_hp": float(get(obs, "self_hp", 0.0)),
            "enemy_pos": (
                {
                    "x": float(get(obs, "enemy_pos.x", 0.0)),
                    "y": float(get(obs, "enemy_pos.y", 0.0)),
                }
                if hasattr(obs, "enemy_pos") else None
            ),
            "arena": {
                "w": float(get(obs, "arena_width", 0.0)),
                "h": float(get(obs, "arena_height", 0.0)),
            },
        }

    def _dict_to_action(self, a: Dict[str, Any]) -> arena_pb2.Action:
        """Map model action dict to Action(thrust:Vec2, aim_angle:float, fire:bool)."""
        thrust_x = float(a.get("move_x", a.get("thrust_x", 0.0)))
        thrust_y = float(a.get("move_y", a.get("thrust_y", 0.0)))
        aim_angle = float(a.get("aim_angle", 0.0))
        fire = bool(a.get("fire", False))
        return arena_pb2.Action(
            thrust=arena_pb2.Vec2(x=thrust_x, y=thrust_y),
            aim_angle=aim_angle,
            fire=fire,
        )
