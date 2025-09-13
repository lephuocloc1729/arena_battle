import asyncio
import logging
import argparse
import sys
from pathlib import Path

# Make project root importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_bot.models import CNNModel
from ai_bot.models.safe_wrapper import SafePolicyAdapter
from ai_bot.client.bot_client import BotClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)
logger = logging.getLogger("ai_bot.main")


def build_model(weights_path: str | None):
    if CNNModel is None:
        raise RuntimeError("CNNModel not found. Ensure ai_bot/models/cnn_model.py exists.")
    base_model = CNNModel()
    model = SafePolicyAdapter(
        base_model,
        default_reposition_steps=30,
        default_retreat_hp_threshold=0.3,
    )
    if weights_path:
        logger.info(f"Loading CNN weights from: {weights_path}")
        try:
            model.load_weights(weights_path)
        except Exception as e:
            logger.warning(f"Failed to load weights ({weights_path}): {e}")
    return model


async def run_bot(host: str, port: int, bot_id: int | None, bot_name: str, weights: str | None):
    model = build_model(weights)
    client = BotClient(
        server_addr=f"{host}:{port}",
        bot_name=bot_name,
        model=model,
        bot_id=bot_id,  # pass explicit id if provided
    )
    await client.connect_and_play(host=host, port=port)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Arena CNN Bot")
    parser.add_argument("--host", default="127.0.0.1", help="Game server host")
    parser.add_argument("--port", default=50051, type=int, help="Game server port")
    parser.add_argument("--bot-name", default="cnn-bot", help="Bot display name")
    parser.add_argument("--weights", default=None, help="Optional path to CNN weights")
    parser.add_argument("--bot-id", type=int, default=None, help="Optional explicit bot/player ID")
    return parser.parse_args()


async def main():
    args = parse_args()
    logger.info(f"Starting CNN bot '{args.bot_name}' -> {args.host}:{args.port}")
    try:
        await run_bot(args.host, args.port, args.bot_id, args.bot_name, args.weights)
    except asyncio.CancelledError:
        logger.info("Cancelled.")
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
    except Exception as e:
        logger.exception(f"Unexpected error: {e}")


if __name__ == "__main__":
    asyncio.run(main())
