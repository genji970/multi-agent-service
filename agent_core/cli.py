import argparse
import asyncio
import os

from dotenv import load_dotenv

from .team import execute, fresh, make_gateway


async def main():
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("goal")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    gateway = make_gateway("", model) if args.live else None
    run = fresh(args.goal, "live" if gateway else "demo", model)
    try:
        await execute(run, gateway=gateway)
        if run["error"]:
            raise SystemExit(run["error"])
        print(run["result"])
        print(run["status"], run["tokens"], "tokens")
        if run["status"] == "needs_review":
            print(run["review"]["feedback"])
    finally:
        if gateway:
            await gateway.close()


if __name__ == "__main__":
    asyncio.run(main())
