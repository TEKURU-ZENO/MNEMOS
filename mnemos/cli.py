from __future__ import annotations

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="mnemos")
    commands = parser.add_subparsers(dest="command", required=True)
    speed = commands.add_parser("speed", help="measure how fast this machine runs the experiments")
    speed.add_argument("part", choices=("memory", "extraction"))
    room = commands.add_parser("headroom", help="measure how much a learned policy could gain (gate G1)")
    room.add_argument("--split", choices=("train", "dev"), default="dev")
    room.add_argument("--first", type=int, default=300)
    room.add_argument("--count", type=int, default=100)
    room.add_argument("--out", type=Path, default=Path("results/g1"))
    pilot = commands.add_parser("pilot", help="train the controller three ways and compare (G2 pilot)")
    pilot.add_argument("--rounds", type=int, required=True)
    pilot.add_argument("--out", type=Path, default=Path("results/g2-pilot"))
    longer = commands.add_parser("longer", help="train sequential and joint four times longer (carries on if interrupted)")
    longer.add_argument("--out", type=Path, default=Path("results/g2-longer"))
    attempt = commands.add_parser("attempt", help="the single attempt to beat the simple rules (carries on if interrupted)")
    attempt.add_argument("--out", type=Path, default=Path("results/g2-attempt"))
    joint = commands.add_parser("joint", help="compare joint, sequential and separate training (carries on if interrupted)")
    joint.add_argument("--out", type=Path, default=Path("results/g2-joint"))
    joint.add_argument("--hours", type=float, default=12, help="pause without a verdict after this many hours of training")
    args = parser.parse_args(argv)
    if args.command == "speed":
        from .evaluation.speed import extraction_speed, memory_speed
        {"memory": memory_speed, "extraction": extraction_speed}[args.part]()
    if args.command == "headroom":
        from .evaluation.headroom import run
        run(args.out, args.split, args.first, args.count)
    if args.command == "pilot":
        from .evaluation.pilot import run as run_pilot
        run_pilot(args.out, args.rounds)
    if args.command == "longer":
        from .evaluation.pilot import LONGER, run as run_longer
        run_longer(args.out, **LONGER)
    if args.command == "attempt":
        from .evaluation.attempt import run as run_attempt
        run_attempt(args.out)
    if args.command == "joint":
        from .evaluation.joint import run as run_joint
        run_joint(args.out, hours=args.hours)


if __name__ == "__main__":
    main()
