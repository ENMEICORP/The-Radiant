#!/usr/bin/env python3
"""Read-only external UDP telemetry observer for THE RADIANT (--probe-udp).

Pure Python stdlib (zero third-party dependencies, zero disk writes).
Launch THE RADIANT with `--probe-udp 127.0.0.1:9477` and run this observer
in a side terminal to watch live feed health, accepted claims, and exact drop
diagnostics in real time.
"""

import argparse
import collections
import datetime
import json
import socket
import sys

RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
MAGENTA = "\033[95m"
RED = "\033[91m"
CYAN = "\033[96m"


def pct(q14: int) -> str:
    return f"{(q14 * 100.0) / 16384.0:4.1f}%"


def main() -> int:
    ap = argparse.ArgumentParser(description="THE RADIANT live loopback UDP observer")
    ap.add_argument("--host", default="127.0.0.1", help="Loopback bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=9477, help="UDP port (default: 9477)")
    ap.add_argument("--only-drops", action="store_true", help="Display only dropped claims")
    args = ap.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((args.host, args.port))
    print(f"{BOLD}{CYAN}[RADIANT LIVE PROBE] Listening on udp://{args.host}:{args.port} (Ctrl+C to stop){RESET}")
    print(f"{DIM}Launch binary with: --probe-udp {args.host}:{args.port}{RESET}\n", flush=True)

    axis_acc = collections.Counter()
    disp_tot = collections.Counter()

    try:
        while True:
            data, _ = sock.recvfrom(8192)
            now = datetime.datetime.now().strftime("%H:%M:%S")
            try:
                msg = json.loads(data.decode("utf-8", errors="replace"))
            except json.JSONDecodeError:
                continue

            kind = msg.get("kind")
            if kind == "tick":
                scale = "15m" if msg.get("te_fast") else "1w"
                req = 32 if msg.get("te_fast") else 8
                print(
                    f"\n{BOLD}{CYAN}=== [{now}] TICK #{msg.get('tick')} | "
                    f"Feeds {msg.get('feeds_ok')}/{msg.get('feeds_tot')} Blocs {msg.get('blocs')}/6 | "
                    f"raw={msg.get('raw')} acc={msg.get('acc')} syb={msg.get('syb')} "
                    f"ood={msg.get('ood')} noise={msg.get('noise')} byz={msg.get('byz')} | "
                    f"rho={msg.get('rho',0)/16384.0:.2f} BTE={msg.get('te_win')}/{req}({scale}) "
                    f"Vault={msg.get('vault_kb')}KB Coreset={msg.get('coreset')}/128 ==={RESET}"
                )
                bad = msg.get("unhealthy") or []
                if bad:
                    print(f"  {DIM}Unhealthy ({msg.get('unhealthy_n')}): {', '.join(bad)}{RESET}")
                if axis_acc:
                    summary = " ".join(f"{k}:{v}" for k, v in sorted(axis_acc.items()))
                    drops = " ".join(f"{k}:{v}" for k, v in sorted(disp_tot.items()) if k != "ACCEPT")
                    print(f"  {DIM}Session totals -> ACC[{summary}] | OTHER[{drops}]{RESET}")
                sys.stdout.flush()

            elif kind == "claim":
                disp = msg.get("disp", "?")
                axis = msg.get("axis", "?")
                disp_tot[disp] += 1
                if disp == "ACCEPT":
                    axis_acc[axis] += 1
                    if args.only_drops:
                        continue
                    col = GREEN
                elif disp == "SYBIL":
                    if args.only_drops:
                        continue
                    col = CYAN
                elif disp == "DROP_OOD":
                    col = YELLOW
                elif disp.startswith("DROP_NOISE"):
                    col = MAGENTA
                else:
                    col = RED

                shock = msg.get("shock", 0)
                s_tag = f"+{pct(shock)}" if shock > 0 else (f"-{pct(-shock)}" if shock < 0 else " 0.0%")
                print(
                    f"  {col}[{disp:18s}]{RESET} "
                    f"{BOLD}{axis:4s}{RESET} w={pct(msg.get('w',0))} "
                    f"nodes={msg.get('nodes',0):<2d} q={pct(msg.get('qsev',0))}({s_tag}) "
                    f"d={pct(msg.get('dens',0))} su2={pct(msg.get('su2',0))} "
                    f"{DIM}[{msg.get('src','')}]{RESET} {msg.get('text','')}",
                    flush=True,
                )
    except KeyboardInterrupt:
        print(f"\n{CYAN}[RADIANT LIVE PROBE] Stopped cleanly.{RESET}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
