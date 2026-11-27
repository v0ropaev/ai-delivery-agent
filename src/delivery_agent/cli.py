"""Командная строка: бот, локальный чат без Telegram, экспорт журнала, оценка качества, синтетическая история."""

from __future__ import annotations

import argparse
import asyncio
import logging
import re

from .agent import Agent, Incoming
from .models import Outgoing


def _plain(html: str) -> str:
    return re.sub(r"<[^>]+>", "", html).replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")


async def chat() -> None:
    """Локальная имитация Telegram-чата: кнопки нажимаются командой !N."""
    agent = Agent.from_settings()
    await agent.d.kb.ensure_index()
    buttons: list[str] = []
    counter = 0
    print("Локальный чат с агентом. Текст — сообщение, /команда — команда, !N — нажать кнопку N, Ctrl+D — выход.")
    while True:
        try:
            line = input("\n> ").strip()
        except EOFError:
            return
        if not line:
            continue
        counter += 1
        if line.startswith("!") and line[1:].isdigit():
            idx = int(line[1:]) - 1
            if not 0 <= idx < len(buttons):
                print("нет такой кнопки")
                continue
            inc = Incoming(1, 1, "Демо", "callback", buttons[idx], f"cli:{counter}")
        else:
            inc = Incoming(1, 1, "Демо", "command" if line.startswith("/") else "text", line, f"cli:{counter}")
        buttons = show(await agent.handle(inc))


def show(messages: list[Outgoing]) -> list[str]:
    buttons: list[str] = []
    for out in messages:
        print(f"\n── чат {out.chat_id} ──\n{_plain(out.text)}")
        for row in out.buttons:
            labels = []
            for b in row:
                buttons.append(b.data)
                labels.append(f"[!{len(buttons)} {b.text}]")
            print("  " + "  ".join(labels))
    return buttons


def main() -> None:
    p = argparse.ArgumentParser(prog="delivery-agent")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("bot", help="запустить Telegram-бота")
    sub.add_parser("chat", help="локальный чат без Telegram")
    ex = sub.add_parser("export", help="выгрузить журнал в CSV для дашборда")
    ex.add_argument("--out", default="data/snapshot")
    me = sub.add_parser("metrics", help="посчитать метрики по снимку журнала (то же, что на дашборде)")
    me.add_argument("--real-only", action="store_true", help="без синтетической истории")
    ev = sub.add_parser("eval", help="прогнать оценочный набор")
    ev.add_argument("--only", choices=["intake", "review"], default=None)
    sy = sub.add_parser("synthetic", help="сгенерировать синтетическую историю журнала")
    sy.add_argument("--weeks", type=int, default=6)
    sy.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    if args.cmd != "bot":  # бот настраивает журнал сам (INFO), остальным командам достаточно предупреждений
        logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    if args.cmd == "bot":
        from .bot import run

        run()
    elif args.cmd == "chat":
        asyncio.run(chat())
    elif args.cmd == "export":
        from .metrics import export_snapshot

        export_snapshot(args.out)
    elif args.cmd == "metrics":
        from .metrics import print_report

        print_report(include_synthetic=not args.real_only)
    elif args.cmd == "eval":
        from .evaluation import run_eval

        asyncio.run(run_eval(args.only))
    elif args.cmd == "synthetic":
        from .synthetic import generate

        generate(weeks=args.weeks, seed=args.seed)


if __name__ == "__main__":
    main()
