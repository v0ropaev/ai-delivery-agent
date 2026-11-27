"""Telegram-интерфейс (aiogram 3, long polling). Только транспорт: вся логика — в Agent."""

from __future__ import annotations

import asyncio
import logging
import os

from aiogram import Bot, Dispatcher, F, Router
from aiogram.client.default import DefaultBotProperties
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.enums import ChatAction, ParseMode
from aiogram.exceptions import TelegramBadRequest
from aiogram.types import BotCommand, CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message

from .agent import Agent, Incoming
from .config import get_settings
from .models import Outgoing

log = logging.getLogger("delivery_agent.bot")
LONG_RUNNING = ("ac_ok", "to_lead", "lead_ok", "lead_edit", "hf_ok", "hf_no", "rv_go", "rv_re", "later")


def build_router(agent: Agent, bot: Bot) -> Router:
    router = Router()

    @router.message()
    async def on_message(m: Message) -> None:
        if m.voice or m.video_note or m.audio:
            kind, text = "voice", ""
        elif m.text is None:
            kind, text = "unsupported", ""
        elif m.text.startswith("/"):
            kind, text = "command", m.text
        else:
            kind, text = "text", m.text
        inc = Incoming(m.from_user.id, m.chat.id, m.from_user.full_name, kind, text, f"msg:{m.chat.id}:{m.message_id}")
        if kind == "text" or (kind == "command" and text.startswith("/review")):
            await bot.send_chat_action(m.chat.id, ChatAction.TYPING)
            await bot.send_message(m.chat.id, "Принял, обрабатываю…")
        await deliver(bot, await agent.handle(inc))

    @router.callback_query(F.data)
    async def on_callback(c: CallbackQuery) -> None:
        await c.answer()
        if c.message:
            try:  # убираем кнопки, чтобы не нажать дважды (плюс идемпотентность по id события)
                await c.message.edit_reply_markup(reply_markup=None)
            except TelegramBadRequest:
                pass
        chat_id = c.message.chat.id if c.message else c.from_user.id
        if c.data.split(":")[0] in LONG_RUNNING:
            await bot.send_chat_action(chat_id, ChatAction.TYPING)
        inc = Incoming(c.from_user.id, chat_id, c.from_user.full_name, "callback", c.data, f"cb:{c.id}")
        await deliver(bot, await agent.handle(inc))

    return router


async def deliver(bot: Bot, messages: list[Outgoing]) -> None:
    for out in messages:
        markup = (
            InlineKeyboardMarkup(
                inline_keyboard=[[InlineKeyboardButton(text=b.text, callback_data=b.data) for b in row] for row in out.buttons]
            )
            if out.buttons
            else None
        )
        chunks = _split(out.text)
        for i, chunk in enumerate(chunks):
            kb = markup if i == len(chunks) - 1 else None
            try:
                await bot.send_message(out.chat_id, chunk, reply_markup=kb, disable_web_page_preview=True)
            except TelegramBadRequest as exc:
                log.warning("HTML не принят Telegram (%s), отправляю без разметки", exc)
                await bot.send_message(out.chat_id, chunk, reply_markup=kb, parse_mode=None, disable_web_page_preview=True)


def _split(text: str, limit: int = 3900) -> list[str]:
    if len(text) <= limit:
        return [text]
    parts, cur = [], ""
    for para in text.split("\n\n"):
        if len(cur) + len(para) + 2 > limit and cur:
            parts.append(cur)
            cur = ""
        cur = f"{cur}\n\n{para}" if cur else para
    parts.append(cur)
    return [p[:limit] for p in parts]


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    s = get_settings()
    if not s.telegram_bot_token:
        raise SystemExit("TELEGRAM_BOT_TOKEN не задан в .env")
    agent = Agent.from_settings(s)
    await agent.d.kb.ensure_index()
    proxy = s.telegram_proxy or os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or None
    session = AiohttpSession(proxy=proxy) if proxy else AiohttpSession()
    if proxy:
        log.info("Telegram через прокси %s", proxy.split("@")[-1])
    bot = Bot(s.telegram_bot_token, session=session, default=DefaultBotProperties(parse_mode=ParseMode.HTML))
    await bot.set_my_commands(
        [
            BotCommand(command="help", description="Что умеет агент"),
            BotCommand(command="review", description="Предревью PR: /review <ссылка>"),
            BotCommand(command="status", description="Мои заявки и ревью"),
            BotCommand(command="cancel", description="Отменить заявку"),
            BotCommand(command="role", description="Демо: сменить роль"),
        ]
    )
    dp = Dispatcher()
    dp.include_router(build_router(agent, bot))
    log.info("бот запущен, репозиторий-песочница: %s", s.github_repo)
    await dp.start_polling(bot, handle_as_tasks=True)


def run() -> None:
    asyncio.run(main())
