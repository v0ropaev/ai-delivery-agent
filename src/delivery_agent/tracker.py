"""Клиент трекера и репозитория (GitHub — песочница вместо Битрикс24 и GitLab).

Узкие инструменты с чёткими параметрами (лекция 3): получить PR, получить файлы, создать issue,
опубликовать ревью-комментарии. Методов approve/merge здесь нет намеренно: агент не может одобрить
или влить изменения, даже если модель «решит» это сделать — граница полномочий обеспечена кодом.
Репозиторий фиксирован в настройках (allowlist): ссылки на чужие репозитории отклоняются.
"""

from __future__ import annotations

import asyncio
import logging
import random
import re
from dataclasses import dataclass

import httpx

log = logging.getLogger("delivery_agent.tracker")
PR_URL = re.compile(r"https?://github\.com/([\w.-]+/[\w.-]+)/pull/(\d+)")


class TrackerError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


@dataclass
class PullRequest:
    number: int
    title: str
    body: str
    author: str
    head_sha: str
    base: str
    additions: int
    deletions: int
    changed_files: int
    url: str

    @property
    def size(self) -> int:
        return self.additions + self.deletions


@dataclass
class PRFile:
    path: str
    status: str
    additions: int
    deletions: int
    patch: str


def parse_pr_url(url: str, allowed_repo: str) -> int:
    m = PR_URL.search(url.strip())
    if not m:
        raise TrackerError("Это не ссылка на pull request GitHub. Пример: https://github.com/owner/repo/pull/1")
    repo, number = m.group(1), int(m.group(2))
    if repo.lower() != allowed_repo.lower():
        raise TrackerError(f"Агенту разрешено работать только с репозиторием {allowed_repo}.")
    return number


class GitHubTracker:
    def __init__(self, token: str, repo: str, api: str = "https://api.github.com", client: httpx.AsyncClient | None = None):
        self.repo = repo
        self.http = client or httpx.AsyncClient(
            base_url=api,
            timeout=30.0,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "ai-delivery-agent",
            },
        )

    async def _req(self, method: str, path: str, *, retries: int = 4, **kw) -> httpx.Response:
        for attempt in range(1, retries + 1):
            try:
                r = await self.http.request(method, path, **kw)
            except httpx.TransportError as exc:
                if attempt == retries:
                    raise TrackerError(f"GitHub недоступен: {exc}") from exc
                await _sleep(attempt)
                continue
            if r.status_code in (429, 500, 502, 503, 504) or (r.status_code == 403 and "rate limit" in r.text.lower()):
                if attempt == retries:
                    raise TrackerError(f"GitHub {r.status_code}: {r.text[:200]}", r.status_code)
                await _sleep(attempt)
                continue
            if r.status_code >= 400:
                raise TrackerError(f"GitHub {r.status_code}: {r.text[:300]}", r.status_code)
            return r
        raise TrackerError("GitHub: попытки исчерпаны")

    # --- чтение ------------------------------------------------------------
    async def get_pull(self, number: int) -> PullRequest:
        d = (await self._req("GET", f"/repos/{self.repo}/pulls/{number}")).json()
        return PullRequest(
            number=d["number"],
            title=d["title"],
            body=d.get("body") or "",
            author=d["user"]["login"],
            head_sha=d["head"]["sha"],
            base=d["base"]["ref"],
            additions=d["additions"],
            deletions=d["deletions"],
            changed_files=d["changed_files"],
            url=d["html_url"],
        )

    async def get_pull_files(self, number: int) -> list[PRFile]:
        files: list[PRFile] = []
        page = 1
        while True:
            batch = (await self._req("GET", f"/repos/{self.repo}/pulls/{number}/files", params={"per_page": 100, "page": page})).json()
            files += [PRFile(f["filename"], f["status"], f["additions"], f["deletions"], f.get("patch") or "") for f in batch]
            if len(batch) < 100:
                return files
            page += 1

    async def changed_between(self, base_sha: str, head_sha: str) -> set[str]:
        """Файлы, изменённые между двумя коммитами PR (для правила второго раунда)."""
        d = (await self._req("GET", f"/repos/{self.repo}/compare/{base_sha}...{head_sha}")).json()
        return {f["filename"] for f in d.get("files", [])}

    async def get_file(self, path: str, ref: str | None = None) -> str | None:
        try:
            r = await self._req(
                "GET",
                f"/repos/{self.repo}/contents/{path}",
                params={"ref": ref} if ref else None,
                headers={"Accept": "application/vnd.github.raw+json"},
            )
        except TrackerError as exc:
            if exc.status == 404:
                return None
            raise
        return r.text

    async def get_issue(self, number: int) -> dict | None:
        try:
            return (await self._req("GET", f"/repos/{self.repo}/issues/{number}")).json()
        except TrackerError as exc:
            if exc.status == 404:
                return None
            raise

    async def open_load(self) -> dict[str, int]:
        """Загрузка команды: число открытых задач с меткой dev:<login>."""
        load: dict[str, int] = {}
        issues = (await self._req("GET", f"/repos/{self.repo}/issues", params={"state": "open", "per_page": 100})).json()
        for it in issues:
            if "pull_request" in it:
                continue
            for lb in it.get("labels", []):
                name = lb["name"] if isinstance(lb, dict) else lb
                if name.startswith("dev:"):
                    load[name[4:]] = load.get(name[4:], 0) + 1
        return load

    async def find_issue_by_marker(self, marker: str) -> str | None:
        """Идемпотентность: если issue с этим маркером уже создан (например, до сбоя), не создаём второй."""
        issues = (
            await self._req("GET", f"/repos/{self.repo}/issues", params={"state": "all", "labels": "source:agent", "per_page": 100})
        ).json()
        for it in issues:
            if marker in (it.get("body") or ""):
                return it["html_url"]
        return None

    # --- запись ------------------------------------------------------------
    async def create_issue(self, title: str, body: str, labels: list[str], marker: str) -> str:
        existing = await self.find_issue_by_marker(marker)
        if existing:
            log.info("issue с маркером %s уже существует: %s", marker, existing)
            return existing
        d = (
            await self._req(
                "POST",
                f"/repos/{self.repo}/issues",
                json={"title": title[:250], "body": f"{body}\n\n<!-- {marker} -->", "labels": labels},
            )
        ).json()
        return d["html_url"]

    async def update_issue_body(self, url: str, body: str) -> None:
        number = int(url.rstrip("/").rsplit("/", 1)[-1])
        await self._req("PATCH", f"/repos/{self.repo}/issues/{number}", json={"body": body})

    async def post_review(self, number: int, commit_id: str, body: str, comments: list[dict]) -> str:
        """Ревью-комментарии с привязкой к строкам. Только event=COMMENT: агент не ставит approve/request changes."""
        payload = {"commit_id": commit_id, "body": body, "event": "COMMENT", "comments": comments}
        try:
            d = (await self._req("POST", f"/repos/{self.repo}/pulls/{number}/reviews", json=payload)).json()
        except TrackerError as exc:
            if exc.status != 422 or not comments:
                raise
            # Строка не попала в дифф: публикуем всё одним общим комментарием, ничего не теряя.
            log.warning("422 на построчных комментариях, публикую общим ревью")
            extra = "\n\n".join(f"**{c['path']}:{c.get('line', '')}**\n{c['body']}" for c in comments)
            payload = {"commit_id": commit_id, "body": f"{body}\n\n{extra}", "event": "COMMENT"}
            d = (await self._req("POST", f"/repos/{self.repo}/pulls/{number}/reviews", json=payload)).json()
        return d.get("html_url", "")

    async def comment(self, number: int, body: str) -> str:
        d = (await self._req("POST", f"/repos/{self.repo}/issues/{number}/comments", json={"body": body})).json()
        return d.get("html_url", "")


async def _sleep(attempt: int) -> None:
    await asyncio.sleep(min(15.0, 1.0 * 2 ** (attempt - 1)) + random.uniform(0, 0.4))
