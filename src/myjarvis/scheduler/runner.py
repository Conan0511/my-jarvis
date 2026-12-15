"""APScheduler background runner for morning_digest and custom cron jobs."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from pydantic_ai.models import Model

from myjarvis.core.config import JarvisConfig, ScheduledJobConfig
from myjarvis.memory.db import Database
from myjarvis.scheduler.digest import generate_morning_digest, run_scheduled_job

logger = logging.getLogger("myjarvis.scheduler")


@dataclass(slots=True)
class ScheduledJobInfo:
    id: str
    name: str
    cron: str
    next_run_time: str | None


class JarvisScheduler:
    """Manages APScheduler cron jobs inside FastAPI lifespan or standalone daemon."""

    def __init__(
        self,
        config: JarvisConfig,
        db: Database,
        *,
        model: Model | None = None,
    ) -> None:
        self.config = config
        self.db = db
        self.model = model
        self._scheduler = AsyncIOScheduler()
        self._cron_map: dict[str, str] = {}
        self._configured = False

    def configure_jobs(self) -> None:
        if self._configured:
            return

        if self.config.scheduler.morning_digest_cron:
            cron_expr = self.config.scheduler.morning_digest_cron
            self._scheduler.add_job(
                self._run_morning_digest,
                trigger=CronTrigger.from_crontab(cron_expr),
                id="morning_digest",
                name="Morning Digest",
                replace_existing=True,
            )
            self._cron_map["morning_digest"] = cron_expr

        for job in self.config.scheduler.jobs:
            if not job.enabled:
                continue
            self._scheduler.add_job(
                self._run_custom_job,
                trigger=CronTrigger.from_crontab(job.cron),
                id=f"job:{job.name}",
                name=job.name,
                args=[job],
                replace_existing=True,
            )
            self._cron_map[f"job:{job.name}"] = job.cron

        self._configured = True

    async def _run_morning_digest(self) -> None:
        try:
            briefing = await generate_morning_digest(
                self.config, self.db, model=self.model
            )
            logger.info("Generated scheduled morning digest #%s", briefing.id)
        except Exception:
            logger.exception("Scheduled morning_digest failed")

    async def _run_custom_job(self, job: ScheduledJobConfig) -> None:
        try:
            briefing = await run_scheduled_job(
                self.config, self.db, job, model=self.model
            )
            logger.info("Ran scheduled job '%s' -> briefing #%s", job.name, briefing.id)
        except Exception:
            logger.exception("Scheduled job '%s' failed", job.name)

    def start(self) -> None:
        if not self.config.scheduler.enabled:
            return
        self.configure_jobs()
        if not self._scheduler.running:
            self._scheduler.start()

    def shutdown(self) -> None:
        if self._scheduler.running:
            self._scheduler.shutdown(wait=False)

    def list_jobs(self) -> list[ScheduledJobInfo]:
        self.configure_jobs()
        items: list[ScheduledJobInfo] = []
        for job in self._scheduler.get_jobs():
            next_run = getattr(job, "next_run_time", None)
            items.append(
                ScheduledJobInfo(
                    id=job.id,
                    name=job.name,
                    cron=self._cron_map.get(job.id, str(job.trigger)),
                    next_run_time=next_run.isoformat() if next_run else None,
                )
            )
        return items
