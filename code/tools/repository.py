"""Read-only repositories for challenge CSV, Markdown, and SQLite inputs."""

from __future__ import annotations

import csv
import re
import sqlite3
from datetime import date
from decimal import Decimal
from functools import lru_cache
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Literal

from code.models import (
    ABTestArm,
    Ad,
    AdLimit,
    CampaignBrief,
    Delivery,
    MarketingRequest,
    OutcomeReport,
    Scope,
    SecondaryReport,
    VideoSegment,
)


RequestSource = Literal["scored", "sample"]

DATABASE_TABLES: dict[str, str] = {
    "ab_tests.sqlite": "ab_tests",
    "ad_limits.sqlite": "ad_limits",
    "ads.sqlite": "ads",
    "case_scopes.sqlite": "case_scopes",
    "delivery_report.sqlite": "delivery_report",
    "outcome_reports.sqlite": "outcome_reports",
    "secondary_reports.sqlite": "secondary_reports",
    "video_segment_metrics.sqlite": "video_segment_metrics",
}


class DataIntegrityError(ValueError):
    """Raised when source data violates a required key or relationship."""


def _as_date(value: str | None) -> date | None:
    return date.fromisoformat(value) if value else None


def _as_decimal(value: object | None) -> Decimal | None:
    return Decimal(str(value)) if value is not None else None


def _in_clause(values: tuple[str, ...]) -> str:
    return ",".join("?" for _ in values)


class CampaignRepository:
    """Loads source inputs and opens every SQLite file in read-only mode."""

    def __init__(self, repo_root: Path | str | None = None) -> None:
        self.repo_root = Path(repo_root or Path(__file__).resolve().parents[2]).resolve()
        self.dataset_dir = self.repo_root / "dataset"
        self.media_dir = (self.dataset_dir / "media").resolve()
        self._connections: dict[str, sqlite3.Connection] = {}
        self._brief_paths = self._index_campaign_briefs()
        try:
            for filename in DATABASE_TABLES:
                database_path = (self.dataset_dir / filename).resolve()
                if not database_path.is_file():
                    raise FileNotFoundError(f"Required database is missing: {database_path}")
                connection = sqlite3.connect(
                    f"{database_path.as_uri()}?mode=ro",
                    uri=True,
                )
                connection.row_factory = sqlite3.Row
                connection.execute("PRAGMA query_only = ON")
                self._connections[filename] = connection
        except (OSError, sqlite3.Error):
            self.close()
            raise

    def __enter__(self) -> CampaignRepository:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _traceback: object) -> None:
        del _exc_type, _exc, _traceback
        self.close()

    def close(self) -> None:
        for connection in self._connections.values():
            connection.close()
        self._connections.clear()

    def _index_campaign_briefs(self) -> dict[str, Path]:
        brief_dir = self.dataset_dir / "campaign_briefs"
        if not brief_dir.is_dir():
            raise FileNotFoundError(f"Campaign brief directory is missing: {brief_dir}")
        paths: dict[str, Path] = {}
        for path in sorted(brief_dir.glob("*.md")):
            content = path.read_text(encoding="utf-8")
            match = re.search(r"Campaign ID[^`\r\n]*`([^`]+)`", content)
            if match is None:
                raise DataIntegrityError(f"Campaign ID is missing from brief {path.name}")
            campaign_id = match.group(1).strip()
            if campaign_id in paths:
                raise DataIntegrityError(f"Duplicate campaign brief for {campaign_id}")
            paths[campaign_id] = path.resolve()
        return paths

    def _connection(self, filename: str) -> sqlite3.Connection:
        try:
            return self._connections[filename]
        except KeyError as error:
            raise RuntimeError("Repository is closed") from error

    @staticmethod
    def _rows(
        connection: sqlite3.Connection,
        sql: str,
        parameters: tuple[object, ...] = (),
    ) -> tuple[sqlite3.Row, ...]:
        return tuple(connection.execute(sql, parameters).fetchall())

    @lru_cache(maxsize=1)
    def get_scored_requests(self) -> tuple[MarketingRequest, ...]:
        return self._load_requests(self.dataset_dir / "marketing_requests.csv")

    @lru_cache(maxsize=1)
    def get_sample_requests(self) -> tuple[MarketingRequest, ...]:
        return self._load_requests(self.dataset_dir / "sample_marketing_requests.csv")

    def get_marketing_request(
        self,
        case_id: str,
        source: RequestSource = "scored",
    ) -> MarketingRequest:
        if source == "scored":
            requests = self.get_scored_requests()
        elif source == "sample":
            requests = self.get_sample_requests()
        else:
            raise ValueError(f"Unknown request source: {source}")
        for request in requests:
            if request.case_id == case_id:
                return request
        raise KeyError(f"No {source} marketing request found for {case_id}")

    @staticmethod
    def _load_requests(path: Path) -> tuple[MarketingRequest, ...]:
        with path.open("r", encoding="utf-8-sig", newline="") as request_file:
            rows = csv.DictReader(request_file)
            required = {
                "case_id",
                "campaign_id",
                "question",
                "as_of",
                "decision_deadline",
                "budget_usd",
                "objective",
                "success_event",
                "outcome_value_usd",
                "incentive_cost_usd",
                "secondary_metric",
                "secondary_operator",
                "secondary_limit_pct",
            }
            if rows.fieldnames is None or not required.issubset(rows.fieldnames):
                raise DataIntegrityError(f"Request CSV has an invalid header: {path}")
            requests: list[MarketingRequest] = []
            seen_ids: set[str] = set()
            for row in rows:
                case_id = row["case_id"]
                if not case_id or case_id in seen_ids:
                    raise DataIntegrityError(f"Missing or duplicate case_id in {path}")
                seen_ids.add(case_id)
                requests.append(
                    MarketingRequest(
                        case_id=case_id,
                        campaign_id=row["campaign_id"],
                        question=row["question"],
                        as_of=date.fromisoformat(row["as_of"]),
                        decision_deadline=date.fromisoformat(row["decision_deadline"]),
                        budget_usd=Decimal(row["budget_usd"]),
                        objective=row["objective"],
                        success_event=row["success_event"],
                        outcome_value_usd=_as_decimal(row["outcome_value_usd"] or None),
                        incentive_cost_usd=_as_decimal(row["incentive_cost_usd"] or None),
                        secondary_metric=row["secondary_metric"],
                        secondary_operator=row["secondary_operator"],
                        secondary_limit_pct=Decimal(row["secondary_limit_pct"]),
                    )
                )
        return tuple(requests)

    @lru_cache(maxsize=None)
    def get_campaign_brief(self, campaign_id: str) -> CampaignBrief:
        try:
            path = self._brief_paths[campaign_id]
        except KeyError as error:
            raise KeyError(f"No campaign brief found for {campaign_id}") from error
        content = path.read_text(encoding="utf-8")
        title = next((line[2:].strip() for line in content.splitlines() if line.startswith("# ")), "")
        if not title:
            raise DataIntegrityError(f"Campaign brief has no title: {path}")
        return CampaignBrief(
            campaign_id=campaign_id,
            title=title,
            content=content,
            source_path=path,
        )

    @lru_cache(maxsize=None)
    def get_case_scopes(self, case_id: str) -> tuple[Scope, ...]:
        rows = self._rows(
            self._connection("case_scopes.sqlite"),
            "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
            (case_id,),
        )
        return tuple(self._scope_from_row(row) for row in rows)

    @lru_cache(maxsize=None)
    def get_scopes_by_ids(self, scope_ids: tuple[str, ...]) -> tuple[Scope, ...]:
        ids = tuple(sorted(set(scope_ids)))
        if not ids:
            return ()
        rows = self._rows(
            self._connection("case_scopes.sqlite"),
            f"SELECT * FROM case_scopes WHERE scope_id IN ({_in_clause(ids)}) ORDER BY scope_id",
            ids,
        )
        return tuple(self._scope_from_row(row) for row in rows)

    @staticmethod
    def _scope_from_row(row: sqlite3.Row) -> Scope:
        return Scope(
            scope_id=row["scope_id"],
            case_id=row["case_id"],
            country=row["country"],
            region=row["region"],
            audience=row["audience"],
            platform=row["platform"],
            channel=row["channel"],
            device=row["device"],
            os=row["os"],
            language=row["language"],
            age_band=row["age_band"],
            eligible=None if row["eligible"] is None else bool(row["eligible"]),
            max_spend_usd=_as_decimal(row["max_spend_usd"]),
        )

    @lru_cache(maxsize=None)
    def get_ad(self, ad_id: str) -> Ad:
        row = self._connection("ads.sqlite").execute(
            "SELECT * FROM ads WHERE ad_id = ?",
            (ad_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"No ad found for {ad_id}")
        return self._ad_from_row(row)

    @lru_cache(maxsize=None)
    def get_ads_by_ids(self, ad_ids: tuple[str, ...]) -> tuple[Ad, ...]:
        ids = tuple(sorted(set(ad_ids)))
        if not ids:
            return ()
        rows = self._rows(
            self._connection("ads.sqlite"),
            f"SELECT * FROM ads WHERE ad_id IN ({_in_clause(ids)}) ORDER BY ad_id",
            ids,
        )
        return tuple(self._ad_from_row(row) for row in rows)

    @lru_cache(maxsize=None)
    def get_ad_catalog(self, campaign_id: str, include_peers: bool = True) -> tuple[Ad, ...]:
        if include_peers:
            rows = self._rows(
                self._connection("ads.sqlite"),
                "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_id",
                (campaign_id,),
            )
        else:
            rows = self._rows(
                self._connection("ads.sqlite"),
                "SELECT * FROM ads WHERE campaign_id = ? AND ad_source = ? ORDER BY ad_id",
                (campaign_id, "campaign"),
            )
        return tuple(self._ad_from_row(row) for row in rows)

    @lru_cache(maxsize=None)
    def get_deliveries_by_scope_ids(self, scope_ids: tuple[str, ...]) -> tuple[Delivery, ...]:
        ids = tuple(sorted(set(scope_ids)))
        if not ids:
            return ()
        rows = self._rows(
            self._connection("delivery_report.sqlite"),
            f"SELECT * FROM delivery_report WHERE scope_id IN ({_in_clause(ids)}) "
            "ORDER BY delivery_date, delivery_id",
            ids,
        )
        return tuple(self._delivery_from_row(row) for row in rows)

    @lru_cache(maxsize=None)
    def get_deliveries_by_ids(self, delivery_ids: tuple[str, ...]) -> tuple[Delivery, ...]:
        ids = tuple(sorted(set(delivery_ids)))
        if not ids:
            return ()
        rows = self._rows(
            self._connection("delivery_report.sqlite"),
            f"SELECT * FROM delivery_report WHERE delivery_id IN ({_in_clause(ids)}) "
            "ORDER BY delivery_date, delivery_id",
            ids,
        )
        return tuple(self._delivery_from_row(row) for row in rows)

    @lru_cache(maxsize=None)
    def get_deliveries_by_ad_ids(self, ad_ids: tuple[str, ...]) -> tuple[Delivery, ...]:
        ids = tuple(sorted(set(ad_ids)))
        if not ids:
            return ()
        rows = self._rows(
            self._connection("delivery_report.sqlite"),
            f"SELECT * FROM delivery_report WHERE ad_id IN ({_in_clause(ids)}) "
            "ORDER BY delivery_date, delivery_id",
            ids,
        )
        return tuple(self._delivery_from_row(row) for row in rows)

    @lru_cache(maxsize=None)
    def get_outcomes_by_delivery_ids(
        self,
        delivery_ids: tuple[str, ...],
    ) -> tuple[OutcomeReport, ...]:
        ids = tuple(sorted(set(delivery_ids)))
        if not ids:
            return ()
        rows = self._rows(
            self._connection("outcome_reports.sqlite"),
            f"SELECT * FROM outcome_reports WHERE delivery_id IN ({_in_clause(ids)}) "
            "ORDER BY reported_on, report_id",
            ids,
        )
        return tuple(
            OutcomeReport(
                report_id=row["report_id"],
                delivery_id=row["delivery_id"],
                event=row["event"],
                stage=row["stage"],
                count=row["count"],
                reported_on=date.fromisoformat(row["reported_on"]),
                settles_on=_as_date(row["settles_on"]),
                measurement_definition=row["measurement_definition"],
            )
            for row in rows
        )

    @lru_cache(maxsize=None)
    def get_secondary_by_delivery_ids(
        self,
        delivery_ids: tuple[str, ...],
    ) -> tuple[SecondaryReport, ...]:
        ids = tuple(sorted(set(delivery_ids)))
        if not ids:
            return ()
        rows = self._rows(
            self._connection("secondary_reports.sqlite"),
            f"SELECT * FROM secondary_reports WHERE delivery_id IN ({_in_clause(ids)}) "
            "ORDER BY reported_on, report_id",
            ids,
        )
        return tuple(
            SecondaryReport(
                report_id=row["report_id"],
                delivery_id=row["delivery_id"],
                metric=row["metric"],
                numerator=row["numerator"],
                denominator=row["denominator"],
                window_days=row["window_days"],
                reported_on=date.fromisoformat(row["reported_on"]),
                settles_on=_as_date(row["settles_on"]),
            )
            for row in rows
        )

    @lru_cache(maxsize=None)
    def get_ad_limits_by_scope_ids(self, scope_ids: tuple[str, ...]) -> tuple[AdLimit, ...]:
        ids = tuple(sorted(set(scope_ids)))
        if not ids:
            return ()
        rows = self._rows(
            self._connection("ad_limits.sqlite"),
            f"SELECT * FROM ad_limits WHERE scope_id IN ({_in_clause(ids)}) "
            "ORDER BY effective_on, reported_on, limit_id",
            ids,
        )
        return tuple(
            AdLimit(
                limit_id=row["limit_id"],
                scope_id=row["scope_id"],
                ad_id=row["ad_id"],
                max_spend_usd=_as_decimal(row["max_spend_usd"]),
                remaining_capacity=row["remaining_capacity"],
                effective_on=date.fromisoformat(row["effective_on"]),
                reported_on=date.fromisoformat(row["reported_on"]),
                reason=row["reason"],
            )
            for row in rows
        )

    @lru_cache(maxsize=None)
    def get_ab_arms_by_delivery_ids(
        self,
        delivery_ids: tuple[str, ...],
    ) -> tuple[ABTestArm, ...]:
        ids = tuple(sorted(set(delivery_ids)))
        if not ids:
            return ()
        rows = self._rows(
            self._connection("ab_tests.sqlite"),
            f"SELECT * FROM ab_tests WHERE delivery_id IN ({_in_clause(ids)}) "
            "ORDER BY comparison_id, arm_id, reported_on, delivery_id",
            ids,
        )
        return tuple(self._ab_arm_from_row(row) for row in rows)

    @lru_cache(maxsize=None)
    def get_ab_arms_by_comparison_ids(
        self,
        comparison_ids: tuple[str, ...],
    ) -> tuple[ABTestArm, ...]:
        ids = tuple(sorted(set(comparison_ids)))
        if not ids:
            return ()
        rows = self._rows(
            self._connection("ab_tests.sqlite"),
            f"SELECT * FROM ab_tests WHERE comparison_id IN ({_in_clause(ids)}) "
            "ORDER BY comparison_id, arm_id, reported_on, delivery_id",
            ids,
        )
        return tuple(self._ab_arm_from_row(row) for row in rows)

    @lru_cache(maxsize=None)
    def get_video_segments_by_delivery_ids(
        self,
        delivery_ids: tuple[str, ...],
    ) -> tuple[VideoSegment, ...]:
        ids = tuple(sorted(set(delivery_ids)))
        if not ids:
            return ()
        rows = self._rows(
            self._connection("video_segment_metrics.sqlite"),
            f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({_in_clause(ids)}) "
            "ORDER BY reported_on, segment_report_id",
            ids,
        )
        return tuple(
            VideoSegment(
                segment_report_id=row["segment_report_id"],
                delivery_id=row["delivery_id"],
                segment_start_ms=row["segment_start_ms"],
                segment_end_ms=row["segment_end_ms"],
                playbacks_at_start=row["playbacks_at_start"],
                playbacks_at_end=row["playbacks_at_end"],
                cta_clicks=row["cta_clicks"],
                reported_on=date.fromisoformat(row["reported_on"]),
            )
            for row in rows
        )

    @lru_cache(maxsize=None)
    def resolve_media_path(self, media_path: str) -> Path | None:
        if not media_path:
            return None
        normalized = media_path.replace("\\", "/")
        relative = PurePosixPath(normalized)
        windows_path = PureWindowsPath(normalized)
        if relative.is_absolute() or windows_path.is_absolute() or windows_path.drive:
            raise ValueError(f"Creative media path must be relative: {media_path}")
        if any(part in (".", "..") for part in relative.parts):
            raise ValueError(f"Creative media path contains traversal: {media_path}")
        parts = relative.parts[1:] if relative.parts[:1] == ("media",) else relative.parts
        resolved = (self.media_dir.joinpath(*parts)).resolve()
        try:
            resolved.relative_to(self.media_dir)
        except ValueError as error:
            raise ValueError(f"Creative media path escapes dataset/media: {media_path}") from error
        if not resolved.is_file():
            raise FileNotFoundError(f"Referenced creative media is missing: {resolved}")
        return resolved

    @staticmethod
    def _ad_from_row(row: sqlite3.Row) -> Ad:
        return Ad(
            ad_id=row["ad_id"],
            campaign_id=row["campaign_id"],
            ad_copy=row["ad_copy"],
            cta=row["cta"],
            media_path=row["media_path"],
            ad_source=row["ad_source"],
            brand=row["brand"],
        )

    @staticmethod
    def _delivery_from_row(row: sqlite3.Row) -> Delivery:
        return Delivery(
            delivery_id=row["delivery_id"],
            scope_id=row["scope_id"],
            delivery_date=date.fromisoformat(row["delivery_date"]),
            impressions=row["impressions"],
            clicks=row["clicks"],
            interactions=row["interactions"],
            video_starts=row["video_starts"],
            spend_usd=Decimal(str(row["spend_usd"])),
            ad_id=row["ad_id"],
        )

    @staticmethod
    def _ab_arm_from_row(row: sqlite3.Row) -> ABTestArm:
        return ABTestArm(
            comparison_id=row["comparison_id"],
            arm_id=row["arm_id"],
            delivery_id=row["delivery_id"],
            assignment_method=row["assignment_method"],
            changed_element=row["changed_element"],
            held_fixed=row["held_fixed"],
            reported_on=date.fromisoformat(row["reported_on"]),
        )
