"""Case-bound image and timestamped video-frame inputs for creative review."""

from __future__ import annotations

import base64
import hashlib
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any

from code.engine.contracts import UnresolvedCondition
from code.models import CreativeMetadata, EvidenceBundle

from .usage import UsageTracker


_IMAGE_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}
_MAX_IMAGE_BYTES = 8 * 1024 * 1024
_MAX_ASSETS_PER_KIND = 4
_FRAME_TIMEOUT_SECONDS = 30


@dataclass(frozen=True, slots=True)
class VisualAssetInput:
    ad_variant_id: str
    asset_reference: str
    timestamp: str | None
    source_ids: tuple[str, ...]
    data_uri: str
    cache_key: str

    @property
    def reference_label(self) -> str:
        if self.timestamp is None:
            return self.asset_reference
        return f"{self.asset_reference} @ {self.timestamp}"


@dataclass(frozen=True, slots=True)
class CachedVisualObservation:
    ad_variant_id: str
    asset_reference: str
    timestamp: str | None
    source_ids: tuple[str, ...]
    observation: str

    @property
    def reference_label(self) -> str:
        if self.timestamp is None:
            return self.asset_reference
        return f"{self.asset_reference} @ {self.timestamp}"


@dataclass(frozen=True, slots=True)
class VisualObservation:
    ad_variant_id: str
    asset_reference: str
    timestamp: str | None
    observation: str
    source_ids: tuple[str, ...]

    @property
    def reference_label(self) -> str:
        if self.timestamp is None:
            return self.asset_reference
        return f"{self.asset_reference} @ {self.timestamp}"


@dataclass(frozen=True, slots=True)
class VisualHypothesis:
    ad_variant_id: str
    asset_reference: str
    timestamp: str | None
    hypothesis: str
    source_ids: tuple[str, ...]

    @property
    def reference_label(self) -> str:
        if self.timestamp is None:
            return self.asset_reference
        return f"{self.asset_reference} @ {self.timestamp}"


@dataclass(frozen=True, slots=True)
class PreparedCreativeInputs:
    assets: tuple[VisualAssetInput, ...]
    cached_observations: tuple[CachedVisualObservation, ...]
    unresolved_conditions: tuple[UnresolvedCondition, ...]

    @property
    def references(self) -> dict[str, tuple[str, ...]]:
        return {
            asset.reference_label: asset.source_ids for asset in self.assets
        } | {
            item.reference_label: item.source_ids
            for item in self.cached_observations
        }


class CreativeObservationCache:
    """Keep only asset-grounded observations; never cache case decisions."""

    def __init__(self) -> None:
        self._observations: dict[tuple[str, str, str], str] = {}
        self._lock = RLock()

    def get(
        self,
        provider: str,
        model: str,
        cache_key: str,
    ) -> str | None:
        with self._lock:
            return self._observations.get((provider, model, cache_key))

    def put(
        self,
        provider: str,
        model: str,
        asset: VisualAssetInput,
        observation: str,
    ) -> None:
        with self._lock:
            self._observations[(provider, model, asset.cache_key)] = observation


def prepare_creative_inputs(
    metadata: tuple[CreativeMetadata, ...],
    bundle: EvidenceBundle,
    *,
    provider: str,
    model: str,
    cache: CreativeObservationCache,
    usage_tracker: UsageTracker,
) -> PreparedCreativeInputs:
    assets: list[VisualAssetInput] = []
    cached: list[CachedVisualObservation] = []
    unresolved: list[UnresolvedCondition] = []
    deliveries = {
        delivery.delivery_id: delivery
        for delivery in bundle.client.deliveries + bundle.peers.deliveries
    }
    segments = bundle.client.video_segments + bundle.peers.video_segments

    for creative in metadata:
        ad = creative.ad
        for missing_path in creative.missing_media_paths:
            unresolved.append(
                _unresolved(
                    "creative_media_missing",
                    f"Supplied media path {missing_path} for ad {ad.ad_id} is unavailable.",
                    (ad.ad_id,),
                )
            )
        references_by_name = {
            Path(value.strip().replace("\\", "/")).name: value.strip().replace("\\", "/")
            for value in ad.media_path.splitlines()
            if value.strip()
        }
        image_paths = tuple(
            path
            for path in creative.resolved_media_paths
            if path.suffix.casefold() in _IMAGE_TYPES
        )
        video_paths = tuple(
            path
            for path in creative.resolved_media_paths
            if path.suffix.casefold() in {".mp4", ".mov", ".webm"}
        )
        if len(image_paths) > _MAX_ASSETS_PER_KIND:
            unresolved.append(
                _unresolved(
                    "creative_image_limit_reached",
                    f"Only the first {_MAX_ASSETS_PER_KIND} images for ad {ad.ad_id} were included.",
                    (ad.ad_id,),
                )
            )
        for path in image_paths[:_MAX_ASSETS_PER_KIND]:
            reference = references_by_name.get(path.name, path.name)
            try:
                image_bytes = path.read_bytes()
            except OSError:
                unresolved.append(
                    _unresolved(
                        "creative_image_unreadable",
                        f"Image asset {reference} could not be read.",
                        (ad.ad_id,),
                    )
                )
                continue
            if not image_bytes or len(image_bytes) > _MAX_IMAGE_BYTES:
                unresolved.append(
                    _unresolved(
                        "creative_image_size_unsupported",
                        f"Image asset {reference} was empty or exceeded the supported size limit.",
                        (ad.ad_id,),
                    )
                )
                continue
            _append_asset(
                assets,
                cached,
                image_bytes,
                _IMAGE_TYPES[path.suffix.casefold()],
                ad.ad_id,
                reference,
                None,
                (ad.ad_id,),
                provider,
                model,
                cache,
                usage_tracker,
                bundle.request.case_id,
            )

        if not video_paths:
            continue
        ad_delivery_ids = {
            delivery.delivery_id
            for delivery in deliveries.values()
            if delivery.ad_id == ad.ad_id
        }
        ad_segments = tuple(
            segment
            for segment in segments
            if segment.delivery_id in ad_delivery_ids
            and segment.reported_on <= bundle.request.as_of
            and segment.segment_start_ms >= 0
            and segment.segment_end_ms >= segment.segment_start_ms
        )
        if not ad_segments:
            unresolved.append(
                _unresolved(
                    "video_frame_timestamps_unavailable",
                    f"No cutoff-visible timestamped video segments identify frames for ad {ad.ad_id}.",
                    (ad.ad_id,),
                )
            )
            continue
        if len(video_paths) != 1:
            unresolved.append(
                _unresolved(
                    "video_asset_mapping_ambiguous",
                    f"Timestamped reports for ad {ad.ad_id} cannot be mapped to one of its multiple video assets.",
                    (ad.ad_id,),
                )
            )
            continue
        ranked_segments = sorted(
            ad_segments,
            key=lambda item: (
                -(item.playbacks_at_start - item.playbacks_at_end),
                item.segment_start_ms,
                item.segment_report_id,
            ),
        )
        if len(ranked_segments) > _MAX_ASSETS_PER_KIND:
            unresolved.append(
                _unresolved(
                    "video_frame_limit_reached",
                    f"Only {_MAX_ASSETS_PER_KIND} timestamped segments for ad {ad.ad_id} were sampled.",
                    (ad.ad_id,),
                )
            )
        path = video_paths[0]
        reference = references_by_name.get(path.name, path.name)
        for segment in ranked_segments[:_MAX_ASSETS_PER_KIND]:
            timestamp_ms = (segment.segment_start_ms + segment.segment_end_ms) // 2
            timestamp = format_video_timestamp(timestamp_ms)
            try:
                frame_bytes = _extract_video_frame(path, timestamp_ms)
            except (CreativeAnalysisUnavailable, subprocess.TimeoutExpired, subprocess.CalledProcessError):
                unresolved.append(
                    _unresolved(
                        "video_frame_extraction_failed",
                        f"A frame could not be extracted from {reference} at {timestamp}; video-frame analysis is incomplete.",
                        (ad.ad_id, segment.segment_report_id),
                    )
                )
                continue
            if not frame_bytes or len(frame_bytes) > _MAX_IMAGE_BYTES:
                unresolved.append(
                    _unresolved(
                        "video_frame_size_unsupported",
                        f"The extracted frame from {reference} at {timestamp} was empty or too large.",
                        (ad.ad_id, segment.segment_report_id),
                    )
                )
                continue
            _append_asset(
                assets,
                cached,
                frame_bytes,
                "image/jpeg",
                ad.ad_id,
                reference,
                timestamp,
                (ad.ad_id, segment.segment_report_id),
                provider,
                model,
                cache,
                usage_tracker,
                bundle.request.case_id,
            )

    return PreparedCreativeInputs(
        tuple(assets),
        tuple(cached),
        tuple(unresolved),
    )


def remember_visual_observations(
    prepared: PreparedCreativeInputs,
    observations: tuple[VisualObservation, ...],
    *,
    provider: str,
    model: str,
    cache: CreativeObservationCache,
) -> None:
    assets = {asset.reference_label: asset for asset in prepared.assets}
    for observation in observations:
        asset = assets.get(observation.reference_label)
        if asset is not None and observation.observation.strip():
            cache.put(provider, model, asset, observation.observation.strip())


def multimodal_content(
    context: str,
    prepared: PreparedCreativeInputs,
) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [{"type": "text", "text": context}]
    for asset in prepared.assets:
        content.append(
            {
                "type": "text",
                "text": (
                    f"Inspect this supplied asset: {asset.reference_label}; "
                    f"ad_variant_id={asset.ad_variant_id}; "
                    f"source_ids={', '.join(asset.source_ids)}."
                ),
            }
        )
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": asset.data_uri, "detail": "low"},
            }
        )
    return content


def _append_asset(
    assets: list[VisualAssetInput],
    cached: list[CachedVisualObservation],
    content: bytes,
    mime_type: str,
    ad_id: str,
    reference: str,
    timestamp: str | None,
    source_ids: tuple[str, ...],
    provider: str,
    model: str,
    cache: CreativeObservationCache,
    usage_tracker: UsageTracker,
    case_id: str,
) -> None:
    digest = hashlib.sha256(content).hexdigest()
    cache_key = hashlib.sha256(
        f"{mime_type}\0{digest}\0{timestamp or ''}".encode("utf-8")
    ).hexdigest()
    observation = cache.get(provider, model, cache_key)
    if observation is not None:
        usage_tracker.record_cache_hit(
            case_id,
            provider,
            model,
        )
        cached.append(
            CachedVisualObservation(
                ad_id,
                reference,
                timestamp,
                tuple(sorted(set(source_ids))),
                observation,
            )
        )
        return
    usage_tracker.record_cache_miss(
        case_id,
        provider,
        model,
    )
    assets.append(
        VisualAssetInput(
            ad_id,
            reference,
            timestamp,
            tuple(sorted(set(source_ids))),
            f"data:{mime_type};base64,{base64.b64encode(content).decode('ascii')}",
            cache_key,
        )
    )


def _extract_video_frame(path: Path, timestamp_ms: int) -> bytes:
    executable = _ffmpeg_executable()
    timestamp = f"{timestamp_ms / 1000:.3f}"
    result = subprocess.run(
        [
            executable,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            timestamp,
            "-i",
            str(path),
            "-frames:v",
            "1",
            "-vf",
            "scale=w='min(1024,iw)':h=-2",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
        timeout=_FRAME_TIMEOUT_SECONDS,
    )
    return result.stdout


def _ffmpeg_executable() -> str:
    try:
        import imageio_ffmpeg
    except ImportError:
        executable = shutil.which("ffmpeg")
        if executable is None:
            raise CreativeAnalysisUnavailable(
                "Video-frame analysis requires imageio-ffmpeg or a system ffmpeg executable."
            )
        return executable
    try:
        return imageio_ffmpeg.get_ffmpeg_exe()
    except RuntimeError as error:
        raise CreativeAnalysisUnavailable(
            "The installed imageio-ffmpeg package has no usable ffmpeg executable."
        ) from error


def format_video_timestamp(milliseconds: int) -> str:
    seconds, remainder = divmod(milliseconds, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}.{remainder:03}"


def _unresolved(
    code: str,
    detail: str,
    source_ids: tuple[str, ...],
) -> UnresolvedCondition:
    return UnresolvedCondition(code, detail, source_ids)


class CreativeAnalysisUnavailable(RuntimeError):
    """A local media tool or asset is unavailable for analysis."""
