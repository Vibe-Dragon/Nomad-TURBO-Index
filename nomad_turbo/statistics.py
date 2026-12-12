"""Library and collection figures for the Statistics window.

The numbers come from file facts already saved, closed inner-document lists,
and the run's skipped and bad totals. The collection figure is one read of
that collection's info. Vector size is the point count times the configured
vector width.
"""

from __future__ import annotations

from dataclasses import dataclass

from nomad_turbo.catalog import status_word
from nomad_turbo.file_stats import format_article_pace, format_chunk_pace
from nomad_turbo.progress import format_bytes, format_eta
from nomad_turbo.qdrant_settings import (
    STORAGE_LABELS,
    snapshot_from_info,
    vector_bytes_from_config,
)
from nomad_turbo.schedule import EM_DASH
from nomad_turbo.zimdocs import document_tally


def _file_name(row) -> str:
    name = str(getattr(row, "name", "") or "").strip()
    if name:
        return name
    source = str(getattr(row, "source", "") or "").replace("\\", "/").rstrip("/")
    return source.rsplit("/", 1)[-1] or source or "file"


def _best(rows, score, *, high: bool):
    """The winning file as (value, name). Ties keep the earlier name."""
    chosen = None
    for row in rows or ():
        value = score(row)
        if value is None:
            continue
        name = _file_name(row)
        if chosen is None:
            chosen = (value, name)
            continue
        better = value > chosen[0] if high else value < chosen[0]
        tied = value == chosen[0] and name.casefold() < chosen[1].casefold()
        if better or tied:
            chosen = (value, name)
    return chosen


def _eta_seconds(row) -> int | None:
    try:
        seconds = int(getattr(row, "measured_eta_seconds", 0) or 0)
    except (TypeError, ValueError):
        return None
    return seconds if seconds > 0 else None


def _positive(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number <= 0:
        return None
    return number


def _count_line(pairs: list[tuple[str, int]]) -> str:
    if not pairs:
        return EM_DASH
    ordered = sorted(pairs, key=lambda item: (-item[1], item[0].casefold()))
    return " · ".join(f"{label} {count:,}" for label, count in ordered)


def _pace_line(rate: float | None, name: str, *, articles: bool) -> str:
    shown = format_article_pace(rate) if articles else format_chunk_pace(rate)
    if shown == EM_DASH:
        return EM_DASH
    return f"{shown} · {name}" if name else shown


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def _place(row) -> str:
    text = f"{getattr(row, 'location', '')} {getattr(row, 'source', '')}"
    text = text.replace("\\", "/").lower()
    if "/zim/" in f"/{text}" or text.endswith(".zim"):
        return "ZIM"
    if "kb_uploads" in text:
        return "upload"
    return "other"


def library_sections(rows, groups=None, *, skipped: int = 0, bad: int = 0) -> list[tuple[str, list[tuple[str, str]]]]:
    """Sections the Statistics window shows before the collection reading."""
    files = list(rows or ())
    articles = sum(int(getattr(row, "articles", 0) or 0) for row in files)
    chunks = sum(int(getattr(row, "chunks", 0) or 0) for row in files)
    size = sum(int(getattr(row, "size_bytes", 0) or 0) for row in files if int(getattr(row, "size_bytes", 0) or 0) > 1)
    prioritized = sum(1 for row in files if getattr(row, "priority", False))
    states: dict[str, int] = {}
    kinds: dict[str, int] = {}
    places: dict[str, int] = {}
    for row in files:
        state = status_word(str(getattr(row, "state", "") or "")) or "unknown"
        states[state] = states.get(state, 0) + 1
        kind = str(getattr(row, "file_type", "") or "").strip() or "unknown"
        kinds[kind] = kinds.get(kind, 0) + 1
        place = _place(row)
        places[place] = places.get(place, 0) + 1
    largest = _best(
        files,
        lambda row: int(getattr(row, "size_bytes", 0) or 0) if int(getattr(row, "size_bytes", 0) or 0) > 1 else None,
        high=True,
    )
    most_articles = _best(
        files,
        lambda row: int(getattr(row, "articles", 0) or 0) or None,
        high=True,
    )
    most_chunks = _best(
        files,
        lambda row: int(getattr(row, "chunks", 0) or 0) or None,
        high=True,
    )
    per_article = f"{chunks / articles:,.1f}" if articles else EM_DASH
    library = [
        ("Files", f"{len(files):,}"),
        ("Library size", format_bytes(size)),
        ("Places", _count_line(list(places.items()))),
        ("Status", _count_line(list(states.items()))),
        ("File types", _count_line(list(kinds.items()))),
        ("Articles stored", f"{articles:,}"),
        ("Chunks stored", f"{chunks:,}"),
        ("Chunks per article", per_article),
        ("Prioritized", f"{prioritized:,}"),
        ("Largest file", EM_DASH if largest is None else f"{format_bytes(int(largest[0]))} · {largest[1]}"),
        ("Most articles", EM_DASH if most_articles is None else f"{int(most_articles[0]):,} · {most_articles[1]}"),
        ("Most chunks", EM_DASH if most_chunks is None else f"{int(most_chunks[0]):,} · {most_chunks[1]}"),
    ]
    fastest_chunk = _best(files, lambda row: _positive(getattr(row, "max_chunk_rate", None)), high=True)
    slowest_chunk = _best(files, lambda row: _positive(getattr(row, "min_chunk_rate", None)), high=False)
    fastest_article = _best(files, lambda row: _positive(getattr(row, "max_article_rate", None)), high=True)
    slowest_article = _best(files, lambda row: _positive(getattr(row, "min_article_rate", None)), high=False)
    last_chunks = [rate for rate in (_positive(getattr(row, "last_chunk_rate", None)) for row in files) if rate]
    last_articles = [rate for rate in (_positive(getattr(row, "last_article_rate", None)) for row in files) if rate]
    paced = sum(
        1
        for row in files
        if _positive(getattr(row, "last_chunk_rate", None)) or _positive(getattr(row, "last_article_rate", None))
    )
    longest = _best(files, _eta_seconds, high=True)
    shortest = _best(files, _eta_seconds, high=False)
    speeds = [
        ("Fastest chk/s", EM_DASH if fastest_chunk is None else _pace_line(fastest_chunk[0], fastest_chunk[1], articles=False)),
        ("Slowest chk/s", EM_DASH if slowest_chunk is None else _pace_line(slowest_chunk[0], slowest_chunk[1], articles=False)),
        ("Fastest art/min", EM_DASH if fastest_article is None else _pace_line(fastest_article[0], fastest_article[1], articles=True)),
        ("Slowest art/min", EM_DASH if slowest_article is None else _pace_line(slowest_article[0], slowest_article[1], articles=True)),
        ("Median last chk/s", format_chunk_pace(_median(last_chunks))),
        ("Median last art/min", format_article_pace(_median(last_articles))),
        ("Files with a pace", f"{paced:,}"),
        ("Longest measured ETA", EM_DASH if longest is None else f"{format_eta(int(longest[0]))} · {longest[1]}"),
        ("Shortest measured ETA", EM_DASH if shortest is None else f"{format_eta(int(shortest[0]))} · {shortest[1]}"),
    ]
    tally = document_tally(groups)
    ocr = sum(int(getattr(row, "ocr_documents", 0) or 0) for row in files)
    documents = [
        ("Inner documents", f"{tally.done:,} / {tally.total:,}"),
        ("Waiting", f"{tally.waiting:,}"),
        ("Read with OCR", f"{ocr:,}"),
        ("Skipped", f"{max(0, int(skipped or 0)):,}"),
        ("Bad", f"{max(0, int(bad or 0)):,}"),
    ]
    return [("Library", library), ("Speeds", speeds), ("Inner documents", documents)]


@dataclass(frozen=True)
class CollectionView:
    """One collection-info reading. An unanswered call keeps answered false."""

    answered: bool
    missing: bool
    status: str = ""
    points: int = 0
    datatype: str = ""
    dimension: int = 0
    distance: str = ""
    bytes_per_point: int = 0
    estimated_bytes: int = 0
    quantization: bool = False
    vectors_on_disk: bool = False
    graph_on_disk: bool = False
    optimizer_error: str = ""


def _optimizer_error(result: dict) -> str:
    opt = result.get("optimizer_status")
    if isinstance(opt, dict):
        return str(opt.get("error") or "")
    if isinstance(opt, str) and opt.lower() not in ("", "ok"):
        return opt
    return ""


def collection_view(result: object, *, missing: bool = False) -> CollectionView:
    """Parse a collection info result. A non-object means the call did not answer."""
    if not isinstance(result, dict):
        return CollectionView(answered=False, missing=bool(missing))
    snap = snapshot_from_info(result)
    dimension = int(snap["size"] or 0)
    config = result.get("config") if isinstance(result.get("config"), dict) else {}
    width = vector_bytes_from_config(config, fallback_dimension=dimension) if dimension > 0 else 0
    points = int(snap["points"])
    return CollectionView(
        answered=True,
        missing=False,
        status=str(result.get("status") or ""),
        points=points,
        datatype=str(snap["datatype"] or ""),
        dimension=dimension,
        distance=str(snap["distance"] or ""),
        bytes_per_point=width,
        estimated_bytes=points * width,
        quantization=bool(snap["quantization"]),
        vectors_on_disk=bool(snap["vectors_on_disk"]),
        graph_on_disk=bool(snap["hnsw_on_disk"]),
        optimizer_error=_optimizer_error(result),
    )


def view_for_failure(exc: BaseException) -> CollectionView:
    """A 404 is a missing collection. Any other failure did not answer."""
    return collection_view(None, missing="404" in str(exc))


def read_collection(url: str, timeout: float = 3) -> CollectionView:
    """GET one collection. A timeout or a refusal did not answer."""
    from nomad_turbo.store import _request

    try:
        body = _request(url, timeout=timeout)
    except Exception as exc:
        return view_for_failure(exc)
    result = body.get("result") if isinstance(body, dict) else None
    if not isinstance(result, dict):
        return collection_view(None)
    return collection_view(result)


def knowledge_lines(name: str, view: CollectionView | None) -> list[tuple[str, str]]:
    """The knowledge-base section. None means the reading has not come back."""
    title = name or EM_DASH
    if view is None:
        return [("Collection", title), ("Answer", "Asking the collection.")]
    if not view.answered:
        answer = "The collection is missing." if view.missing else "The collection did not answer."
        return [("Collection", title), ("Answer", answer)]
    label = STORAGE_LABELS.get(view.datatype, view.datatype) or EM_DASH
    vector = f"{view.dimension:,} · {label}" if view.dimension else label
    if view.bytes_per_point <= 0:
        estimate = "the vector width was not reported"
    else:
        body = f"{view.points:,} points × {view.bytes_per_point:,} bytes"
        estimate = f"about {format_bytes(view.estimated_bytes)} · {body}" if view.points else body
        if view.quantization:
            estimate += " · quantization is on, so the copy on disk can be smaller"
    return [
        ("Collection", title),
        ("Status", view.status or EM_DASH),
        ("Points", f"{view.points:,}"),
        ("Vector", vector),
        ("Distance", view.distance or EM_DASH),
        ("Estimated vector size", estimate),
        ("Quantization", "on" if view.quantization else "off"),
        ("Vector storage", "on disk" if view.vectors_on_disk else "in memory"),
        ("Graph", "on disk" if view.graph_on_disk else "in memory"),
        ("Optimizer", view.optimizer_error or "ok"),
    ]
