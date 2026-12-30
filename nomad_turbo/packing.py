"""Turn one article into embed inputs. No model call happens here.

Stock stores one payload per section. Turbo does the same, and it keeps
every section of a long page. The `search_document: ` prefix is added only
on the text sent to the embed server. A title and section line is added
there too. The stored payload leaves both off.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field

import nomad_turbo.chunking as chunking

# The open window reloads this module on Start and does not reload chunking.
# Reload it here so that Start still picks up the fit helpers.
chunking = importlib.reload(chunking)
from nomad_turbo.chunking import DOCUMENT_PREFIX, fit_embed_inputs, halve_text, sanitize, split_chunks

# A heading line longer than this crowds out the section. The rest is clipped.
CONTEXT_CHARS = 400


@dataclass
class SectionDraft:
    meta: dict
    payloads: list[str] = field(default_factory=list)


@dataclass
class PreparedArticle:
    article: dict
    sections: list[SectionDraft]
    inputs: list[str]
    section_for_input: list[int]
    already_stored: bool = False


def _one_line(text: str) -> str:
    return " ".join(sanitize(text).split())


def embedding_context(title: str, heading: str) -> str:
    """The line the embedder reads in front of a chunk. Empty when nothing names it.

    The line is `Title > Heading` when the heading names something other than
    the document. A heading that only repeats the title is used once, so a
    plain upload does not become `notes.txt > notes.txt`. The stored chunk
    does not include this line.
    """
    title = _one_line(title)
    heading = _one_line(heading)
    if heading and title and heading.casefold() == title.casefold():
        heading = ""
    if title and heading:
        line = f"{title} > {heading}"
    else:
        line = title or heading
    if len(line) > CONTEXT_CHARS:
        clipped = line[:CONTEXT_CHARS].rsplit(" ", 1)[0].strip()
        line = clipped or line[:CONTEXT_CHARS].strip()
    return f"{line}\n" if line else ""


def prepare_article(
    article: dict,
    source: str,
    archive: dict,
    document_id: str,
    prefix: str = DOCUMENT_PREFIX,
    keep_chunk=None,
) -> PreparedArticle:
    """Match stock NOMAD's per-section payload, with the prefix only on the model input.

    keep_chunk, when set, returns false for a payload that is already stored.
    That payload is left out. A section that loses every payload is left out too.
    """
    title = article.get("title") or article.get("path") or ""
    sections_in = article.get("sections") or []
    if not sections_in:
        sections_in = [{"heading": "", "text": article.get("text") or "", "level": 2}]
    sections: list[SectionDraft] = []
    inputs: list[str] = []
    owners: list[int] = []
    for raw in sections_in:
        body = raw.get("text") or ""
        pieces = split_chunks(body)
        if not pieces:
            continue
        heading = raw.get("heading") or ""
        full = f"{title} - {heading}" if heading else title
        draft = SectionDraft(
            meta={
                "source": source,
                "content_type": "zim_article" if source.endswith(".zim") else "file",
                "article_title": title,
                "article_path": article.get("path") or source,
                "section_title": heading or title,
                "full_title": full,
                "hierarchy": f"{title} > {heading}" if heading else title,
                "section_level": raw.get("level") or 2,
                "document_id": document_id,
                # Stock search hides a point only when active is false. Leaving
                # the field off makes the knowledge-base page rewrite the index.
                "active": True,
                "archive_title": archive.get("title") or "",
                "archive_creator": archive.get("creator") or "",
                "archive_publisher": archive.get("publisher") or "",
                "archive_date": archive.get("date") or "",
                "archive_language": archive.get("language") or "",
                "archive_description": archive.get("description") or "",
            }
        )
        section_index = len(sections)
        # The heading is part of the prefix, so the fit budget counts it and
        # the stored chunk stays the section text.
        section_prefix = prefix + embedding_context(title, heading)
        for piece in pieces:
            for prefixed, payload in fit_embed_inputs(piece, section_prefix):
                if keep_chunk is not None and not keep_chunk(payload):
                    continue
                draft.payloads.append(payload)
                inputs.append(prefixed)
                owners.append(section_index)
        if draft.payloads:
            sections.append(draft)
    return PreparedArticle(article=article, sections=sections, inputs=inputs, section_for_input=owners)


def prepared_payloads(prepared: PreparedArticle) -> list[str]:
    """Stored text of every input, in input order."""
    return [payload for section in prepared.sections for payload in section.payloads]


def drop_payloads(prepared: PreparedArticle, dropped: list[bool]) -> None:
    """Leave out the inputs marked true. The result matches keep_chunk.

    A section that loses every payload is left out, and the sections after
    it move up, so point ids are the ones keep_chunk would have given.
    """
    if not any(dropped):
        return
    sections: list[SectionDraft] = []
    inputs: list[str] = []
    owners: list[int] = []
    index = 0
    for section in prepared.sections:
        kept: list[str] = []
        for payload in section.payloads:
            if not dropped[index]:
                kept.append(payload)
                inputs.append(prepared.inputs[index])
                owners.append(len(sections))
            index += 1
        if kept:
            section.payloads = kept
            sections.append(section)
    prepared.sections = sections
    prepared.inputs = inputs
    prepared.section_for_input = owners


class ArticleFeed:
    """Hold articles until every chunk has a vector, then emit whole articles.

    A chunk from a later article may share an embed call with an earlier one.
    The earlier article is emitted only after its own chunks are filled.
    """

    def __init__(self) -> None:
        self._open: list[PreparedArticle] = []
        self._vectors: list[list[list[float] | None]] = []
        # One list per embed request already accepted. The oldest is index 0.
        # A later request can be claimed before the oldest response is stored.
        self._claims: list[list[tuple[int, int]]] = []
        # Running totals. Adding an article must not walk every chunk already waiting.
        self._waiting = 0
        self._filled = 0
        # Kept after an article is emitted, so the row does not drop to zero
        # while that article is stored.
        self._last_progress = (0, 0)

    def add(self, prepared: PreparedArticle) -> None:
        # Appending keeps every open claim's item index valid. The next
        # request can be filled while an older one is still in flight.
        count = len(prepared.inputs)
        self._open.append(prepared)
        self._vectors.append([None] * count)
        self._waiting += count
        self._remember_progress()

    def _remember_progress(self) -> None:
        self._last_progress = (self._filled, self._filled + self._waiting)

    def vector_progress(self) -> tuple[int, int]:
        """Chunks that have vectors, and chunks still in the feed.

        After the article is emitted the last count is kept. The row can show
        that count until the stored article replaces it.
        """
        total = self._filled + self._waiting
        if total <= 0 and self._last_progress[1] > 0:
            return self._last_progress
        return self._filled, total

    def pending(self) -> int:
        return self._waiting

    def open_vectors(self) -> int:
        """Chunks that already have vectors and are still in an open article.

        A later article can be embedded before the one in front of it. Those
        vectors are not in the upsert queue yet, and they still count against
        the cap.
        """
        total = 0
        for row in self._vectors:
            for vector in row:
                if vector is not None:
                    total += 1
        return total

    def _claimed_pairs(self) -> set[tuple[int, int]]:
        taken: set[tuple[int, int]] = set()
        for claim in self._claims:
            taken.update(claim)
        return taken

    def next_inputs(self, width: int) -> list[str]:
        """Claim the next inputs. An older claim may still be in flight.

        The texts are a copy of what that request will embed. A second call
        takes the following inputs instead of refusing, so the next request
        can be accepted before the previous response is stored.
        """
        taken = self._claimed_pairs()
        chosen: list[str] = []
        claim: list[tuple[int, int]] = []
        limit = max(1, int(width))
        for item_index, prepared in enumerate(self._open):
            for input_index, vector in enumerate(self._vectors[item_index]):
                if vector is not None or (item_index, input_index) in taken:
                    continue
                chosen.append(prepared.inputs[input_index])
                claim.append((item_index, input_index))
                if len(chosen) >= limit:
                    self._claims.append(claim)
                    return chosen
        if claim:
            self._claims.append(claim)
        return chosen

    def plan_token_run(self, limit: int, slice_size: int, token_count, last: int | None = None) -> list[list[tuple[int, int, str]]]:
        """The next inputs as one token walk, split into slices. Nothing is claimed.

        A slice sorted on its own walks the short chunks again every time.
        One run cut into slices continues, so that walk happens once. The
        run starts at the end nearest `last`. The caller claims each slice
        when the cap still has room, and claims the whole run it was given
        so the article in front is not left behind a later slice.
        """
        room = int(limit)
        if room < 1:
            return []
        size = max(1, int(slice_size))
        taken = self._claimed_pairs()
        pool: list[tuple[int, int, int, int, int, str]] = []
        seq = 0
        for item_index, prepared in enumerate(self._open):
            inputs = prepared.inputs
            vectors = self._vectors[item_index]
            for input_index, vector in enumerate(vectors):
                if vector is not None or (item_index, input_index) in taken:
                    continue
                text = inputs[input_index]
                pool.append((int(token_count(text)), len(text), seq, item_index, input_index, text))
                seq += 1
                if len(pool) >= room:
                    break
            if len(pool) >= room:
                break
        if not pool:
            return []
        pool.sort()
        if last is not None and abs(pool[-1][0] - int(last)) < abs(pool[0][0] - int(last)):
            pool.reverse()
        bands: list[list[tuple[int, int, str]]] = []
        for start in range(0, len(pool), size):
            band = pool[start : start + size]
            bands.append([(item, index, text) for _count, _length, _seq, item, index, text in band])
        return bands

    def claim_pairs(self, pairs: list[tuple[int, int, str]]) -> list[str]:
        """Claim one planned slice. Pairs already taken are left out."""
        taken = self._claimed_pairs()
        claim: list[tuple[int, int]] = []
        texts: list[str] = []
        for item, index, text in pairs:
            if not (0 <= item < len(self._open)):
                continue
            row = self._vectors[item]
            if not (0 <= index < len(row)) or row[index] is not None or (item, index) in taken:
                continue
            claim.append((item, index))
            texts.append(text)
        if claim:
            self._claims.append(claim)
        return texts

    def claim_token_run(self, limit: int, slice_size: int, token_count, last: int | None = None) -> list[list[str]]:
        """Claim a whole token run. Tests and a single fill use this together."""
        groups: list[list[str]] = []
        for band in self.plan_token_run(limit, slice_size, token_count, last):
            texts = self.claim_pairs(band)
            if texts:
                groups.append(texts)
        return groups

    def span_article_size(self, width: int) -> int:
        """Median chunk count of the articles the next `width` inputs belong to.

        This does not claim those inputs. The tune sample for a sliced call
        uses the same article length one full-width call would have used.
        """
        limit = max(1, int(width))
        seen = 0
        indexes: set[int] = set()
        for item_index, _prepared in enumerate(self._open):
            for vector in self._vectors[item_index]:
                if vector is not None:
                    continue
                indexes.add(item_index)
                seen += 1
                if seen >= limit:
                    break
            if seen >= limit:
                break
        sizes = [len(self._open[index].inputs) for index in indexes]
        if not sizes:
            return 0
        sizes.sort()
        return sizes[len(sizes) // 2]

    def call_article_size(self) -> int:
        """Median chunk count of the articles in the open call. Zero when none are claimed."""
        if not self._claims:
            return 0
        sizes: list[int] = []
        for index in sorted({item for item, _input in self._claims[0]}):
            if 0 <= index < len(self._open):
                sizes.append(len(self._open[index].inputs))
        if not sizes:
            return 0
        sizes.sort()
        return sizes[len(sizes) // 2]

    def split_rejected(self, index: int) -> tuple[str, str]:
        """Split one rejected input, or drop it when it cannot get smaller.

        Returns split, dropped, or dropped-last, plus the article path.
        The claim is cleared so the caller asks for inputs again.
        """
        if not self._claims or not 0 <= index < len(self._claims[0]):
            self._claims.clear()
            raise RuntimeError("embedder rejected a chunk that is not in this batch")
        item_index, input_index = self._claims[0][index]
        prepared = self._open[item_index]
        path = str(prepared.article.get("path") or "")
        owner, payload_pos = _payload_slot(prepared, input_index)
        section = prepared.sections[owner]
        payload = section.payloads[payload_pos]
        model_input = prepared.inputs[input_index]
        if payload and model_input.endswith(payload):
            prefix = model_input[: len(model_input) - len(payload)]
        else:
            prefix = DOCUMENT_PREFIX
        halves = halve_text(payload)
        if halves is None:
            return self.drop_claimed(index)
        left, right = halves
        prepared.inputs[input_index] = prefix + left
        prepared.inputs.insert(input_index + 1, prefix + right)
        prepared.section_for_input.insert(input_index + 1, owner)
        section.payloads[payload_pos] = left
        section.payloads.insert(payload_pos + 1, right)
        self._vectors[item_index].insert(input_index + 1, None)
        self._waiting += 1
        # Later requests were claimed against the old indexes. Drop them.
        # The caller discards those responses and sends the chunks again.
        self._claims.clear()
        self._remember_progress()
        return "split", path

    def drop_claimed(self, index: int) -> tuple[str, str]:
        """Drop one claimed input. The article is bad when nothing remains."""
        if not self._claims or not 0 <= index < len(self._claims[0]):
            self._claims.clear()
            raise RuntimeError("embedder rejected a chunk that is not in this batch")
        item_index, input_index = self._claims[0][index]
        prepared = self._open[item_index]
        path = str(prepared.article.get("path") or "")
        owner, payload_pos = _payload_slot(prepared, input_index)
        section = prepared.sections[owner]
        del prepared.inputs[input_index]
        del prepared.section_for_input[input_index]
        del section.payloads[payload_pos]
        del self._vectors[item_index][input_index]
        self._waiting -= 1
        self._claims.clear()
        self._remember_progress()
        if not prepared.inputs and (prepared.article.get("skip") or "").strip() not in ("read", "parse"):
            prepared.article["skip"] = "embed"
            return "dropped-last", path
        return "dropped", path

    def push_vectors(self, vectors: list[list[float]]) -> list[tuple[PreparedArticle, list[list[float]]]]:
        if not self._claims:
            raise RuntimeError("embedder returned vectors for a call that is not open")
        claim = self._claims[0]
        if len(vectors) != len(claim):
            raise RuntimeError(f"embedder returned {len(vectors)} vectors for {len(claim)} chunks")
        for (item_index, input_index), vector in zip(claim, vectors):
            self._vectors[item_index][input_index] = vector
        moved = len(vectors)
        self._waiting -= moved
        self._filled += moved
        self._claims.pop(0)
        self._remember_progress()
        return self.drain_ready()

    def drain_ready(self) -> list[tuple[PreparedArticle, list[list[float]]]]:
        """Emit finished articles. A claim on the front article keeps it put.

        Later claims store item indexes. Each article that leaves shifts
        those indexes down by one so a response still fills the right chunk.
        """
        done: list[tuple[PreparedArticle, list[list[float]]]] = []
        while self._open:
            if any(item == 0 for claim in self._claims for item, _inp in claim):
                break
            row = self._vectors[0]
            if any(vector is None for vector in row):
                break
            prepared = self._open.pop(0)
            vectors = self._vectors.pop(0)
            self._filled -= len(vectors)
            done.append((prepared, [vector for vector in vectors if vector is not None]))
            self._claims = [[(item - 1, inp) for item, inp in claim] for claim in self._claims]
        return done


def _payload_slot(prepared: PreparedArticle, input_index: int) -> tuple[int, int]:
    owner = prepared.section_for_input[input_index]
    pos = 0
    for index, item_owner in enumerate(prepared.section_for_input):
        if index == input_index:
            return owner, pos
        if item_owner == owner:
            pos += 1
    raise RuntimeError("chunk is not attached to a section")
