"""Statistics figures from saved file facts and one collection reading."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from nomad_turbo.file_stats import FileStat, FileStats
from nomad_turbo.progress import format_bytes
from nomad_turbo.schedule import EM_DASH
from nomad_turbo.statistics import (
    collection_view,
    knowledge_lines,
    library_sections,
    read_collection,
    view_for_failure,
)
from nomad_turbo.tips import TIPS
from nomad_turbo.zimdocs import ZimDocGroup


def _section(sections, title):
    for name, lines in sections:
        if name == title:
            return dict(lines)
    raise AssertionError(title)


def _file(**kwargs) -> FileStat:
    base = dict(
        source="/app/storage/zim/wiki.zim",
        name="wiki.zim",
        file_type="zim",
        size_bytes=10_000_000,
        location="/mnt/nomad/storage/zim/wiki.zim",
        state="indexed",
        articles=100,
        chunks=400,
        priority=True,
        max_chunk_rate=10,
        min_chunk_rate=2,
        last_chunk_rate=4,
        max_article_rate=1.0,
        min_article_rate=0.2,
        last_article_rate=0.5,
        measured_eta_seconds=90,
        ocr_documents=3,
    )
    base.update(kwargs)
    return FileStat(**base)


class LibrarySectionTest(unittest.TestCase):
    def test_an_empty_library_stays_blank(self):
        sections = library_sections([])
        self.assertEqual([name for name, _lines in sections], ["Library", "Speeds", "Inner documents"])
        library = _section(sections, "Library")
        self.assertEqual(library["Files"], "0")
        self.assertEqual(library["Library size"], EM_DASH)
        self.assertEqual(library["Largest file"], EM_DASH)
        self.assertEqual(library["Most articles"], EM_DASH)
        speeds = _section(sections, "Speeds")
        self.assertEqual(speeds["Fastest chk/s"], EM_DASH)
        self.assertEqual(speeds["Slowest art/min"], EM_DASH)
        self.assertEqual(speeds["Files with a pace"], "0")
        self.assertEqual(speeds["Longest measured ETA"], EM_DASH)
        documents = _section(sections, "Inner documents")
        self.assertEqual(documents["Inner documents"], "0 / 0")
        self.assertEqual(documents["Waiting"], "0")
        self.assertEqual(documents["Skipped"], "0")
        self.assertEqual(documents["Bad"], "0")

    def test_saved_facts_name_the_extremes_and_skip_a_placeholder_size(self):
        rows = [
            _file(),
            _file(
                source="/app/storage/kb_uploads/scan.pdf",
                name="scan.pdf",
                file_type="pdf",
                size_bytes=2_000_000,
                location="/mnt/nomad/storage/kb_uploads/scan.pdf",
                state="partial",
                articles=5,
                chunks=20,
                priority=False,
                max_chunk_rate=1,
                min_chunk_rate=0.5,
                last_chunk_rate=1,
                max_article_rate=None,
                min_article_rate=None,
                last_article_rate=None,
                measured_eta_seconds=40,
                ocr_documents=0,
            ),
            _file(
                source="/app/storage/kb_uploads/tiny.txt",
                name="tiny.txt",
                file_type="txt",
                size_bytes=1,
                location="/mnt/nomad/storage/kb_uploads/tiny.txt",
                state="pending",
                articles=0,
                chunks=0,
                priority=False,
                max_chunk_rate=None,
                min_chunk_rate=None,
                last_chunk_rate=None,
                max_article_rate=None,
                min_article_rate=None,
                last_article_rate=None,
                measured_eta_seconds=None,
                ocr_documents=0,
            ),
            _file(
                source="/app/storage/zim/alpha.zim",
                name="alpha.zim",
                size_bytes=100,
                state="pending",
                articles=0,
                chunks=0,
                priority=False,
                max_chunk_rate=10,
                min_chunk_rate=10,
                last_chunk_rate=None,
                max_article_rate=None,
                min_article_rate=None,
                last_article_rate=None,
                measured_eta_seconds=None,
                ocr_documents=0,
            ),
        ]
        groups = (
            ZimDocGroup("wiki", "wiki.zim", True, 10, 3, 1, "", ()),
            ZimDocGroup("open", "open.zim", False, 9, 0, 0, "", ()),
        )
        sections = library_sections(rows, groups, skipped=7, bad=2)
        library = _section(sections, "Library")
        self.assertEqual(library["Files"], "4")
        self.assertEqual(library["Library size"], format_bytes(12_000_100))
        self.assertEqual(library["Places"], "upload 2 · ZIM 2")
        self.assertEqual(library["Status"], "waiting 2 · indexed 1 · partial 1")
        self.assertEqual(library["File types"], "zim 2 · pdf 1 · txt 1")
        self.assertEqual(library["Articles stored"], "105")
        self.assertEqual(library["Chunks stored"], "420")
        self.assertEqual(library["Chunks per article"], "4.0")
        self.assertEqual(library["Prioritized"], "1")
        self.assertEqual(library["Largest file"], f"{format_bytes(10_000_000)} · wiki.zim")
        self.assertEqual(library["Most articles"], "100 · wiki.zim")
        self.assertEqual(library["Most chunks"], "400 · wiki.zim")
        speeds = _section(sections, "Speeds")
        self.assertEqual(speeds["Fastest chk/s"], "10.0 · alpha.zim")
        self.assertEqual(speeds["Slowest chk/s"], "0.5 · scan.pdf")
        self.assertEqual(speeds["Fastest art/min"], "60 · wiki.zim")
        self.assertEqual(speeds["Slowest art/min"], "12 · wiki.zim")
        self.assertEqual(speeds["Median last chk/s"], "2.5")
        self.assertEqual(speeds["Median last art/min"], "30")
        self.assertEqual(speeds["Files with a pace"], "2")
        self.assertEqual(speeds["Longest measured ETA"], "1m · wiki.zim")
        self.assertEqual(speeds["Shortest measured ETA"], "40s · scan.pdf")
        documents = _section(sections, "Inner documents")
        self.assertEqual(documents["Inner documents"], "4 / 10")
        self.assertEqual(documents["Waiting"], "6")
        self.assertEqual(documents["Read with OCR"], "3")
        self.assertEqual(documents["Skipped"], "7")
        self.assertEqual(documents["Bad"], "2")

    def test_rows_are_copies(self):
        with TemporaryDirectory() as directory:
            stats = FileStats(Path(directory) / "file-stats.json")
            stats.note_library("/app/storage/zim/wiki.zim", name="wiki.zim", file_type="zim", size_bytes=20, state="indexed")
            copied = stats.rows()
            self.assertEqual(len(copied), 1)
            copied[0].name = "changed"
            self.assertEqual(stats.get("/app/storage/zim/wiki.zim").name, "wiki.zim")


class CollectionSectionTest(unittest.TestCase):
    def test_one_info_reading_estimates_the_vectors(self):
        view = collection_view(
            {
                "status": "green",
                "points_count": 86,
                "optimizer_status": "ok",
                "config": {
                    "params": {"vectors": {"size": 768, "distance": "Cosine"}},
                    "hnsw_config": {"on_disk": False},
                    "quantization_config": None,
                },
            }
        )
        lines = dict(knowledge_lines("nomad_knowledge_base", view))
        self.assertEqual(lines["Collection"], "nomad_knowledge_base")
        self.assertEqual(lines["Status"], "green")
        self.assertEqual(lines["Points"], "86")
        self.assertEqual(lines["Vector"], "768 · Float32")
        self.assertEqual(lines["Distance"], "Cosine")
        self.assertEqual(lines["Estimated vector size"], f"about {format_bytes(86 * 3072)} · 86 points × 3,072 bytes")
        self.assertEqual(lines["Quantization"], "off")
        self.assertEqual(lines["Vector storage"], "in memory")
        self.assertEqual(lines["Graph"], "in memory")
        self.assertEqual(lines["Optimizer"], "ok")

    def test_quantization_stays_on_the_estimate(self):
        view = collection_view(
            {
                "status": "yellow",
                "points_count": 4,
                "optimizer_status": {"error": "optimize"},
                "config": {
                    "params": {"vectors": {"size": 768, "datatype": "float16", "distance": "Cosine", "on_disk": True}},
                    "hnsw_config": {"on_disk": True},
                    "quantization_config": {"scalar": {"type": "int8"}},
                },
            }
        )
        lines = dict(knowledge_lines("nomad_knowledge_base", view))
        self.assertIn("quantization is on", lines["Estimated vector size"])
        self.assertEqual(lines["Quantization"], "on")
        self.assertEqual(lines["Vector storage"], "on disk")
        self.assertEqual(lines["Graph"], "on disk")
        self.assertEqual(lines["Vector"], "768 · Float16")
        self.assertEqual(lines["Optimizer"], "optimize")
        self.assertIn(format_bytes(4 * 1536), lines["Estimated vector size"])

    def test_a_quiet_collection_and_a_missing_one_stay_separate(self):
        self.assertEqual(
            dict(knowledge_lines("nomad_knowledge_base", None))["Answer"],
            "Asking the collection.",
        )
        quiet = dict(knowledge_lines("nomad_knowledge_base", collection_view(None)))
        self.assertEqual(quiet["Answer"], "The collection did not answer.")
        missing = dict(knowledge_lines("nomad_knowledge_base", view_for_failure(RuntimeError("qdrant 404: missing"))))
        self.assertEqual(missing["Answer"], "The collection is missing.")
        self.assertNotIn("Points", missing)
        refused = read_collection("http://127.0.0.1:9/collections/nomad_knowledge_base", timeout=1)
        self.assertFalse(refused.answered)
        self.assertFalse(refused.missing)

    def test_the_tip_names_the_reading(self):
        tip = TIPS["statistics"].lower()
        self.assertIn("knowledge-base collection", tip)
        self.assertIn("does not start indexing", tip)
        self.assertNotIn("this machine", tip)
