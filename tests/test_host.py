"""Host meter readings. These tests do not open a window or query a GPU."""

import inspect
import json
import unittest

from nomad_turbo.discover import Install, load_install
from nomad_turbo.host import (
    DiskMeter,
    GpuRow,
    HostPoint,
    assemble,
    choose_gpu,
    cpu_caption,
    cpu_percent,
    cpu_times,
    device_for_mount,
    disk_caption,
    disk_series,
    disk_io_ms,
    disk_sectors,
    qdrant_storage_source,
    gpu_caption,
    io_megabytes,
    measure_disks,
    mem_bytes,
    parse_gpu_csv,
    pick_cpu_temp,
    plot_segments,
    rate_ceiling,
    shown_history,
    storage_disks,
    vram_caption,
)


MOUNTINFO = """\
57 34 9:0 / /mnt/nomad rw - xfs /dev/md0 rw
61 34 9:0 /storage /opt/project-nomad/storage rw - xfs /dev/md0 rw
62 61 9:0 /zim /opt/project-nomad/storage/zim rw - xfs /dev/md0 rw
65 61 259:2 /opt/project-nomad/ollama /opt/project-nomad/storage/ollama rw - ext4 /dev/nvme0n1p2 rw
66 61 259:2 /opt/project-nomad/qdrant /opt/project-nomad/storage/qdrant rw - ext4 /dev/mapper/data rw
80 61 8:1 /maps /opt/project-nomad/storage/maps rw - ext4 /dev/sda1 rw
"""


def _install() -> Install:
    return Install(
        admin_container="nomad_admin",
        admin_image="project-nomad:test",
        network="nomad",
        redis_host="redis",
        redis_port=6379,
        redis_container="nomad_redis",
        mysql_container="nomad_mysql",
        qdrant_url="http://127.0.0.1:9",
        ollama_image="ollama/ollama:test",
        ollama_container="nomad_ollama",
        models_dir="/tmp/nomad-turbo-test-models",
        storage_host="/opt/project-nomad/storage",
    )


class HostReadingTest(unittest.TestCase):
    def test_cpu_percent_uses_the_delta_and_skips_the_first_sample(self):
        self.assertEqual(cpu_times("cpu  10 0 10 80 0 0 0\ncpu0 1 0 1 8 0\n"), (100, 80))
        self.assertIsNone(cpu_percent(None, (100, 80)))
        self.assertEqual(cpu_percent((100, 80), (200, 130)), 50.0)
        self.assertEqual(cpu_percent((100, 80), (100, 80)), None)

    def test_memory_is_total_minus_available(self):
        used, total = mem_bytes("MemTotal: 1000 kB\nMemAvailable: 250 kB\n")
        self.assertEqual((used, total), (750 * 1024, 1000 * 1024))

    def test_a_missing_gpu_reading_is_not_zero(self):
        rows = parse_gpu_csv("0, [N/A], [N/A], 16311, 549\n1, 80, 48, 8192, 100\n")
        self.assertIsNone(rows[0].util)
        self.assertIsNone(rows[0].temp)
        self.assertEqual(rows[0].used_mib, 549)
        chosen = choose_gpu(rows)
        self.assertEqual(chosen.index, 0)
        point, _cpu = assemble(
            previous_cpu=(100, 50),
            cpu_text="cpu  20 0 20 60 0\n",
            mem_text="MemTotal: 2048 kB\nMemAvailable: 1024 kB\n",
            cpu_temp=None,
            gpus=[rows[0]],
            disks=(),
        )
        self.assertIsNone(point.gpu)
        self.assertIsNone(point.gpu_temp)
        self.assertEqual(point.vram_used, 549)
        self.assertNotIn("°", gpu_caption(point))
        self.assertNotIn("0°", cpu_caption(point))
        self.assertIn("549", vram_caption(point))
        absent, _cpu = assemble(
            previous_cpu=None,
            cpu_text="cpu  1 0 1 1 0\n",
            mem_text="",
            cpu_temp=None,
            gpus=[],
        )
        self.assertFalse(absent.gpu_present)
        self.assertIn("No GPU detected", gpu_caption(absent))
        self.assertEqual(vram_caption(absent), "vRAM —")

    def test_cpu_temperature_prefers_the_package_sensor(self):
        chips = [
            ("nvme", [("Composite", 38000)]),
            ("k10temp", [("Tccd1", 50000), ("Tctl", 62000)]),
            ("amdgpu", [("edge", 40000)]),
        ]
        self.assertEqual(pick_cpu_temp(chips), 62.0)
        self.assertIsNone(pick_cpu_temp([("nvme", [("Composite", 38000)])]))

    def test_the_library_mount_wins_over_a_directory_inside_it(self):
        self.assertEqual(device_for_mount("/opt/project-nomad/storage", MOUNTINFO), "md0")
        self.assertEqual(
            device_for_mount("/opt/project-nomad/storage/ollama", MOUNTINFO),
            "nvme0n1p2",
        )
        stats = " 9 0 md0 1 0 100 0 1 0 400 0\n 259 2 nvme0n1p2 1 0 8 0 1 0 16 0\n"
        self.assertEqual(disk_sectors(stats, "md0"), (100, 400))
        self.assertIsNone(disk_io_ms(stats, "md0"))
        timed = " 259 2 nvme0n1p2 1 0 8 0 1 0 16 0 0 500 0\n"
        self.assertEqual(disk_io_ms(timed, "nvme0n1p2"), 500)
        self.assertEqual(disk_io_ms(timed, "259:2"), 500)
        self.assertEqual(
            qdrant_storage_source(
                '[{"Mounts":[{"Destination":"/qdrant/storage","Source":"/data/qdrant"}]}]'
            ),
            "/data/qdrant",
        )
        self.assertIsNone(qdrant_storage_source(""))
        self.assertIsNone(qdrant_storage_source("not json"))
        self.assertIsNone(io_megabytes(None, (100, 400), 1))
        read, write = io_megabytes((100, 400), (100 + 2000, 400 + 1000), 1)
        self.assertAlmostEqual(read, 2000 * 512 / 1_000_000)
        self.assertAlmostEqual(write, 1000 * 512 / 1_000_000)

    def test_the_newest_sample_is_at_the_right_and_a_gap_breaks_the_line(self):
        segments = plot_segments([10.0, None, 90.0], 100, 40, 0, 100)
        self.assertEqual(len(segments), 2)
        self.assertLess(segments[0][0][0], segments[1][0][0])
        self.assertLess(segments[1][0][1], segments[0][0][1])

    def test_a_folder_on_another_device_gets_its_own_line(self):
        rows = storage_disks("/opt/project-nomad/storage", MOUNTINFO)
        self.assertEqual(rows[0], ("Library", "/opt/project-nomad/storage", "9:0"))
        labels = [row[0] for row in rows]
        self.assertEqual(labels, ["Library", "maps", "ollama, qdrant"])
        self.assertEqual(rows[1][2], "8:1")
        self.assertEqual(rows[2][2], "259:2")
        one = "61 34 9:0 / /data rw - xfs /dev/md0 rw\n"
        self.assertEqual(storage_disks("/data", one), [("Library", "/data", "9:0")])
        stats = " 9 0 md0 1 0 100 0 1 0 400 0\n 259 2 dm-0 1 0 8 0 1 0 16 0\n"
        self.assertEqual(disk_sectors(stats, "9:0"), (100, 400))
        self.assertEqual(disk_sectors(stats, "259:2"), (8, 16))
        meters, current = measure_disks(
            [("Library", "/no/such/library", "9:0"), ("qdrant", "/no/such/qdrant", "259:2")],
            stats,
            {},
            None,
        )
        self.assertIsNone(meters[0].used)
        self.assertIsNone(meters[0].read_mbs)
        later = " 9 0 md0 1 0 2100 0 1 0 1400 0\n 259 2 dm-0 1 0 8 0 1 0 20016 0\n"
        meters, _current = measure_disks(
            [("Library", "/no/such/library", "9:0"), ("qdrant", "/no/such/qdrant", "259:2")],
            later,
            current,
            1,
        )
        self.assertAlmostEqual(meters[0].read_mbs, 2000 * 512 / 1_000_000)
        self.assertAlmostEqual(meters[1].write_mbs, 20000 * 512 / 1_000_000)
        point = HostPoint(
            disks=(
                DiskMeter("Library", 10 << 30, 40 << 30, 1.5, 2.0),
                DiskMeter("qdrant", None, None, None, None),
            )
        )
        text = disk_caption(point)
        self.assertEqual(
            text.splitlines()[0],
            "Library  10.0 GiB / 40.0 GiB   Read 1.50 MB/s · Write 2.00 MB/s",
        )
        self.assertIn("qdrant  —   Read — · Write —", text.splitlines()[1])
        self.assertEqual(disk_caption(None), "Disk")
        self.assertEqual(disk_caption(HostPoint()), "Disk")
        self.assertEqual(rate_ceiling([None, 0.0]), 1.0)
        self.assertAlmostEqual(rate_ceiling([10.0, None, 20.0]), 23.0)
        series = disk_series(
            [
                HostPoint(disks=(DiskMeter("Library", read_mbs=None, write_mbs=None),)),
                HostPoint(
                    disks=(
                        DiskMeter("Library", read_mbs=1.0, write_mbs=2.0),
                        DiskMeter("qdrant", read_mbs=3.0, write_mbs=4.0),
                    )
                ),
            ]
        )
        self.assertEqual([row[0] for row in series], ["Library", "qdrant"])
        self.assertEqual(series[0][1], [None, 1.0])
        self.assertEqual(series[0][2], [None, 2.0])
        self.assertEqual(series[1][1], [None, 3.0])
        self.assertEqual(series[1][2], [None, 4.0])
        self.assertEqual(disk_series([]), [])
        self.assertEqual(disk_series([HostPoint()]), [])
        from nomad_turbo.host_window import HostPanel

        panel = inspect.getsource(HostPanel)
        self.assertIn("_draw_disk", panel)
        self.assertIn("_READ", panel)
        self.assertIn("_WRITE", panel)
        self.assertNotIn("self.disk_label", panel)

    def test_a_live_sample_beats_a_saved_reading(self):
        saved = (HostPoint(cpu=10),)
        live = (HostPoint(cpu=10), HostPoint(cpu=40))
        self.assertEqual(shown_history(None, saved, live), live)
        self.assertEqual(shown_history(saved, None, live), saved)
        self.assertEqual(shown_history(None, saved, ()), saved)
        self.assertEqual(shown_history(None, None, ()), ())

    def test_the_host_window_place_round_trips_and_is_not_a_gpu_name(self):
        install = _install()
        install.host_open = True
        install.host_x = 30
        install.host_y = 40
        install.host_width = 500
        install.host_height = 700
        again = Install.from_json(install.to_json())
        self.assertTrue(again.host_open)
        self.assertEqual((again.host_x, again.host_y, again.host_width, again.host_height), (30, 40, 500, 700))
        closed = Install.from_json(install.to_json().replace('"host_open": true', '"host_open": false'))
        self.assertFalse(closed.host_open)
        data = json.loads(install.to_json())
        del data["host_width"]
        del data["host_x"]
        restored = Install.from_json(json.dumps(data))
        self.assertEqual(restored.host_width, 0)
        self.assertIsNone(restored.host_x)
        source = inspect.getsource(load_install)
        for key in (
            "host_open",
            "host_x",
            "host_y",
            "host_width",
            "host_height",
            "index_order",
            "qdrant_datatype",
            "qdrant_quantization",
            "qdrant_hnsw_on_disk",
            "qdrant_graph_auto",
            "qdrant_vectors_on_disk",
            "qdrant_vectors_auto",
        ):
            self.assertIn(f'"{key}"', source)
        for key in ("window_x", "window_y", "window_width", "window_height", "window_max"):
            self.assertIn(f'"{key}"', source)
        install.window_x = 12
        install.window_y = 24
        install.window_width = 1300
        install.window_height = 900
        install.window_max = True
        framed = Install.from_json(install.to_json())
        self.assertEqual(
            (framed.window_x, framed.window_y, framed.window_width, framed.window_height, framed.window_max),
            (12, 24, 1300, 900, True),
        )
        blob = inspect.getsource(assemble) + inspect.getsource(choose_gpu)
        self.assertNotIn("5060", blob)
        self.assertNotIn("RTX", blob)
        self.assertIsInstance(HostPoint(), HostPoint)
        self.assertIsInstance(GpuRow(0, None, None, 1, 0), GpuRow)
