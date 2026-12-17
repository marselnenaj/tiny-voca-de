"""Regression tests for Node worker timeouts/cleanup and ZipFile handle management."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]


class NodeWorkerTests(unittest.TestCase):
    def test_worker_timeout_terminates_stalled_process_and_surfaces_stderr(self):
        from tiny_voca import text_de

        stalled_cmd = [
            sys.executable,
            "-c",
            "import sys, time; sys.stderr.write('simulated stall\\n'); sys.stderr.flush(); time.sleep(30)",
        ]
        worker = text_de._Worker(command=stalled_cmd, timeout=0.3)
        try:
            with self.assertRaises(TimeoutError) as ctx:
                worker.ask({"text": "Hallo"})
            self.assertIn("timed out", str(ctx.exception))
            self.assertIn("simulated stall", str(ctx.exception))
            self.assertIsNotNone(worker.process.poll())
            self.assertNotIn(worker, text_de._active_workers)
        finally:
            worker.close()

    def test_worker_exit_reports_stderr_diagnostics(self):
        from tiny_voca import text_de

        failing_cmd = [
            sys.executable,
            "-c",
            "import sys; sys.stderr.write('boom on boot\\n'); sys.stderr.flush(); sys.exit(1)",
        ]
        worker = text_de._Worker(command=failing_cmd, timeout=5.0)
        try:
            with self.assertRaises(RuntimeError) as ctx:
                worker.ask({"text": "Hallo"})
            self.assertIn("boom on boot", str(ctx.exception))
            self.assertNotIn(worker, text_de._active_workers)
        finally:
            worker.close()

    def test_close_all_workers_cleans_up_registered_workers(self):
        from tiny_voca import text_de

        echo_cmd = [
            sys.executable,
            "-c",
            "import json, sys\n"
            "for line in sys.stdin:\n"
            "    req = json.loads(line)\n"
            "    print(json.dumps({'id': req['id'], 'ipa': 'ok', 'runs': 1}), flush=True)\n",
        ]
        worker = text_de._Worker(command=echo_cmd, timeout=5.0)
        self.assertEqual(worker.ask({"text": "Hallo"})["ipa"], "ok")
        self.assertIn(worker, text_de._active_workers)
        text_de._close_all_workers()
        self.assertNotIn(worker, text_de._active_workers)
        self.assertIsNotNone(worker.process.poll())


@unittest.skipUnless(importlib.util.find_spec("soundfile"), "needs soundfile")
class PrepareZipTests(unittest.TestCase):
    def test_zip_cache_is_bounded_and_closes_evicted_handles(self):
        sys.path.insert(0, str(ROOT / "tools"))
        try:
            import prepare_de
        finally:
            sys.path.remove(str(ROOT / "tools"))

        prepare_de.close_zip_cache()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                opened = []
                for idx in range(prepare_de._MAX_OPEN_ZIPS + 2):
                    zp = Path(tmp) / f"archive-{idx}.zip"
                    with zipfile.ZipFile(zp, "w") as zf:
                        zf.writestr("book/metadata.csv", "001|Hallo Welt\n")
                        zf.writestr("book/wavs/001.wav", b"RIFF" + b"\x00" * 100)
                    rows = list(prepare_de.hui_rows(zp, "F", hours=1))
                    self.assertEqual(len(rows), 1)
                    opened.append(prepare_de._open_zip(zp))

                self.assertLessEqual(len(prepare_de._zip_cache), prepare_de._MAX_OPEN_ZIPS)
                self.assertIsNone(opened[0].fp)
                self.assertIsNone(opened[1].fp)
                self.assertIsNotNone(opened[-1].fp)
        finally:
            prepare_de.close_zip_cache()
            self.assertEqual(len(prepare_de._zip_cache), 0)


if __name__ == "__main__":
    unittest.main()
