import os
import subprocess
import sys
import unittest

from photonpilot_worker import worker


@unittest.skipUnless(os.name == "nt", "Windows job objects")
class WindowsTreeTests(unittest.TestCase):
    def probe(self, early):
        import _winapi as win

        code = (
            "import subprocess,sys,time;"
            "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(45) # pp65probe']);"
            "print(p.pid,flush=True);"
            f"time.sleep({0 if early else 45})"
        )
        launch = worker.start_job
        parent = launch([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
        self.addCleanup(parent.stdout.close)
        self.addCleanup(parent.wait, 5)
        self.addCleanup(parent.kill)
        child = win.OpenProcess(0x100001, False, int(parent.stdout.readline()))

        def cleanup():
            try:
                if win.WaitForSingleObject(child, 0) == win.WAIT_TIMEOUT:
                    win.TerminateProcess(child, 1)
                    self.assertEqual(win.WaitForSingleObject(child, 5000), 0)
            finally:
                win.CloseHandle(child)

        self.addCleanup(cleanup)
        if early:
            self.assertEqual(parent.wait(5), 0)
        else:
            self.assertIsNone(parent.poll())
        self.assertEqual(win.WaitForSingleObject(child, 0), win.WAIT_TIMEOUT)
        worker.terminate_tree(parent)
        self.assertEqual(win.WaitForSingleObject(child, 3000), 0)
        self.assertIsNotNone(parent.poll())
        worker.terminate_tree(parent)

    def test_parent_exited(self):
        self.probe(True)

    def test_running_tree(self):
        self.probe(False)

    def test_assignment_failure_closes_job_and_reaps_suspended_parent(self):
        from unittest.mock import patch
        from photonpilot_worker import windows_job as job

        parents = []
        popen = subprocess.Popen

        def capture(*args, **kwargs):
            parents.append(popen(*args, **kwargs))
            return parents[-1]

        with patch.object(job, "assign", return_value=False), \
             patch.object(job, "close", wraps=job.close) as close, \
             patch.object(subprocess, "Popen", side_effect=capture):
            with self.assertRaises(OSError):
                worker.start_job([sys.executable, "-c", "pass"])
            close.assert_called_once()
            self.assertIsNotNone(parents[0].poll())

    def test_close_failure_retries_without_double_close(self):
        from unittest.mock import patch
        from photonpilot_worker import windows_job as job

        parent = worker.start_job([sys.executable, "-c", "pass"])
        self.addCleanup(worker.terminate_tree, parent)
        parent.wait(5)
        with patch.object(job, "close", return_value=False):
            worker.terminate_tree(parent)
        with patch.object(job, "close", wraps=job.close) as close:
            worker.terminate_tree(parent)
            worker.terminate_tree(parent)
            close.assert_called_once()
