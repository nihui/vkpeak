"""CLI regression tests; pass the built vkpeak executable as the first argument."""

import os
from pathlib import Path
import queue
import re
import signal
import subprocess
import sys
import threading
import time
import unittest


BINARY = str(Path(sys.argv.pop(1) if len(sys.argv) > 1 else 'build/vkpeak').resolve())
GPU_TESTS = os.environ.get('VKPEAK_TEST_GPU') == '1'


class CommandLineTests(unittest.TestCase):
    def run_cli(self, *args):
        env = dict(os.environ, VK_DRIVER_FILES='/nonexistent/vkpeak-test-icd.json',
                   VK_ICD_FILENAMES='/nonexistent/vkpeak-test-icd.json')
        return subprocess.run([BINARY, *args], env=env, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=10)

    def assert_rejected(self, args, message):
        result = self.run_cli(*args)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn(message, result.stdout)
        self.assertNotIn('No vulkan device', result.stdout)

    def test_help_without_gpu(self):
        result = self.run_cli('--help')
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn('--loop', result.stdout)
        self.assertIn('--duration', result.stdout)

    def test_loop_accepts_all_and_default_scenarios(self):
        for args in (('--loop',), ('--loop', '0'), ('--loop', 'all'),
                     ('--loop', '')):
            with self.subTest(args=args):
                result = self.run_cli(*args)
                self.assertIn('No vulkan device', result.stdout)

    def test_copy_scenarios_accepted(self):
        for scenario in ('copy-h2h', 'copy-h2d', 'copy-d2h', 'copy-d2d'):
            with self.subTest(scenario=scenario):
                for selection in (scenario, 'fp32-vec4,' + scenario, scenario + ',fp32-vec4'):
                    result = self.run_cli('--loop', '0', selection)
                    self.assertIn('No vulkan device', result.stdout)

    def test_invalid_duration(self):
        for value in ('0', '-1', 'nan', 'inf', '1e309', '1e308', '1e-999', 'x', '1x', ''):
            with self.subTest(value=value):
                self.assert_rejected(('--loop', '--duration', value, 'fp32-vec4'),
                                     'Invalid --duration')

    def test_missing_duplicate_or_unattached_duration(self):
        self.assert_rejected(('--loop', '--duration'), '--duration requires one')
        self.assert_rejected(('--loop', '--duration', '1', '--duration', '2', 'fp32-vec4'),
                             '--duration requires one')
        self.assert_rejected(('--duration', '1', 'fp32-vec4'), '--duration requires --loop')

    def test_unknown_arguments(self):
        self.assert_rejected(('--unknown',), 'Unknown option')
        self.assert_rejected(('--loop', 'unknown'), 'Unknown scenario')
        self.assert_rejected(('--loop', ' , '), 'Invalid scenario list')
        self.assert_rejected(('0', 'fp32-vec4', 'extra'), 'Usage:')
        self.assert_rejected(('fp32-vec4', 'extra'), 'Usage:')
        self.assert_rejected(('99999999999999999999999999',), 'Invalid device_id')

    def test_valid_syntax_reaches_gpu_initialization(self):
        for args in ((), ('fp32-vec4',), ('0', 'fp32-vec4,fp16-vec4'),
                     ('--loop', 'fp32-vec4'), ('--loop', '0', ' fp32-vec4 '),
                     ('--loop', '0', 'fp32-vec4,fp16-vec4'),
                     ('--loop', ' fp16-vec4, fp32-vec4, fp16-vec4 '),
                     ('0', '--loop', 'fp32-vec4', '--duration', '.5'),
                     ('--duration', '1e1', 'fp16-vec4', '--loop')):
            with self.subTest(args=args):
                result = self.run_cli(*args)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('No vulkan device', result.stdout)


@unittest.skipUnless(GPU_TESTS, 'set VKPEAK_TEST_GPU=1 to run on a real Vulkan device')
class GpuTests(unittest.TestCase):
    def test_one_shot_multiple_scenarios(self):
        result = subprocess.run([BINARY, '0', 'fp32-vec4,fp16-vec4'], text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertNotIn('Loop started', result.stdout)
        for scenario in ('fp32-vec4', 'fp16-vec4'):
            self.assertRegex(result.stdout, scenario + r'\s+= [1-9][0-9.]* GFLOPS')

    def test_timed_loop(self):
        result = subprocess.run([BINARY, '0', 'fp16-vec4', '--loop', '--duration', '1.1'],
                                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                timeout=90)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(result.stdout.count('Loop started'), 1, result.stdout)
        match = re.search(r'Loop stopped: ([0-9.]+) seconds, ([0-9]+) iterations', result.stdout)
        self.assertIsNotNone(match, result.stdout)
        self.assertGreaterEqual(float(match[1]), 1.1)
        self.assertGreater(int(match[2]), 0)

    def test_timed_alternating_loop(self):
        # Reverse the default benchmark order and repeat a name to check that
        # command-line order is preserved and duplicates are calibrated once.
        result = subprocess.run([BINARY, '--loop', '--duration', '2.1', '0',
                                 'fp16-vec4,fp32-vec4,fp16-vec4'], text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(result.stdout.count('Loop started'), 1, result.stdout)
        self.assertIn('(2 scenarios)', result.stdout)
        scores = re.findall(r'^(fp(?:16|32)-vec4)\s+=', result.stdout, re.MULTILINE)
        self.assertEqual(scores, ['fp16-vec4', 'fp32-vec4'], result.stdout)
        summary = next(line for line in result.stdout.splitlines() if line.startswith('Loop stopped:'))
        counts = re.findall(r'(fp(?:16|32)-vec4)=(\d+)', summary)
        self.assertEqual([name for name, _ in counts], ['fp16-vec4', 'fp32-vec4'], summary)
        first, second = [int(count) for _, count in counts]
        self.assertGreater(second, 0, summary)
        self.assertIn(first - second, (0, 1), summary)
        elapsed, total = re.search(r'Loop stopped: ([0-9.]+) seconds, (\d+) iterations', summary).groups()
        self.assertGreaterEqual(float(elapsed), 2.1)
        self.assertEqual(int(total), first + second, summary)

    def interrupt_at(self, scenarios, marker, sig):
        proc = subprocess.Popen([BINARY, '--loop', '0', scenarios], text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        lines = queue.Queue()

        def read_output():
            for line in proc.stdout:
                lines.put(line)
            lines.put(None)

        reader = threading.Thread(target=read_output, daemon=True)
        reader.start()
        output = ''
        try:
            deadline = time.monotonic() + 90
            while marker not in output:
                line = lines.get(timeout=max(.01, deadline - time.monotonic()))
                self.assertIsNotNone(line, output)
                output += line
            self.assertIsNone(proc.poll(), output)
            proc.send_signal(sig)
            self.assertEqual(proc.wait(timeout=15), 0, output)
            reader.join(timeout=5)
            while not lines.empty():
                output += lines.get() or ''
            return output
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            reader.join(timeout=5)
            proc.stdout.close()

    @unittest.skipIf(os.name == 'nt', 'POSIX signal delivery test')
    def test_unlimited_loop_and_signals(self):
        for sig in (signal.SIGINT, signal.SIGTERM):
            with self.subTest(signal=sig):
                scenarios = 'fp16-vec4,fp32-vec4' if sig == signal.SIGINT else 'fp32-vec4'
                output = self.interrupt_at(scenarios, 'Loop:', sig)
                self.assertIn('Loop stopped:', output)
                self.assertEqual(output.count('Loop started'), 1, output)
                if sig == signal.SIGINT:
                    self.assertRegex(output, r'fp16-vec4=[1-9]\d* fp32-vec4=[1-9]\d*')

    @unittest.skipIf(os.name == 'nt', 'POSIX signal delivery test')
    def test_interrupt_calibration_with_cached_scenario(self):
        output = self.interrupt_at('fp32-vec4,fp16-vec4', 'Calibrating fp16-vec4', signal.SIGINT)
        self.assertRegex(output, r'fp32-vec4\s+= [1-9][0-9.]* GFLOPS')
        self.assertNotIn('Loop started', output)

    def test_unsupported_scenario_skipped(self):
        result = subprocess.run([BINARY, '--loop', '--duration', '.1', '0',
                                 'fp32-vec4,fp4-matrix'], text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90)
        if 'Skipping unsupported scenario fp4-matrix' not in result.stdout:
            self.skipTest('device supports fp4-matrix; no unsupported scenario to test')
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertRegex(result.stdout, r'fp32-vec4\s+= [1-9][0-9.]* GFLOPS')
        self.assertIn('(1 scenarios)', result.stdout)
        self.assertIn('Loop stopped:', result.stdout)
        result = subprocess.run([BINARY, '--loop', '--duration', '.1', '0', 'fp4-matrix'],
                                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn('No supported scenarios to loop', result.stdout)
        self.assertNotIn('Loop started', result.stdout)

    def test_copy_loops(self):
        for scenario in ('copy-h2h', 'copy-h2d', 'copy-d2h', 'copy-d2d'):
            with self.subTest(scenario=scenario):
                result = subprocess.run([BINARY, '--loop', '--duration', '2.5', '0', scenario],
                                        text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        timeout=60)
                self.assertEqual(result.returncode, 0, result.stdout)
                self.assertGreaterEqual(len(re.findall(r'^' + scenario + r'\s+=',
                                                       result.stdout, re.MULTILINE)), 2, result.stdout)
                self.assertIn('Loop stopped:', result.stdout)

    def test_mixed_compute_copy_loop(self):
        result = subprocess.run([BINARY, '--loop', '--duration', '2.5', '0',
                                 'fp32-vec4,copy-d2d'], text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertRegex(result.stdout, r'fp32-vec4=[1-9]\d* copy-d2d=[1-9]\d*')
        self.assertRegex(result.stdout, r'copy-d2d\s+= [1-9][0-9.]* GBPS')

    @unittest.skipIf(os.name == 'nt', 'POSIX signal delivery test')
    def test_copy_loop_signal(self):
        output = self.interrupt_at('copy-h2h', ' GBPS', signal.SIGTERM)
        self.assertIn('Loop stopped:', output)

    def test_all_scenarios_loop(self):
        result = subprocess.run([BINARY, '--loop', '--duration', '.1', '0', 'all'],
                                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                timeout=240)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn('Loop stopped:', result.stdout)
        self.assertRegex(result.stdout, r'fp32-scalar=[1-9]\d*')
        for scenario in ('copy-h2h', 'copy-h2d', 'copy-d2h', 'copy-d2d'):
            self.assertIn(scenario + '=', result.stdout)


if __name__ == '__main__':
    unittest.main()
