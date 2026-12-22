"""Memory failures during local CSV trial preparation and execution."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
HOOK = """
import runpy
import sys
from unittest.mock import patch

from agentic_automl import core, proposal
phase = sys.argv.pop(1)

def oom(*args, **kwargs):
    raise MemoryError('private allocation detail')

if phase == 'draft':
    change = patch.object(proposal, 'check_csv', side_effect=oom)
elif phase == 'staging':
    def dump(bundle, path):
        path.write_bytes(b'incomplete')
        oom()
    change = patch('joblib.dump', side_effect=dump)
else:
    original = core.run
    def after_publish(*args, **kwargs):
        original(*args, **kwargs)
        oom()
    change = patch.object(core, 'run', side_effect=after_publish)
with change:
    runpy.run_module('agentic_automl', run_name='__main__', alter_sys=True)
"""


class TrialMemoryTest(unittest.TestCase):
    def test_failure_notes_do_not_invent_output_state(self):
        for phase in ('draft', 'staging', 'published'):
            with self.subTest(phase=phase), tempfile.TemporaryDirectory() as td:
                folder = Path(td)
                output = folder / 'trial'
                note = folder / 'notes.txt'
                note.write_bytes(b'unchanged')
                command = 'draft-csv' if phase == 'draft' else 'run'
                args = [command, '--csv', 'examples/parcel-routing/training.csv',
                        '--target', 'route', '--goal', 'Route parcels', '--budget', '16',
                        '--output', str(output)]
                if command == 'run':
                    args.extend(['--batch-size', '16', '--learners', 'logistic'])
                p = subprocess.run([sys.executable, '-c', HOOK, phase, *args],
                                   cwd=ROOT, text=True, capture_output=True, timeout=45)
                self.assertEqual(p.returncode, 2, p.stderr)
                self.assertEqual(p.stdout, '')
                self.assertIn('Not enough memory', p.stderr)
                self.assertNotIn('Traceback', p.stderr)
                self.assertNotIn('private allocation detail', p.stderr)
                if phase == 'draft':
                    self.assertIn('No training was started', p.stderr)
                else:
                    self.assertIn('Check the output folder', p.stderr)
                    self.assertIn('No retry was started', p.stderr)
                    self.assertNotIn('No training was started', p.stderr)
                self.assertEqual(set(folder.iterdir()),
                                 {note, output} if phase == 'published' else {note})
                if phase == 'published':
                    self.assertGreater((output / 'model.joblib').stat().st_size, 0)
                self.assertEqual(note.read_bytes(), b'unchanged')
