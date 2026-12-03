"""Regression checks for resume, process cleanup, HTTP errors, identifiers and preflight."""
from contextlib import redirect_stderr
import http.client
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import urllib.error
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))
from MegaASR.model import text_response
from qa_pipeline import ChatClient, evaluate_qa, read_jsonl
from qa_model_worker import load_resume
from serial_model_stages import run_model_stage, stop_process_group
from voicebench_sdqa import OfficialGPTGrader, verify_resources
from flag_wer_audio import export_flagged_audio, source_identifier
import eval_qa_pipeline
from test_qa_pipeline import fixture


class Client:
    def generate(self, messages):
        return dict(response='4', finish_reason='stop', error=None, latency_seconds=.1)


def write_wav(path):
    with wave.open(str(path), 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b'\x00\x00' * 160)


class ResumeFileTests(unittest.TestCase):
    def test_non_voicebench_resume_reads_the_recorded_output_file(self):
        rows, predictions = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prefix, model = root / 'old', root / 'model'
            prefix.mkdir()
            model.mkdir()
            manifest = root / 'manifest.jsonl'
            manifest.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            # A direct exact_match run writes persample.jsonl, not generation.jsonl.
            saved = evaluate_qa(rows, predictions, Client(), ['judge'], prefix / 'persample.jsonl')[:1]
            (prefix / 'persample.jsonl').write_text(json.dumps(saved[0]) + '\n')
            (model / 'model_provenance.json').write_text(json.dumps(dict(revision='a' * 40)))
            source = dict(model_path=str(model), model_revision='a' * 40, manifest=str(manifest), backend='vllm',
                          device='cpu', model_name=None, max_model_len=8192, max_tokens=256, temperature=0,
                          voicebench=False, policies=['judge'], engine_options={},
                          output_records=str(prefix / 'persample.jsonl'))
            (prefix / 'qa_worker_config.json').write_text(json.dumps(source))
            config = dict(source, resume_dir=str(prefix), output_records=str(root / 'new' / 'persample.jsonl'))
            actual, receipt = load_resume(config, rows, predictions)
            self.assertEqual(actual, saved)
            self.assertEqual(receipt['n_records'], 1)


@unittest.skipUnless(hasattr(os, 'killpg'), 'POSIX process groups required')
class ProcessCleanupTests(unittest.TestCase):
    CHILD = ('import os, signal, subprocess, sys, time\n'
             'child = subprocess.Popen([sys.executable, "-c", '
             '"import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); '
             'open(\\"{ready}\\", \\"w\\").close(); time.sleep(600)"])\n'
             'while not os.path.exists("{ready}"): time.sleep(.05)\n'
             'print(child.pid, flush=True)\n')

    def test_child_that_ignores_sigterm_is_killed_before_return(self):
        with tempfile.TemporaryDirectory() as tmp:
            ready = Path(tmp) / 'ready'
            process = subprocess.Popen([sys.executable, '-c', self.CHILD.format(ready=ready)],
                                       stdout=subprocess.PIPE, text=True, start_new_session=True)
            child = int(process.stdout.readline())
            process.stdout.close()
            process.wait()
            started = time.monotonic()
            outcome = stop_process_group(process, grace_seconds=1)
            self.assertEqual(outcome, 'killed')
            self.assertLess(time.monotonic() - started, 20)
            with self.assertRaises(ProcessLookupError):
                os.killpg(process.pid, 0)
            with self.assertRaises(ProcessLookupError):
                os.kill(child, 0)

    def test_stage_event_is_recorded_when_the_gpu_check_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checks = iter([dict(active_compute_processes=[])])
            def idle(uuids):
                try:
                    return next(checks)
                except StopIteration:
                    raise RuntimeError('The allocated GPU is still occupied')
            with patch('serial_model_stages.allocated_gpu_uuids', return_value={'GPU-x'}), \
                 patch('serial_model_stages.wait_gpu_idle', side_effect=idle):
                with self.assertRaisesRegex(RuntimeError, 'still occupied'):
                    run_model_stage('stage', [sys.executable, '-c', 'pass'], root / 'log', root / 'events.jsonl',
                                    gpu_audit=True)
            event = json.loads((root / 'events.jsonl').read_text())
            self.assertEqual(event['returncode'], 0)
            self.assertEqual(event['leftover_processes'], 'none')


class HTTPFailureTests(unittest.TestCase):
    def test_truncated_response_becomes_a_row_error(self):
        client = ChatClient('http://127.0.0.1:9/v1/chat/completions', 'model')
        with patch.object(client.opener, 'open', side_effect=http.client.IncompleteRead(b'{"choi')):
            result = client.generate([dict(role='user', content='question')])
        self.assertEqual(result['error'], 'IncompleteRead')
        self.assertIsNone(result['response'])

    def test_one_rejected_request_does_not_stop_later_items(self):
        with patch.dict(os.environ, OPENAI_API_KEY='TEST'):
            grader = OfficialGPTGrader()
            bad = urllib.error.HTTPError('u', 400, 'bad request', {}, io.BytesIO(b'{}'))
            good = io.BytesIO(json.dumps(dict(model='m', choices=[dict(message=dict(content='Yes'))] * 3)).encode())
            with patch.object(grader.opener, 'open', side_effect=[bad, good]), \
                 patch('voicebench_sdqa.time.sleep') as sleep:
                first = grader.grade(dict(prompt='q', reference='a', response='a'))
                second = grader.grade(dict(prompt='q2', reference='a', response='a'))
        sleep.assert_not_called()
        self.assertEqual(first['http_status'], 400)
        self.assertIsNone(grader.fatal_error)
        self.assertEqual(second['votes'], ['Yes'] * 3)

    def test_authentication_failure_stops_every_item(self):
        with patch.dict(os.environ, OPENAI_API_KEY='TEST'):
            grader = OfficialGPTGrader()
            denied = urllib.error.HTTPError('u', 401, 'unauthorized', {}, io.BytesIO(b'{}'))
            with patch.object(grader.opener, 'open', side_effect=denied) as request:
                grader.grade(dict(prompt='q', reference='a', response='a'))
                grader.grade(dict(prompt='q2', reference='a', response='a'))
        self.assertEqual(request.call_count, 1)

    def test_truncated_grading_response_is_retried_not_raised(self):
        with patch.dict(os.environ, OPENAI_API_KEY='TEST'):
            grader = OfficialGPTGrader()
            good = io.BytesIO(json.dumps(dict(model='m', choices=[dict(message=dict(content='No'))] * 3)).encode())
            with patch.object(grader.opener, 'open', side_effect=[http.client.IncompleteRead(b''), good]), \
                 patch('voicebench_sdqa.time.sleep'):
                result = grader.grade(dict(prompt='q', reference='a', response='a'))
        self.assertEqual(result['votes'], ['No'] * 3)


class PinnedResourceTests(unittest.TestCase):
    def test_self_consistent_but_unpinned_resources_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            pinned = json.loads((ROOT / 'third_party/voicebench_sdqa/PEDANT_RESOURCES.json').read_text())
            import hashlib
            hashes = {}
            for name in pinned['sha256']:
                (folder / name).write_bytes(b'other classifier')
                hashes[name] = hashlib.sha256(b'other classifier').hexdigest()
            (folder / 'PROVENANCE.json').write_text(json.dumps(dict(pinned, sha256=hashes)))
            with self.assertRaisesRegex(ValueError, 'pinned'):
                verify_resources(folder)
            (folder / 'PROVENANCE.json').write_text(json.dumps(pinned))
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                verify_resources(folder)


class IdentifierTests(unittest.TestCase):
    def test_utt_id_and_blank_lines_join_the_same_way_everywhere(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_wav(root / 'sep.wav')
            write_wav(root / 'mix.wav')
            rows = [dict(utt_id='utt-a', text='first', audio_sep='sep.wav', audio_mix='mix.wav'),
                    dict(text='second', audio_sep='sep.wav', audio_mix='mix.wav')]
            manifest = root / 'manifest.jsonl'
            # Blank first line: physical line numbers are 1 and 3.
            manifest.write_text('\n' + json.dumps(rows[0]) + '\n\n' + json.dumps(rows[1]) + '\n')
            records = [dict(sample_id=source_identifier(row, line), reference=row['text'],
                            generated_transcription='wrong words entirely', wer=1.0, label_wer=1.0,
                            effective_action='REJECT', audio_sep=str(root / 'sep.wav'),
                            audio_mix=str(root / 'mix.wav'))
                       for line, row in [(1, rows[0]), (3, rows[1])]]
            self.assertEqual([r['sample_id'] for r in records], ['utt-a', 3])
            summary = export_flagged_audio(records, root / 'flagged', threshold=.5, input_manifest=manifest)
            self.assertEqual(summary['n_flagged'], 2)

    def test_line_separator_characters_stay_inside_a_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'rows.jsonl'
            text = 'line separator \u0085 next'
            path.write_text(json.dumps(dict(text=text), ensure_ascii=False) + '\n', encoding='utf-8')
            self.assertEqual(read_jsonl(path), [dict(text=text)])


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        rows, _ = fixture()
        self.manifest = self.root / 'manifest.jsonl'
        self.manifest.write_text(''.join(json.dumps(row) + '\n' for row in rows))

    def tearDown(self):
        self.tmp.cleanup()

    def fake_python(self, code):
        path = self.root / f'python-{code}'
        path.write_text(f'#!/bin/sh\necho "fake Python.h check"\nexit {code}\n')
        path.chmod(0o755)
        return path

    def run_main(self, *extra):
        return eval_qa_pipeline.main(['--manifest', str(self.manifest), '--checkpoint', 'unused',
                                      '--out-dir', str(self.root / 'out'), *extra])

    def test_bad_endpoint_fails_before_any_stage(self):
        with patch('eval_qa_pipeline.run_model_stage') as stage, self.assertRaises(ValueError):
            self.run_main('--qa-endpoint', 'localhost:8000/v1/chat/completions', '--qa-model', 'm')
        stage.assert_not_called()
        self.assertFalse((self.root / 'out').exists())

    def test_missing_model_and_missing_headers_fail_before_any_stage(self):
        model = self.root / 'model'
        model.mkdir()
        with patch('eval_qa_pipeline.run_model_stage') as stage:
            with self.assertRaisesRegex(SystemExit, 'config.json'):
                self.run_main('--qa-model-path', str(model))
            (model / 'config.json').write_text('{}')
            with self.assertRaisesRegex(SystemExit, 'Python.h'):
                self.run_main('--qa-model-path', str(model), '--qa-python', str(self.fake_python(3)))
        stage.assert_not_called()
        self.assertFalse((self.root / 'out').exists())

    @unittest.skipUnless(hasattr(os, 'killpg'), 'POSIX shell required')
    def test_header_check_reports_a_working_interpreter(self):
        check = eval_qa_pipeline.check_python_headers(self.fake_python(0), 'QA response')
        self.assertEqual(check['result'], 'fake Python.h check')


@unittest.skipUnless(hasattr(os, 'killpg'), 'POSIX executables required')
class FlashInferSamplerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        cuda = patch.object(text_response, 'DEFAULT_CUDA_HOME', str(self.root / 'no-cuda'))
        cuda.start()
        self.addCleanup(cuda.stop)

    def tool(self, folder, name, mode=0o755):
        directory = self.root / folder
        directory.mkdir(exist_ok=True)
        (directory / name).write_text('#!/bin/sh\n')
        (directory / name).chmod(mode)
        return directory

    def configure(self, environ):
        with redirect_stderr(io.StringIO()) as stderr:
            record = text_response.configure_flashinfer_sampler(environ)
        return record, stderr.getvalue()

    def test_missing_ninja_turns_off_the_flashinfer_sampler(self):
        environ = dict(PATH=str(self.tool('bin', 'nvcc')))
        record, message = self.configure(environ)
        self.assertEqual(environ['VLLM_USE_FLASHINFER_SAMPLER'], '0')
        self.assertEqual((record['source'], record['ninja']), ('missing_build_tools', None))
        self.assertIn('ninja not found', message)

    def test_ninja_file_without_execute_permission_counts_as_missing(self):
        # The reported failure was "Permission denied: 'ninja'" during vLLM engine startup.
        self.tool('bin', 'nvcc')
        environ = dict(PATH=str(self.tool('bin', 'ninja', mode=0o644)))
        record, _ = self.configure(environ)
        self.assertEqual((record['source'], environ['VLLM_USE_FLASHINFER_SAMPLER']), ('missing_build_tools', '0'))

    def test_cuda_home_without_nvcc_counts_as_missing_even_with_nvcc_on_path(self):
        self.tool('bin', 'ninja')
        (self.root / 'cuda').mkdir()
        environ = dict(PATH=str(self.tool('bin', 'nvcc')), CUDA_HOME=str(self.root / 'cuda'))
        record, message = self.configure(environ)
        self.assertEqual((record['source'], record['nvcc']), ('missing_build_tools', None))
        self.assertIn('nvcc not found', message)

    def test_both_tools_keep_the_vllm_default(self):
        self.tool('bin', 'ninja')
        environ = dict(PATH=str(self.tool('bin', 'nvcc')))
        record, message = self.configure(environ)
        self.assertNotIn('VLLM_USE_FLASHINFER_SAMPLER', environ)
        self.assertEqual(record['source'], 'vllm_default')
        self.assertEqual(record['nvcc'], str(self.root / 'bin' / 'nvcc'))
        self.assertEqual(message, '')

    def test_explicit_setting_is_kept(self):
        environ = dict(PATH=str(self.root), VLLM_USE_FLASHINFER_SAMPLER='1')
        record, _ = self.configure(environ)
        self.assertEqual(environ['VLLM_USE_FLASHINFER_SAMPLER'], '1')
        self.assertEqual((record['source'], record['VLLM_USE_FLASHINFER_SAMPLER']), ('environment', '1'))

    def test_setting_is_in_place_before_the_engine_starts_and_is_recorded(self):
        seen = {}

        class LLM:
            def __init__(self, **kwargs):
                seen.update({name: os.environ.get(name) for name in
                             ('VLLM_USE_FLASHINFER_SAMPLER', 'TVM_FFI_DISABLE_TORCH_C_DLPACK')})

        model_dir = self.root / 'model'
        model_dir.mkdir()
        (model_dir / 'config.json').write_text(json.dumps(dict(architectures=['Qwen3ForCausalLM'])))
        stub = {'vllm': SimpleNamespace(LLM=LLM),
                'vllm.platforms': SimpleNamespace(current_platform=SimpleNamespace(device_name='cuda'))}
        with patch.dict(os.environ, {'PATH': str(self.root / 'empty')}), patch.dict(sys.modules, stub):
            for name in ('VLLM_USE_FLASHINFER_SAMPLER', 'TVM_FFI_DISABLE_TORCH_C_DLPACK',
                         'CUDA_HOME', 'CUDA_PATH', 'VLLM_CACHE_ROOT'):
                os.environ.pop(name, None)
            with redirect_stderr(io.StringIO()):
                model = text_response.TextResponseModel(model_dir)
        self.assertEqual(seen, dict(VLLM_USE_FLASHINFER_SAMPLER='0', TVM_FFI_DISABLE_TORCH_C_DLPACK='1'))
        self.assertEqual(model.metadata()['flashinfer_sampler']['source'], 'missing_build_tools')


if __name__ == '__main__':
    unittest.main()
