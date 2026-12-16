"""Run logged VGG16 experiments without changing the shared train.py."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone


ROOT = Path(__file__).resolve().parent
TZ = timezone(timedelta(hours=8))
MIB = 1024 ** 2
GPU_COLUMNS = ['total_mib', 'used_mib', 'free_mib', 'utilization_percent', 'temperature_celsius']
GPU_FIELDS = ['memory.total', 'memory.used', 'memory.free', 'utilization.gpu', 'temperature.gpu']
NO_WINDOW = {'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {}
LEDGER_FIELDS = ('run_id event_date started_at finished_at kind status counts_toward_training_attempts '
                 'model pretrained config_path output_dir device batch_size image_size seed optimizer '
                 'learning_rate weight_decay epochs_planned epochs_completed elapsed_seconds '
                 'peak_device_memory_mib peak_paddle_allocated_mib best_epoch train_loss val_loss '
                 'val_accuracy val_macro_precision val_macro_recall val_macro_f1 test_accuracy '
                 'test_macro_precision test_macro_recall test_macro_f1 git_commit source notes').split()


def read_ledger(path):
    if not path.is_file():
        return list(LEDGER_FIELDS), []
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != LEDGER_FIELDS:
            raise ValueError(f'Unexpected ledger columns: {path}')
        return reader.fieldnames, list(reader)


def git_metadata():
    """Git records are optional when running a downloaded source archive."""
    try:
        commit = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL, timeout=10).strip()
        status = subprocess.check_output(
            ['git', 'status', '--short'], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL, timeout=10).splitlines()
        return commit, status
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None, None


def now():
    return datetime.now(TZ).isoformat(timespec='milliseconds')


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def gpu_command(loop=False):
    command = ['nvidia-smi', '--id=0', '--query-gpu=' + ','.join(GPU_FIELDS),
               '--format=csv,noheader,nounits']
    return command + ['--loop-ms=500'] if loop else command


def parse_gpu(line):
    values = next(csv.reader([line]))
    if len(values) != len(GPU_COLUMNS):
        raise ValueError(f'Unexpected nvidia-smi row: {line!r}')
    sample = {}
    for name, value in zip(GPU_COLUMNS, values):
        try:
            sample[name] = float(value.strip())
        except ValueError:
            sample[name] = None
    return sample


def gpu_snapshot():
    result = subprocess.run(gpu_command(), capture_output=True, text=True, check=True,
                            timeout=15, **NO_WINDOW)
    return {'timestamp': now(), **parse_gpu(result.stdout.strip())}


def worker(out):
    cfg = json.loads((out / 'requested-config.json').read_text(encoding='utf-8'))
    import paddle

    paddle.set_device(cfg['device'])
    paddle.device.cuda.reset_max_memory_allocated()
    paddle.device.cuda.reset_max_memory_reserved()
    weights_path = Path(paddle.utils.download.WEIGHTS_HOME) / 'vgg16.pdparams'
    weight_before = {'path': str(weights_path), 'exists': weights_path.is_file(),
                     'size_bytes': weights_path.stat().st_size if weights_path.is_file() else None}
    started = time.perf_counter()
    result = {'run_id': cfg['run_id'], 'status': 'running', 'weights_before': weight_before}
    save(out / 'worker-status.json', result)
    import train

    sys.argv = ['train.py', '--config', str((out / 'requested-config.json').resolve())]
    exit_code = 0
    try:
        if cfg['run_id'] in ('vgg16-06', 'vgg16-07', 'vgg16-08', 'vgg16-09'):
            from vgg_additional import run_with_recording
            run_with_recording(cfg, ROOT)
        else:
            train.main()
        paddle.device.synchronize()
        result['status'] = 'passed'
    except BaseException as exc:
        exit_code = 1
        result.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        try:
            paddle.device.synchronize()
            result.update(
                finished_at=now(),
                worker_elapsed_seconds=time.perf_counter() - started,
                paddle_version=paddle.__version__,
                cuda_version=paddle.version.cuda(),
                cudnn_version=paddle.version.cudnn(),
                peak_paddle_allocated_mib=paddle.device.cuda.max_memory_allocated() / MIB,
                peak_paddle_reserved_mib=paddle.device.cuda.max_memory_reserved() / MIB,
                gpu_device=str(paddle.device.get_device()),
                weights_after={'path': str(weights_path), 'exists': weights_path.is_file(),
                               'size_bytes': weights_path.stat().st_size if weights_path.is_file() else None},
                process_exit_code=exit_code,
            )
        except Exception as exc:
            result['memory_capture_error'] = f'{type(exc).__name__}: {exc}'
        save(out / 'worker-status.json', result)
        if result.get('memory_capture_error'):
            print('Memory capture warning:', result['memory_capture_error'], flush=True)
        else:
            print('GPU worker summary:', json.dumps(result, ensure_ascii=False), flush=True)
    return exit_code


def supervise(run_id, config_path, worker_timeout_seconds):
    out = ROOT / 'outputs' / run_id
    ledger_path = ROOT / 'outputs/vgg16-run-records.csv'
    fields, rows = read_ledger(ledger_path)
    if any(row['run_id'] == run_id for row in rows) or out.exists():
        raise FileExistsError(f'Run ID or output directory already exists: {run_id}')
    config_path = (ROOT / config_path).resolve() if not Path(config_path).is_absolute() else Path(config_path)
    cfg = json.loads(config_path.read_text(encoding='utf-8'))
    if cfg['model'] != 'vgg16' or cfg['pretrained'] is not True or cfg['device'] != 'gpu:0':
        raise ValueError('Runs require VGG16, pretrained=true and device=gpu:0.')
    formal = cfg['epochs'] == 10 and re.fullmatch(r'vgg16-0[1-9]', run_id) is not None
    preflight = cfg['epochs'] == 1 and run_id.startswith('vgg16-preflight-')
    expected_batch = 8 if run_id == 'vgg16-08' else 4
    if not (formal or preflight) or cfg['batch_size'] != expected_batch:
        raise ValueError('Expected a configured formal run (10 epochs, vgg16-01..09) or one-epoch preflight; batch size is 8 for 08 and 4 otherwise.')
    if 'input_profile' in cfg and run_id!='vgg16-09':
        raise ValueError('Only prepared run 09 supports the corrected input profile; historical runs must remain unchanged.')
    if run_id in ('vgg16-06', 'vgg16-07', 'vgg16-08', 'vgg16-09'):
        from vgg_additional import validate_additional_config
        validate_additional_config(cfg, ROOT, run_id=run_id)
    elif 'dropout_probability' in cfg:
        raise ValueError('Explicit dropout_probability is supported only by experiments 06 through 09.')
    expected_output = (ROOT / cfg['output_dir']).resolve()
    if expected_output != (out / 'training-output').resolve():
        raise ValueError('output_dir must be outputs/<run-id>/training-output to isolate trainer artifacts from run logs.')

    out.mkdir(parents=True, exist_ok=False)
    cfg['run_id'] = run_id
    requested_config_path = out / 'requested-config.json'
    save(requested_config_path, cfg)
    commit, working_tree_status = git_metadata()
    tracked = ['train.py', 'vgg_train_run.py', 'zodiac/models.py', 'zodiac/data.py', 'zodiac/common.py',
               'zodiac/engine.py', 'zodiac/metrics.py']
    if run_id in ('vgg16-06', 'vgg16-07', 'vgg16-08', 'vgg16-09'):
        tracked.append('vgg_additional.py')
        tracked.append('vgg_preprocessing.py')
    if run_id in ('vgg16-08','vgg16-09'):
        tracked.append('vgg_observe.py')
    source = {'commit': commit,
              'working_tree_status': working_tree_status,
              'source_sha256': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in tracked},
              'command': subprocess.list2cmdline([sys.executable, '-X', 'utf8', '-m', 'vgg_train_run',
                                                   '--run-id', run_id, '--config',
                                                   config_path.relative_to(ROOT).as_posix()]),
              'python': sys.version,
              'packages': {name: importlib.metadata.version(name) for name in
                           ['paddlepaddle-gpu', 'numpy', 'Pillow']},
              'config_source': config_path.relative_to(ROOT).as_posix(),
              'counts_toward_formal_training_attempts': formal,
              'concurrent_application_activity': 'Not independently observed.',
              'user_reported_stutter': None}
    save(out / 'source.json', source)
    if run_id in ('vgg16-07', 'vgg16-08', 'vgg16-09'):
        for name in tracked:
            destination = out / 'source-files' / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((ROOT / name).read_bytes())
    summary = {'run_id': run_id, 'status': 'running', 'started_at': now(),
               'worker_timeout_seconds': worker_timeout_seconds,
               'counts_toward_formal_training_attempts': formal,
               'kind': 'formal-training' if formal else 'full-training-preflight',
               'timing_scope': 'Supervisor wall time from run start through worker exit and final GPU snapshot; includes model weight download and initialization.',
               'history_seconds_scope': 'train.py records cumulative epoch-loop time from its start, including per-epoch validation; it excludes data/model setup and pretrained-weight download.',
               'gpu_sampling_scope': 'Whole-device 500 ms nvidia-smi samples; may include other processes and may miss short spikes. Compare with Paddle allocator peaks.',
               'user_reported_stutter': None}
    save(out / 'run-summary.json', summary)
    start_clock = time.perf_counter()
    samples, monitor_errors = [], []
    monitor = child = None
    reader = None
    system_stop = threading.Event()
    system_reader = None
    system_errors = []

    def collect():
        with (out / 'gpu-samples.csv').open('w', newline='', encoding='utf-8-sig') as stream, \
                (out / 'gpu-samples-raw.log').open('w', encoding='utf-8') as raw:
            writer = csv.DictWriter(stream, fieldnames=['timestamp', 'elapsed_seconds', *GPU_COLUMNS])
            writer.writeheader()
            for line in monitor.stdout:
                raw.write(now() + '\t' + line)
                raw.flush()
                try:
                    row = {'timestamp': now(), 'elapsed_seconds': time.perf_counter() - start_clock,
                           **parse_gpu(line.strip())}
                    writer.writerow(row)
                    stream.flush()
                    samples.append(row)
                except (ValueError, TypeError) as exc:
                    monitor_errors.append(str(exc))

    try:
        summary['gpu_before'] = gpu_snapshot()
        if summary['gpu_before']['free_mib'] is None or summary['gpu_before']['free_mib'] < 6000:
            raise RuntimeError('Preflight requires at least 6000 MiB initially free; training was not started.')
        print('Initial GPU snapshot:', summary['gpu_before'], flush=True)
        monitor = subprocess.Popen(gpu_command(loop=True), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   text=True, encoding='utf-8', **NO_WINDOW)
        reader = threading.Thread(target=collect, daemon=True)
        reader.start()
        if run_id in ('vgg16-08','vgg16-09'):
            from vgg_observe import collect_system
            system_reader = threading.Thread(target=collect_system,
                args=(out, system_stop, samples, system_errors, now), daemon=True)
            system_reader.start()
        env = os.environ.copy()
        env.update(FLAGS_allocator_strategy='auto_growth', PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')
        with (out / 'console.log').open('w', encoding='utf-8') as log:
            child = subprocess.Popen([sys.executable, '-X', 'utf8', '-u', str(Path(__file__).resolve()),
                                      '--worker', '--run-id', run_id,
                                      '--config', str(requested_config_path)], cwd=ROOT, env=env,
                                     stdout=log, stderr=subprocess.STDOUT, **NO_WINDOW)
            try:
                exit_code = child.wait(timeout=worker_timeout_seconds)
            except subprocess.TimeoutExpired:
                child.terminate()
                child.wait(timeout=15)
                raise RuntimeError(f'Worker exceeded timeout ({worker_timeout_seconds} seconds).')
        summary['worker_exit_code'] = exit_code
        worker_status_path = out / 'worker-status.json'
        if worker_status_path.is_file():
            summary['worker_result'] = json.loads(worker_status_path.read_text(encoding='utf-8'))
        if exit_code != 0 or summary.get('worker_result', {}).get('status') != 'passed':
            raise RuntimeError(f'Training worker failed (exit {exit_code}); see console.log.')
        summary['status'] = 'passed'
    except KeyboardInterrupt:
        summary.update(status='interrupted', error='KeyboardInterrupt')
    except BaseException as exc:
        summary.update(status='failed', error=f'{type(exc).__name__}: {exc}')
    finally:
        system_stop.set()
        if system_reader is not None:
            system_reader.join(timeout=5)
            summary['system_monitor_errors'] = system_errors
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait(timeout=15)
        if monitor is not None:
            monitor.terminate()
            monitor.wait(timeout=10)
            reader.join(timeout=10)
            monitor_error = monitor.stderr.read().strip()
            if monitor_error:
                monitor_errors.append(monitor_error)
        try:
            summary['gpu_after_worker_exit'] = gpu_snapshot()
        except Exception as exc:
            summary['gpu_after_worker_exit_error'] = f'{type(exc).__name__}: {exc}'
        summary.update(finished_at=now(), elapsed_seconds=time.perf_counter() - start_clock,
                       gpu_sample_count=len(samples), gpu_monitor_errors=monitor_errors,
                       samples_with_valid_memory=sum(row['used_mib'] is not None for row in samples),
                       samples_with_unavailable_fields=sum(any(row[k] is None for k in GPU_COLUMNS) for row in samples),
                       observed_peak_device_memory_mib=max((row['used_mib'] for row in samples
                                                            if row['used_mib'] is not None), default=None),
                       minimum_observed_free_memory_mib=min((row['free_mib'] for row in samples
                                                             if row['free_mib'] is not None), default=None))
        save(out / 'run-summary.json', summary)
        write_ledger(ledger_path, fields, rows, cfg, out, source, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if summary['status'] != 'passed':
        log_path = out / 'console.log'
        if log_path.is_file():
            print(log_path.read_text(encoding='utf-8', errors='replace')[-12000:], flush=True)
        else:
            print(summary.get('error'), flush=True)
    return 0 if summary['status'] == 'passed' else 1


def write_ledger(path, fields, prior_rows, cfg, out, source, summary):
    worker_result = summary.get('worker_result', {})
    training_out = out / 'training-output'
    best_path = training_out / 'best-validation.json'
    best = json.loads(best_path.read_text(encoding='utf-8')) if best_path.is_file() else {}
    observed_device = summary.get('observed_peak_device_memory_mib')
    paddle_peak = worker_result.get('peak_paddle_allocated_mib')
    if observed_device is not None and paddle_peak is not None and observed_device + 256 < paddle_peak:
        # Windows WDDM may return a lower whole-device number than Paddle's allocator.
        observed_device = None
        memory_note = 'nvidia-smi peak omitted from ledger because it was more than 256 MiB below Paddle allocated peak; see raw samples.'
    else:
        memory_note = 'nvidia-smi peak is sampled whole-device memory, not VGG-only; see raw samples.'
    row = dict(
        run_id=summary['run_id'], event_date=summary['started_at'][:10],
        started_at=summary['started_at'], finished_at=summary.get('finished_at'),
        kind=summary.get('kind', 'full-training-preflight'), status=summary['status'],
        counts_toward_training_attempts=str(summary.get('kind') == 'formal-training' and summary['status'] == 'passed').lower(),
        model='vgg16', pretrained='true', config_path=(out/'requested-config.json').relative_to(ROOT).as_posix(),
        output_dir=out.relative_to(ROOT).as_posix(), device=cfg['device'], batch_size=cfg['batch_size'],
        image_size=cfg['image_size'], seed=cfg['seed'], optimizer=cfg['optimizer'],
        learning_rate=cfg['learning_rate'], weight_decay=cfg['weight_decay'], epochs_planned=cfg['epochs'],
        epochs_completed=len(list(csv.DictReader((training_out/'history.csv').open(encoding='utf-8', newline=''))))
            if (training_out/'history.csv').is_file() else 0,
        elapsed_seconds=round(summary['elapsed_seconds'], 6), peak_device_memory_mib=observed_device,
        peak_paddle_allocated_mib=paddle_peak, best_epoch=best.get('epoch'), train_loss=(
            (list(csv.DictReader((training_out/'history.csv').open(encoding='utf-8', newline='')))[-1]).get('train_loss')
            if (training_out/'history.csv').is_file() and summary['status']=='passed' else None),
        val_loss=best.get('loss'), val_accuracy=best.get('accuracy'),
        val_macro_precision=best.get('macro_precision'), val_macro_recall=best.get('macro_recall'),
        val_macro_f1=best.get('macro_f1'), git_commit=source['commit'],
        source=(out/'run-summary.json').relative_to(ROOT).as_posix(),
        notes=f"{('正式训练' if summary.get('kind') == 'formal-training' else '单轮完整预跑')}；预训练权重下载/加载计入监督进程总耗时；train.py的epoch seconds另见history.csv；"
              f"{('完成后计入正式实验次数。' if summary.get('kind') == 'formal-training' and summary['status'] == 'passed' else '本次不计入已完成正式实验次数。')} {memory_note} "
              f"{('对照' + cfg['reference_run'] + '，batch size=' + str(cfg['batch_size']) + '，两处Dropout p=' + str(cfg['dropout_probability']) + '，input_profile=' + cfg.get('input_profile','legacy-rgb-v1') + '；完整逐轮验证报告另见validation-history.csv与validation-epochs/。' if summary['run_id'] in ('vgg16-06', 'vgg16-07', 'vgg16-08','vgg16-09') else '')} {summary.get('error', '')}")
    needs_header = not path.is_file()
    with path.open('a', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if needs_header:
            writer.writeheader()
        writer.writerow({key: '' if value is None else value for key, value in row.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--worker-timeout-seconds', type=int, default=7200)
    args = parser.parse_args()
    if not re.fullmatch(r'(vgg16-preflight-[a-z0-9-]+|vgg16-0[1-9])', args.run_id):
        parser.error('run-id must be vgg16-01..09 or start with vgg16-preflight-.')
    if args.worker:
        return worker(ROOT / 'outputs' / args.run_id)
    return supervise(args.run_id, args.config, args.worker_timeout_seconds)


if __name__ == '__main__':
    raise SystemExit(main())
