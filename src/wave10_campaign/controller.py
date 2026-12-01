#!/usr/bin/env python3
"""Continue the Dell autonomous campaign, serially, under its existing XPU lock."""
import argparse
import contextlib
import csv
from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
import io
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

# Imports of archived metadata utilities must never leave cache files there.
sys.dont_write_bytecode = True

from contracts import (A3, A3_PROTOCOL_SHA, A3_SOURCE_SHA, CAMPAIGN, CONDITIONS, DELL, DINO_SHA,
                       EPOCHS, EXTRA, KNOWN_BLOCKERS, POLICIES, PROTOCOL_SHA, ROOT, SOURCE_NAMES,
                       STRICT_SHA, V2_SHA, W11, W12, atomic, external_a3, hashlist, read, require,
                       sha, validate_completion, verify, write)

SOURCE = Path(__file__).resolve().parent
WORK = CAMPAIGN / 'continuation'
BOOTSTRAP_ROWS = [('D2', 'pooled', 'reused', .811118),
                  ('R', 'pooled', 'reused', .833365),
                  ('S3 proxy', 'pooled', 'reused', .824357)]
ORDER = ('A3', 'A4', 'A5', 'B', 'E', 'F', 'C', 'D', 'E_specialist')
SAFE_ENV = {'PYTHONDONTWRITEBYTECODE': '1', 'WAVE10_ROOT': str(ROOT)}
DEVELOP_FILES = ['request.json', 'training_membership.csv', 'evaluation_membership.csv', 'metrics.json', 'config.json']
FINAL_FILES = ['request.json', 'config.json', 'training_membership.csv', 'fit_complete.json', 'final.pt',
               'provenance.json', 'submission_validation.json', 'submission.csv', 'probabilities.csv', 'test_logits.npz']


def now():
    return datetime.now(timezone.utc)


def deadline_from(path):
    start = datetime.fromisoformat(path.read_text().strip())
    require(start.tzinfo is not None, 'started_at.txt must include a timezone')
    return start + timedelta(hours=16)


def release_validation():
    marker = read(SOURCE / 'READY')
    require(marker['status'] == 'ready' and set(marker['files']) == set(SOURCE_NAMES) | {'test_campaign.py'},
            'READY marker is incomplete')
    for name, digest in marker['files'].items():
        verify(SOURCE / name, digest)


def preflight():
    """Read-only validation. Deliberately does not initialize torch or XPU."""
    from analysis import C, aligned

    require(Path.cwd().samefile(ROOT), 'run from the campaign worktree root')
    verify(CAMPAIGN / 'PROTOCOL.md', PROTOCOL_SHA)
    verify(A3 / 'protocol.json', A3_PROTOCOL_SHA)
    verify(A3 / 'src/adaptation.py', A3_SOURCE_SHA)
    require(C.sha(C.MANIFEST) == STRICT_SHA, 'strict development manifest')
    m = C.manifest()
    require(m.label.between(0, 9).all() and len(m) == 2104 and m.group.nunique() == 2097, 'strict class/group contract')
    require(m.id.str.fullmatch(r'train_\d{5}').all(), 'strict image ID contract')
    for name, digest in [('dinov3_cnt', DINO_SHA), ('convnextv2_t', V2_SHA)]:
        _, weight, config = C.weight_paths(name)
        verify(weight, digest)
        require(config.is_file(), f'missing checkpoint preprocessing config: {config}')
    archive = hashlist(W12 / 'SHA256SUMS')
    for name in ['src/adaptation.py', 'protocol.json', 'qualification.json',
                 'provenance/kaggle_rules.json', 'provenance/logbook_check.md',
                 'provenance/checkpoint_provenance.json']:
        verify(W12 / name, archive[name])
    for member, expected in [('D2__1234', .811118), ('D2_res_triple__1234', .833365), ('B', .824357)]:
        name = f'oof/{member}.csv'
        verify(W12 / name, archive[name])
        p = aligned(W12 / name, m)
        require(abs(C.wf1(m.label.to_numpy(), p) - expected) < 1e-6, f'archive score differs: {member}')
    return m


def dependency_hashes():
    paths = [W12 / 'src/adaptation.py', W12 / 'protocol.json', W12 / 'SHA256SUMS',
             W12 / 'provenance/checkpoint_provenance.json', ROOT / 'src/dell_wave4_contract.py',
             ROOT / 'src/submission_validation.py']
    paths.extend(W11 / 'src' / n for n in ('w11common.py', 'extract_features.py', 'finetune.py',
                                           'foreground.py', 'ps_transforms.py'))
    return {str(p): sha(p) for p in paths}


@contextlib.contextmanager
def exclusive(path):
    require(path.is_file() and not path.is_symlink(), 'original campaign lock is missing')
    with path.open('r+') as lock:
        # Preserve the inode, including while a child still holds the inherited descriptor.
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield lock


def immutable_json(path, value):
    if path.exists():
        require(read(path) == value, f'incompatible frozen request: {path}')
    else:
        write(path, value)


def terminate(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def invoke(command, log, lock_fd, timeout):
    with log.open('x') as stream:
        env = dict(os.environ, **SAFE_ENV)
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                   pass_fds=(lock_fd,), start_new_session=True)
        try:
            return process.wait(timeout=timeout)
        finally:
            terminate(process)


def error_state(log, code):
    with log.open('rb') as stream:
        stream.seek(max(0, log.stat().st_size - 100_000))
        tail = stream.read().decode(errors='replace').lower()
    if any(string in tail for string in ('out of memory', 'alloc failed', 'ze_result_error_out_of_device_memory')):
        return 'oom'
    if code == -signal.SIGALRM:
        return 'timeout'
    if code == -signal.SIGKILL:
        return 'killed'
    return 'failed'


class Campaign:
    def __init__(self, lock, manifest):
        self.lock = lock
        self.manifest = manifest
        self.deadline = deadline_from(CAMPAIGN / 'started_at.txt')
        self.registry = read(CAMPAIGN / 'EXPERIMENT_REGISTRY.json')
        self.registry.setdefault('unsupported', KNOWN_BLOCKERS)
        self.registry.setdefault('references', {})
        self.dependencies = dependency_hashes()
        self.source_hashes = {name: sha(SOURCE / name) for name in SOURCE_NAMES}
        version = hashlib.sha256(''.join(self.source_hashes.values()).encode()).hexdigest()[:16]
        self.snapshot = WORK / 'source' / version
        inventory = ROOT.parent / 'AN2DL-Challenge-2026' / 'outputs/runs'
        reports = {'x58_D42': inventory / 'x58/received_wave9_resgc4_confirmation_20261128/set_D42/REPORT.md',
                   'HP9_partial': inventory / 'hp/received_wave9_hp6_spatial_specialisation_20261128/01_clean_resolution/milestones/01_clean_resolution.json'}
        self.registry['references'].update({
            key: {'path': str(path), 'sha256': sha(path), 'scope': 'coordination only'}
            for key, path in reports.items() if path.is_file()
        })
        self.snapshot.mkdir(parents=True, exist_ok=True)
        for name, digest in self.source_hashes.items():
            path = self.snapshot / name
            if not path.exists():
                atomic(path, (SOURCE / name).read_text())
            verify(path, digest)
        self.started_this_session = set()

    def seconds_left(self):
        return (self.deadline - now()).total_seconds()

    def publish(self, stage, active=None):
        generation = now().isoformat()
        write(CAMPAIGN / 'EXPERIMENT_REGISTRY.json', self.registry)
        rows = list(BOOTSTRAP_ROWS)
        final_artifacts = []
        for name, entry in self.registry.items():
            if not isinstance(entry, dict):
                continue
            for fold, status in entry.get('runs', {}).items():
                rows.append((name, fold, status['state'], status.get('weighted_f1', '')))
                if fold == 'final' and status['state'] == 'complete':
                    final_artifacts.append(f"- {name} standalone CSV at `{status['out']}/submission.csv`.")
            if 'weighted_f1' in entry:
                rows.append((name, 'pooled', entry.get('state', 'unknown'), entry['weighted_f1']))
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(['candidate', 'fold', 'state', 'weighted_f1'])
        writer.writerows(rows)
        atomic(CAMPAIGN / 'summary.csv', buffer.getvalue())
        header = '# Autonomous Dell research campaign\n\n'
        header += f'Campaign state **{stage}**. Deadline {self.deadline.isoformat()}.\n\n'
        header += ('Strict development uses 2,104 images and 2,097 safety groups in folds 1–4. '
                   'D2 .811118, fixed R .833365, and S3 architecture proxy .824357 are archived references. '
                   'The exact strict S3 seed42 component is unavailable. '
                   'X58 D42 is an independent residual C4 confirmation and HP Wave9 is partial.\n\n'
                   'Fixed comparison replaces the D2 quarter-slot of R. Gates are applied to fold 4, '
                   'all folds pooled, and independent folds 1–3. Bootstrap intervals are paired by safety group. '
                   'No adaptive weights or fold-zero evaluation.\n\n'
                   'Wave12 archived rules are the baseline for this run. The connected 28 November logbook '
                   'asks for reviewing confidently wrong validation predictions, and the 29 November image-size entry '
                   'has a placeholder. Live Kaggle Data and Rules were inaccessible.\n')
        lines = []
        for name in POLICIES:
            if name in self.registry:
                entry = self.registry[name]
                line = f"- **{name}** {entry.get('state', 'queued')}. {POLICIES[name]}."
                if 'reason' in entry:
                    line += f" {entry['reason']}."
                if 'final_blocker' in entry:
                    line += f" Final blocker: {entry['final_blocker']}."
                if 'final' in entry.get('runs', {}):
                    line += f" Final stage {entry['runs']['final']['state']}."
                if 'confirmed_by' in entry:
                    gates = ', '.join(entry['confirmed_by']) or 'none'
                    line += f" Confirmed gates {gates}."
                lines.append(line)
        for key, value in self.registry['unsupported'].items():
            lines.append(f'- **{key}** {value}.')
        if final_artifacts:
            lines.extend(['', '## Submission artifacts', '', *final_artifacts])
        lines.extend(['', 'No Kaggle upload.'])
        atomic(CAMPAIGN / 'REPORT.md', header + '\n## Queue\n\n' + '\n'.join(lines) + '\n')
        write(CAMPAIGN / 'status.json', dict(stage=stage, active=active, generation=generation,
                                             deadline=self.deadline.isoformat(), fold0_evaluation=False,
                                             test_upload=False, xpu_only=True))

    def state(self, candidate, **updates):
        entry = self.registry.setdefault(candidate, {})
        entry.update(updates)
        return entry

    def freeze(self, candidate):
        rule = dict(candidate=candidate, recipe=POLICIES[candidate], batch=32, epochs=EPOCHS.get(candidate, 0),
                    developer_manifest_sha256=STRICT_SHA, base_protocol_sha256=PROTOCOL_SHA, seed=42,
                    source_hashes=self.source_hashes, archived_dependency_hashes=self.dependencies,
                    fixed_ensemble={'HP6': .5, 'ResN2': .25, 'candidate': .25},
                    conditions=['clean_d4:8', 'identity:4', 'perm_*:4', 'mixture_A:4', 'blur_1.5:4'],
                    independent_rule='same fold-4 and pooled gate; positive independent pool and >=2/3 folds')
        path = WORK / 'protocols' / f'{candidate}.json'
        immutable_json(path, rule)
        return sha(path)

    def run(self, candidate, scope, fold=None, qualification=None, promotion=None, estimate=0):
        key = str(fold) if fold else scope
        resumes = self.state(candidate).setdefault('runs', {})
        out = WORK / 'runs' / candidate / key
        req = dict(candidate=candidate, scope=scope, fold=fold, strict_sha256=STRICT_SHA,
                   recipe_sha256=self.freeze(candidate), qualification=qualification, promotion=promotion,
                   deadline_epoch=self.deadline.timestamp())
        required = ['request.json', 'qualification.json'] if scope == 'qualify' else (
            FINAL_FILES if scope == 'final' else DEVELOP_FILES + [
                f'{cond}{suffix}' for cond in (EXTRA if candidate == 'D2_extra'
                                               else (*CONDITIONS, *(EXTRA if candidate in {'A4', 'A5'} else ())))
                for suffix in ('.csv', '_logits.npz')
            ] + ([] if candidate in {'D2_extra', 'F', 'E_specialist'} else ['final.pt', 'fit_complete.json']))
        try:
            if (out / 'completion.json').exists():
                require(read(out / 'request.json') == req, 'completed request differs')
                validate_completion(out, required)
                previous = resumes.get(key, {})
                resumes[key] = dict(previous, state='complete', out=str(out),
                                    completion_sha256=sha(out / 'completion.json'))
                return out
            tries = resumes.get(key, {}).get('attempts', 0)
            if tries >= 2 or (candidate, key) in self.started_this_session:
                return None
            remaining = self.seconds_left()
            if remaining < max(90, estimate):
                resumes[key] = dict(resumes.get(key, {}), state='budget', estimate_seconds=estimate,
                                    remaining_seconds=remaining, out=str(out))
                return None
            out.mkdir(parents=True, exist_ok=True)
            immutable_json(out / 'request.json', req)
            log = WORK / 'logs' / f'{candidate}_{key}_{time.time_ns()}.log'
            log.parent.mkdir(parents=True, exist_ok=True)
            self.started_this_session.add((candidate, key))
            resumes[key] = dict(state='running', attempts=tries+1, out=str(out), log=str(log),
                                estimated_seconds=estimate)
            self.publish('running', f'{candidate}:{key}')
            cmd = [sys.executable, '-B', '-u', str(self.snapshot / 'worker.py'), scope, candidate,
                   str(out), '--lock-fd', str(self.lock.fileno())]
            if fold:
                cmd.extend(['--fold', str(fold)])
            try:
                # Leave time to record termination and flush the report.
                timeout = min(self.seconds_left() - 15, max(900, estimate * 2.5) if estimate else 1800)
                code = invoke(cmd, log, self.lock.fileno(), max(1, timeout))
            except subprocess.TimeoutExpired:
                resumes[key].update(state='timeout', log_sha256=sha(log))
                return None
            resumes[key]['log_sha256'] = sha(log)
            if code:
                resumes[key].update(state=error_state(log, code), return_code=code)
                return None
            record = validate_completion(out, required)
            resumes[key].update(state='complete', completion_sha256=sha(out / 'completion.json'))
            if 'train_seconds' in record:
                resumes[key].update(train_seconds=record['train_seconds'], peak_xpu_mib=record['peak_xpu_mib'],
                                    rss_mib=record['rss_mib'])
            return out
        except (ValueError, OSError, KeyError) as exc:
            resumes.setdefault(key, {}).update(state='blocked', reason=str(exc), out=str(out))
            return None
        finally:
            self.publish('running')

    def qualification(self, candidate):
        path = self.run(candidate, 'qualify', estimate=240)
        if path is None:
            return None
        target = path / 'qualification.json'
        self.state(candidate, hardware=read(target))
        return dict(path=str(target), sha256=sha(target))

    def estimate(self, candidate, q, final=False):
        if q is None:
            return 1800
        selected = read(q['path'])['selected']
        train_n, eval_n = (2979, 14736) if final else (1620, 580)
        views = 8 if final else (40 + (48 if candidate in {'A4', 'A5'} else 0))
        return 90 + 1.6 * (train_n*EPOCHS[candidate]/selected['train_images_per_second'] +
                           eval_n*views/selected['inference_views_per_second']) + (180 if final else 0)

    def attach_external(self):
        try:
            p, r = external_a3(4, self.manifest, __import__('analysis').C)
        except (FileNotFoundError, KeyError, ValueError, AssertionError) as exc:
            self.state('A3', state='blocked', reason=f'external fold-4 completion unavailable or invalid: {exc}')
            return None
        one = self.state('A3').setdefault('runs', {})
        one['4'] = dict(state='complete', out=str(p), external=True, train_seconds=r['train_seconds'],
                        completion_sha256=sha(p / 'completion.json'), peak_xpu_mib=r['peak_xpu_mib'],
                        rss_mib=r['rss_mib'])
        return p

    def experiment(self, candidate, external=None):
        from analysis import comparisons

        self.state(candidate).pop('reason', None)
        q = None
        needs_q = candidate in EPOCHS
        if needs_q and external is None:
            q = self.qualification(candidate)
            if not q:
                return self.state(candidate, state='blocked', reason='XPU qualification unavailable')
        estimate = self.estimate(candidate, q)
        control, extra = {}, {}
        paths = {}
        if candidate == 'A6':
            control_q = self.qualification('A6_CE')
            if not control_q:
                return self.state(candidate, state='blocked', reason='paired CE control qualification unavailable')
        for fold in (4, 1, 2, 3):
            if candidate == 'A6':
                eq = self.estimate('A6_CE', control_q)
                path = self.run('A6_CE', 'develop', fold, control_q, estimate=eq)
                if path is None:
                    return self.state(candidate, state='partial', reason='paired CE control incomplete')
                control[fold] = path
            path = external if fold == 4 and external else self.run(candidate, 'develop', fold, q, estimate=estimate)
            if path is None:
                if fold == 4:
                    return self.state(candidate, state='partial', reason='fold 4 unavailable')
                continue
            paths[fold] = path
            if candidate in {'A4', 'A5'}:
                companion = self.run('D2_extra', 'develop', fold, estimate=500)
                if companion:
                    extra[fold] = companion
            if fold == 4:
                screen = comparisons(candidate, paths, self.manifest, WORK / 'analysis' / candidate / 'screen',
                                     control, extra)['4']
                self.state(candidate, screen=screen['effects'], screen_passed=screen['passed'])
                self.registry[candidate]['runs']['4']['weighted_f1'] = screen['conditions']['clean_d4']['candidate']['weighted_f1']
                if not screen['passed']:
                    return self.state(candidate, state='screen_rejected', reason='fold 4 missed frozen gates')
                if needs_q and q is None:
                    q = self.qualification(candidate)
                    if not q:
                        return self.state(candidate, state='partial', reason='independent XPU qualification unavailable')
                    estimate = self.estimate(candidate, q)
        if len(paths) != 4:
            return self.state(candidate, state='partial', reason='independent fold predictions incomplete')
        dest = WORK / 'analysis' / candidate / 'pooled'
        report = comparisons(candidate, paths, self.manifest, dest, control, extra)
        for fold in (1, 2, 3):
            self.registry[candidate]['runs'][str(fold)]['weighted_f1'] = report[str(fold)]['conditions']['clean_d4']['candidate']['weighted_f1']
        result = self.state(candidate, state='promoted' if report['confirmed_by'] else 'not_confirmed',
                            confirmed_by=report['confirmed_by'], weighted_f1=report['pool']['conditions']['clean_d4']['candidate']['weighted_f1'])
        if candidate == 'G' and report['confirmed_by'] and not self.hybrid_improves(dest):
            result = self.state(candidate, state='not_confirmed', confirmed_by=[],
                                reason='hybrid failed to improve on the simple B/C ensemble')
        if result['confirmed_by'] and q:
            decision = dest / 'comparison.json'
            self.run(candidate, 'final', qualification=q, promotion=dict(path=str(decision), sha256=sha(decision)),
                     estimate=self.estimate(candidate, q, final=True))
        elif result['confirmed_by']:
            self.state(candidate, final_blocker='portable auxiliary final model and replay unavailable')
        return result

    def hybrid_improves(self, dest):
        from analysis import C, aligned

        y = self.manifest.label.to_numpy()
        b, c = [aligned(WORK / 'analysis' / candidate / 'pooled' / 'clean_d4.csv', self.manifest)
                for candidate in ('B', 'C')]
        hybrid = aligned(dest / 'clean_d4.csv', self.manifest)
        reference = (b + c) / 2
        selections = {'pooled': self.manifest.fold.to_numpy() > 0,
                      'independent': self.manifest.fold.to_numpy() != 4}
        results = {k: C.FamilyBootstrap(self.manifest.group.to_numpy()[mask]).paired_delta(
            y[mask], hybrid[mask].argmax(1), reference[mask].argmax(1)) for k, mask in selections.items()}
        write(dest / 'hybrid_vs_simple.json', results)
        return results['pooled']['delta'] >= .003 and results['independent']['delta'] > 0

    def safe_experiment(self, candidate, **kwargs):
        try:
            self.experiment(candidate, **kwargs)
        except (ValueError, OSError, KeyError, AssertionError, RuntimeError) as exc:
            self.state(candidate, state='blocked', reason=str(exc))
        self.publish('running')

    def execute(self):
        self.publish('running')
        external = self.attach_external()
        if external is not None:
            self.safe_experiment('A3', external=external)
        for name in ORDER[1:]:
            if self.seconds_left() < 90:
                break
            self.safe_experiment(name)
        screen = self.registry.get('A4', {}).get('screen', {})
        if screen.get('robustness', 0.) > 0 and self.registry.get('A4', {}).get('screen_passed'):
            self.safe_experiment('A6')
        else:
            self.state('A6', state='conditional', reason='A4 screen did not support authorizing paired CE+JS')
        if self.seconds_left() >= 240:
            self.qualification('B2')
        if self.registry.get('C', {}).get('screen_passed'):
            self.safe_experiment('C_D8')
            if self.registry.get('C_D8', {}).get('confirmed_by'):
                self.safe_experiment('C_D16')
        else:
            self.state('C_D8', state='conditional', reason='exact D4 screen must pass first')
        if self.registry.get('B', {}).get('screen_passed'):
            self.safe_experiment('B_noise')
            if self.registry.get('B_noise', {}).get('screen_passed'):
                self.safe_experiment('B_photo')
        if self.registry.get('E', {}).get('screen_passed'):
            self.safe_experiment('E_polar')
        else:
            self.state('E_polar', state='conditional', reason='multiscale screen did not justify polar fusion')
        if all(self.registry.get(name, {}).get('confirmed_by') for name in ('B', 'C')):
            self.safe_experiment('G')
        else:
            self.state('G', state='conditional', reason='requires independent confirmation for both Haar and D4')
        self.publish('budget_exhausted' if self.seconds_left() <= 0 else 'queue_finished')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check', action='store_true', help='read-only strict input and archive preflight')
    args = p.parse_args()
    if not args.check:
        release_validation()
    m = preflight()
    deadline = deadline_from(CAMPAIGN / 'started_at.txt')
    if args.check:
        print(f'PASS strict preflight: {len(m)} images, {m.group.nunique()} groups, deadline {deadline.isoformat()}')
        return 0
    try:
        with exclusive(CAMPAIGN / 'accelerator.lock') as lock:
            campaign = Campaign(lock, m)
            def stop(signum, frame):
                raise KeyboardInterrupt(f'signal {signum}')
            signal.signal(signal.SIGTERM, stop)
            try:
                campaign.execute()
            except KeyboardInterrupt:
                campaign.publish('interrupted')
                return 130
    except BlockingIOError:
        print('Campaign accelerator lock is busy. No run was launched.', file=sys.stderr)
        return 75
    return 0


if __name__ == '__main__':
    sys.exit(main())
