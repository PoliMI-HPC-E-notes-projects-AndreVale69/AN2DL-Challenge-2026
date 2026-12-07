"""One isolated XPU job. The controller owns the accelerator lock and deadline."""
import argparse
import hashlib
import signal
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from analysis import C, aligned
from contracts import (CAMPAIGN, COLS, CONDITIONS, DELL, DINO_SHA, EPOCHS, EXTRA, FAMILY_SHA,
                       FINAL, PC, PERMS, ROOT, STRICT_SHA, TEMPLATE_SHA, TRAIN_SHA, V2_SHA,
                       W11, W12, atomic, complete, hashlist, read, require, sha, verify, write)
from models import (GroupClassifier, HaarClassifier, ScaleTail, group_action, action,
                    paired_objective, specialist_probabilities)

sys.path.insert(0, str(DELL / 'direct_deps'))
sys.path.insert(0, str(W12 / 'src'))
sys.path.insert(0, str(ROOT / 'src'))
import adaptation as A
from dell_wave4_contract import clean, checked_probs, template
from submission_validation import validate

X, T = A.X, A.T
BATCH = 32
DEVICE = 'xpu'
ORDERS = ('RGB', *PERMS)
EXTRA_OPS = {'grayscale': ('saturation', 0.), 'sat_0.5': ('saturation', .5),
             'sat_2.0': ('saturation', 2.), 'gamma_0.5': ('gamma', .5),
             'gamma_2.0': ('gamma', 2.), 'gain_0.6': ('brightness', .6),
             'gain_1.5': ('brightness', 1.5), 'contrast_0.6': ('contrast', .6),
             'contrast_1.5': ('contrast', 1.5), 'blur_0.7': ('blur', .7),
             'hue_+0.15': ('hue', .15)}
D2_EXTRAS = {'A4': EXTRA, 'A5': EXTRA, 'D2_extra': EXTRA}
FROZEN_RUNS = {'F', 'E_specialist', 'D2_extra'}
ARCHIVE = W12 / 'SHA256SUMS'


def guard():
    A.check_resources()
    require(shutil.disk_usage(CAMPAIGN).free >= 30 * 2**30, 'campaign disk guard')


def seed(id_, tag):
    return int.from_bytes(hashlib.sha256(f'psB|{tag}|{id_}'.encode()).digest()[:8], 'little')


def noise(image, rng):
    return np.clip(np.rint(image.astype(np.float32) + rng.normal(0, 8, image.shape)), 0, 255).astype(np.uint8)


def condition(image, id_, name):
    if name in ('clean_d4', 'identity'):
        return image
    if name == 'noise_8':
        return noise(image, np.random.default_rng(seed(id_, 'noise8')))
    spec = [EXTRA_OPS[name]] if name in EXTRA_OPS else X.spec(id_, name)
    return T.apply(image, spec)


def full_photo(a, rng):
    family = int(rng.integers(10))
    log_uniform = lambda: float(np.exp(rng.uniform(np.log(.5), np.log(2))))
    if family == 0:
        return T.permute(a, PERMS[int(rng.integers(5))])
    if family == 1:
        return T.gamma(a, log_uniform())
    if family == 2:
        return T.blur(a, float(rng.uniform(.5, 1.5)))
    if family == 3:
        return T.saturation(a, float(rng.uniform(0, 2)))
    if family == 4:
        return T.brightness(a, float(rng.uniform(.6, 1.5)))
    if family == 5:
        return T.contrast(a, float(rng.uniform(.6, 1.5)))
    if family == 6:
        return T.hue(a, float(rng.uniform(-.15, .15)))
    if family == 7:
        return noise(a, rng)
    if family == 8:
        return T.channel_gain(a, rng.uniform(.8, 1.2, size=3))
    return T.apply(a, X.spec(str(rng.integers(2**62)), 'mixture_A'))


def augment(a, candidate, rng):
    if candidate not in {'A3', 'A4', 'A5', 'A6', 'A6_CE', 'B_photo', 'D'}:
        return a
    if candidate == 'A5':
        return np.stack([T.saturation(im, 0.) for im in a])
    out = a.copy()
    for i, im in enumerate(a):
        if candidate in ('A6', 'A6_CE') or rng.random() < .5:
            out[i] = (T.permute(im, PERMS[int(rng.integers(5))]) if candidate == 'A3'
                      else full_photo(im, rng))
    return out


def native_size(candidate):
    return 128 if candidate in {'B', 'B2', 'B_noise', 'B_photo', 'C', 'C_D8', 'C_D16', 'G'} else 224


def images(ids, source, cond='identity'):
    result = []
    for id_ in ids:
        with Image.open(source / f'{id_}.png') as img:
            a = np.asarray(img.convert('RGB'))
        require(a.shape == (256, 256, 3), f'bad image shape: {id_}')
        result.append(condition(a, id_, cond))
    return np.stack(result)


def resized(a, size):
    if size == 224:
        return np.stack([X.FG.crop_resize(im, None) for im in a])
    return np.stack([np.asarray(Image.fromarray(im).resize((size, size), Image.Resampling.BICUBIC)) for im in a])


class Adaptation(A.D2):
    """Reuse the archived D2 prefix, tail, normalization and optimizer."""
    def __init__(self, name):
        if name == 'D':
            nn.Module.__init__(self)
            model, self.info = X.build('convnextv2_t', 'cpu')
            require(self.info['weights_sha256'] == V2_SHA, 'ConvNeXt V2 weights hash')
            self.tail = A.F.Tail(model, 1)
            self.prefix = nn.Sequential(model.stem, *model.stages[:3])
            self.prefix.requires_grad_(False).eval()
            self.stage2 = nn.Identity()
        else:
            super().__init__()
        self.name = name
        if name in {'E', 'E_polar'}:
            self.tail = ScaleTail(self.tail, polar=name == 'E_polar')
        self.use_bf16 = True

    def forward(self, x):
        with torch.no_grad():
            h = self.prefix(x)
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
            h = self.stage2(h)
            return (self.tail(h, x) if self.name in {'E', 'E_polar'} else self.tail([h])).float()

    def opt(self):
        if self.name == 'D':
            return torch.optim.AdamW([dict(params=self.tail.stage3.parameters(), lr=5e-5),
                                      dict(params=[p for n, p in self.tail.named_parameters()
                                                   if not n.startswith('stage3.')], lr=1e-3)], weight_decay=.05)
        if self.name in {'E', 'E_polar'}:
            return torch.optim.AdamW([
                dict(params=self.stage2.parameters(), lr=2e-5),
                dict(params=self.tail.original.parameters(), lr=5e-5),
                dict(params=[p for n, p in self.tail.named_parameters()
                             if not n.startswith('original.')], lr=1e-3)],
                weight_decay=.05)
        return super().opt()


def build(candidate):
    if candidate in {'B', 'B2', 'B_noise', 'B_photo'}:
        return HaarClassifier(2 if candidate == 'B2' else 1, candidate in {'B_noise', 'B_photo'})
    if candidate in {'C', 'C_D8', 'C_D16', 'G'}:
        return GroupClassifier(candidate == 'G', {'C_D8': 8, 'C_D16': 16}.get(candidate, 4))
    return Adaptation(candidate)


def input_tensor(a, views, net):
    if isinstance(net, Adaptation):
        return A.make_input(a, views, net.info)
    x = torch.from_numpy(a.astype(np.float32) / 255.).permute(0, 3, 1, 2)
    out = torch.empty_like(x)
    for view in np.unique(views):
        ix = np.flatnonzero(views == view)
        out[ix] = action(x[ix], int(view))
    return out.contiguous().to(DEVICE)


def forward(net, x, bf16):
    if isinstance(net, Adaptation):
        net.use_bf16 = bf16
        return net(x)
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=bf16):
        return net(x).float()


def finite(tensor):
    require(bool(torch.isfinite(tensor).all()), 'nonfinite tensor')


def group_probe(net, x, entry):
    rotations = net.rotations
    axis = torch.linspace(-1, 1, x.shape[-1], device=x.device)
    yy, xx = torch.meshgrid(axis, axis, indexing='ij')
    # Band-limit the signal and suppress boundary padding in the approximate actions.
    smooth = torch.exp(-7 * ((xx-.23)**2 + (yy+.16)**2))
    probe = x if rotations == 4 else smooth[None, None].repeat(1, 3, 1, 1)
    layers = net.features(probe)
    base = net(probe)
    errors, output_errors = [], []
    for g in range(2 * rotations):
        transformed = action(probe, g, rotations)
        for left, right in zip(net.features(transformed), layers, strict=True):
            expected = group_action(right, g, rotations)
            errors.append(float((left-expected).norm() / expected.norm().clamp_min(1e-6)))
        output_errors.append(float((net(transformed)-base).abs().max()))
    entry['intermediate_equivariance_max_relative'] = max(errors)
    entry['invariance_max_logit_delta'] = max(output_errors)
    eps, logit_eps = (2e-5, 2e-5) if rotations == 4 else (.40, .02)
    require(max(errors) <= eps and max(output_errors) <= logit_eps,
            'intermediate equivariance or invariance exceeds the frozen tolerance')


def qualify(candidate, out):
    """Benchmark requested and smaller batches. Exact layout/mode is used by training."""
    guard()
    records = []
    selected = None
    size = native_size(candidate)
    # Scratch FP32 is sufficient when BF16 numerics fail qualification. Accelerator stays XPU.
    for n, use_bf16, channels_last in [(8, False, False), (32, False, False),
                                       (8, True, False), (32, True, False), (32, True, True)]:
        net = None
        entry = dict(batch=n, bf16=use_bf16, channels_last=channels_last)
        try:
            torch.manual_seed(42)
            net = build(candidate).eval()
            x_cpu = torch.rand(n, 3, size, size)
            with torch.no_grad():
                ref = forward(net, x_cpu, False)
            layout = torch.channels_last if channels_last else torch.contiguous_format
            net = net.to(device=DEVICE, memory_format=layout)
            x = x_cpu.to(device=DEVICE, memory_format=layout)
            torch.xpu.reset_peak_memory_stats()
            with torch.no_grad():
                actual = forward(net, x, use_bf16).cpu()
                finite(actual)
                require(torch.allclose(actual, ref, atol=.06 if use_bf16 else .002,
                                       rtol=.06 if use_bf16 else .002), 'CPU/XPU logits diverge')
                if isinstance(net, GroupClassifier) and candidate != 'G':
                    group_probe(net, x[:1], entry)
            net.train()
            start = time.perf_counter()
            opt = (net.opt() if isinstance(net, Adaptation) else torch.optim.AdamW(net.parameters(), lr=.002))
            target = torch.arange(n, device=DEVICE) % 10
            for _ in range(2):
                opt.zero_grad(set_to_none=True)
                logits = forward(net, x, use_bf16)
                if candidate in {'A6', 'A6_CE'}:
                    other = forward(net, x.flip(1), use_bf16)
                    loss = paired_objective(logits, other, target, .5 if candidate == 'A6' else 0.)
                else:
                    loss = F.cross_entropy(logits, target)
                finite(loss)
                loss.backward()
                grads = [p.grad for p in net.parameters() if p.requires_grad]
                require(all(g is not None for g in grads), 'disconnected trainable parameters')
                for grad in grads:
                    finite(grad)
                opt.step()
            torch.xpu.synchronize()
            entry.update(status='passed', relative_error=float((actual-ref).norm() / ref.norm().clamp_min(1e-6)),
                         train_images_per_second=2*n/(time.perf_counter()-start),
                         peak_xpu_mib=torch.xpu.max_memory_allocated()/2**20, rss_mib=C.rss_mib())
            with torch.inference_mode():
                forward(net, x, use_bf16)
                torch.xpu.synchronize()
                ts = time.perf_counter()
                for _ in range(4):
                    forward(net, x, use_bf16)
                torch.xpu.synchronize()
                entry['inference_views_per_second'] = 4*n/(time.perf_counter()-ts)
            required_bf16 = isinstance(net, Adaptation)
            if n == BATCH and not channels_last and (use_bf16 or not required_bf16):
                selected = entry
        except (RuntimeError, ValueError, NotImplementedError) as exc:
            entry.update(status='failed', reason=str(exc))
        finally:
            records.append(entry)
            if 'opt' in locals():
                del opt
            net = x = logits = loss = other = grads = grad = layers = activated = left = right = None
            torch.xpu.empty_cache()
            write(out / 'qualification.json', dict(device=torch.xpu.get_device_name(0),
                  tests=records, selected=selected, torch=str(torch.__version__)))
    require(selected is not None, 'configured batch/precision failed XPU qualification')
    return selected


def torch_save(path, value):
    temp = path.with_suffix('.tmp')
    torch.save(value, temp)
    os.replace(temp, path)


def np_save(path, **arrays):
    temp = path.with_suffix('.tmp.npz')
    np.savez_compressed(temp, **arrays)
    os.replace(temp, path)


def model_state(net):
    state = net.trainable() if isinstance(net, Adaptation) else net.state_dict()
    return {k: v.detach().cpu() for k, v in state.items()}


def restore(net, state):
    require(set(state) == set(model_state(net)), 'trainable state key mismatch')
    net.load_state_dict(state, strict=not isinstance(net, Adaptation))


def frozen_d2(fold):
    archive = hashlist(ARCHIVE)
    path = W12 / 'runs' / f'D2_fold{fold}' / 'final.pt'
    verify(path, archive[str(path.relative_to(W12))])
    net = Adaptation('D2').to(DEVICE)
    ck = torch.load(path, map_location='cpu', weights_only=True)
    require(ck['epoch'] == 12 and ck['config']['fold'] == fold, 'archived D2 identity')
    require(A.tensorhash(net.prefix) == ck['config']['frozen_prefix_sha256'], 'archived D2 prefix')
    restore(net, ck['trainable'])
    return net.eval(), sha(path)


def fit(net, candidate, training, config, out, bf16):
    checkpoint = out / 'last.pt'
    if (out / 'config.json').exists():
        require(read(out / 'config.json') == config, 'resume configuration mismatch')
    else:
        require(not checkpoint.exists(), 'checkpoint Config missing')
        write(out / 'config.json', config)
    if (out / 'fit_complete.json').exists():
        fitted = read(out / 'fit_complete.json')
        verify(out / 'final.pt', fitted['sha256'])
        payload = torch.load(out / 'final.pt', map_location='cpu', weights_only=True)
        require(payload['epoch'] == config['epochs'] and payload['config'] == config, 'final fit contract')
        restore(net, payload['model'])
        return payload['history']
    opt = net.opt() if isinstance(net, Adaptation) else torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.0001)
    steps = math.ceil(len(training) / BATCH)
    epochs = config['epochs']
    warm = steps * (1 if isinstance(net, Adaptation) else 3)
    total = steps * epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s+1)/warm if s < warm else .5*(1+math.cos(math.pi*(s-warm)/(total-warm))))
    rng, aug_rng = np.random.default_rng(42), np.random.default_rng(10042)
    hist = []
    if checkpoint.exists():
        ck = torch.load(checkpoint, map_location='cpu', weights_only=True)
        require(ck['config'] == config, 'checkpoint config mismatch')
        restore(net, ck['model'])
        opt.load_state_dict(ck['optimizer'])
        sched.load_state_dict(ck['scheduler'])
        rng.bit_generator.state, aug_rng.bit_generator.state = ck['rng'], ck['aug_rng']
        torch.set_rng_state(ck['torch_rng'])
        torch.xpu.set_rng_state(ck['xpu_rng'])
        hist = ck['history']
        require(ck['epoch'] == len(hist) <= epochs, 'checkpoint epoch mismatch')
        del ck
    torch.xpu.reset_peak_memory_stats()
    # One native uint8 bank. Photometric transforms precede resize and normalization.
    pixels = images(training.id, C.TRAIN_DIR) if len(hist) < epochs else None
    pre_resize = candidate in {'B', 'B2', 'B_noise', 'C', 'C_D8', 'C_D16', 'G'}
    if pre_resize and pixels is not None:
        pixels = resized(pixels, native_size(candidate))
    y = training.label.to_numpy()
    for ep in range(len(hist), epochs):
        guard()
        net.train()
        total_loss = 0.
        start = time.perf_counter()
        order = rng.permutation(len(training))
        for pos in range(0, len(order), BATCH):
            ix = order[pos:pos+BATCH]
            views = rng.integers(0, 8, len(ix))
            raw = pixels[ix]
            opt.zero_grad(set_to_none=True)
            target = torch.from_numpy(y[ix]).to(DEVICE)
            # Preserve A3's archived crop -> permutation order exactly.
            if candidate == 'A3':
                original = resized(raw, 224)
                main = augment(original, candidate, aug_rng)
            elif candidate in {'A6', 'A6_CE'}:
                main = resized(raw, native_size(candidate))
            else:
                main = augment(raw, candidate, aug_rng)
                if not pre_resize:
                    main = resized(main, native_size(candidate))
            logits = forward(net, input_tensor(main, views, net), bf16)
            if candidate in {'A6', 'A6_CE'}:
                b = resized(augment(raw, candidate, aug_rng), 224)
                other = forward(net, input_tensor(b, views, net), bf16)
                loss = paired_objective(logits, other, target, .5 if candidate == 'A6' else 0.)
            else:
                loss = F.cross_entropy(logits, target)
            finite(loss)
            loss.backward()
            if pos == 0:
                for param in net.parameters():
                    if param.grad is not None:
                        finite(param.grad)
            opt.step()
            sched.step()
            total_loss += loss.item() * len(ix)
        torch.xpu.synchronize()
        mult = 2 if candidate in {'A6', 'A6_CE'} else 1
        elapsed = time.perf_counter() - start
        hist.append(dict(epoch=ep+1, updates=(ep+1)*steps, image_exposure=(ep+1)*len(y)*mult,
                         loss=total_loss/len(y), seconds=elapsed, images_per_second=len(y)*mult/elapsed,
                         peak_xpu_mib=torch.xpu.max_memory_allocated()/2**20, rss_mib=C.rss_mib()))
        state = dict(epoch=ep+1, config=config, model=model_state(net), history=hist,
                     optimizer=opt.state_dict(), scheduler=sched.state_dict(), rng=rng.bit_generator.state,
                     aug_rng=aug_rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                     xpu_rng=torch.xpu.get_rng_state().cpu())
        torch_save(checkpoint, state)
        del state
        write(out / 'history.json', hist)
        print('EPOCH', hist[-1], flush=True)
    if isinstance(net, Adaptation):
        require(A.tensorhash(net.prefix) == config['frozen_prefix_sha256'], 'frozen prefix changed')
    torch_save(out / 'final.pt', dict(epoch=epochs, config=config, model=model_state(net), history=hist))
    write(out / 'fit_complete.json', {'sha256': sha(out / 'final.pt')})
    return hist


def permutation_features(img):
    """Per-channel light and color/noise statistics, plus channel correlations."""
    a = img[::4, ::4].astype(np.float32) / 255.
    edge = np.concatenate([a[:8].reshape(-1, 3), a[-8:].reshape(-1, 3),
                           a[8:-8, :8].reshape(-1, 3), a[8:-8, -8:].reshape(-1, 3)])
    centre = a[16:48, 16:48].reshape(-1, 3)
    dx = (a[:, 1:] - a[:, :-1]).reshape(-1, 3)
    cov = np.cov(dx.T)
    return np.concatenate([np.quantile(edge, [.1, .5, .9], axis=0).ravel(),
                           np.quantile(centre, [.1, .5, .9, .99], axis=0).ravel(),
                           dx.std(0), cov[np.triu_indices(3, 1)]])


def assert_group_split(train, evaluation):
    require(train.id.is_unique and evaluation.id.is_unique and
            set(train.id).isdisjoint(evaluation.id) and set(train.group).isdisjoint(evaluation.group),
            'group/ID leakage')


def inverse_order(name):
    return ''.join('RGB'[name.index(ch)] for ch in 'RGB')


def fit_permutation(train):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    features, targets = [], []
    for j in range(0, len(train), BATCH):
        for im in images(train.id.iloc[j:j+BATCH], C.TRAIN_DIR):
            for k, order in enumerate(ORDERS):
                features.append(permutation_features(T.permute(im, order)))
                targets.append(k)
    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=500, random_state=42))
    pipe.fit(features, targets)
    require(np.array_equal(pipe.classes_, np.arange(6)), 'permutation class order')
    return pipe


def correction(a, pipe):
    p = pipe.predict_proba([permutation_features(im) for im in a])
    pred = p.argmax(1)
    accepted = p.max(1) >= .8
    chosen = np.where(accepted, pred, 0)
    out = np.stack([T.permute(im, inverse_order(ORDERS[k])) for im, k in zip(a, chosen, strict=True)])
    return out, pred, accepted, p.max(1)


def frozen_embed(model, x):
    """Fixed embedding, independent of every morphology label and outer fold."""
    pre, mid = X.forward(model, x, True)
    return torch.cat([pre, mid], 1)


def fit_specialist(train, net):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    subset = train[train.label.isin([0, 6, 7])]
    encoder, info = X.build('dinov3_cnt', DEVICE)
    require(info['weights_sha256'] == DINO_SHA, 'specialist frozen encoder digest')
    pre = []
    with torch.inference_mode():
        for j in range(0, len(subset), BATCH):
            a = resized(images(subset.id.iloc[j:j+BATCH], C.TRAIN_DIR), 224)
            vals = [frozen_embed(encoder, input_tensor(a, np.full(len(a), v), net)) for v in range(4)]
            pre.append(torch.stack(vals).mean(0).cpu().numpy())
    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=.05, class_weight='balanced',
                                                               max_iter=500, random_state=42))
    pipe.fit(np.concatenate(pre), subset.label.to_numpy())
    require(np.array_equal(pipe.classes_, [0, 6, 7]), 'specialist class order')
    return pipe, encoder


def average(logits):
    l = np.asarray(logits, dtype=np.float64)
    q = np.exp(l - l.max(-1, keepdims=True))
    q /= q.sum(-1, keepdims=True)
    return q.mean(1)


def predict(net, candidate, ids, source, cond, views, bf16, helper=None, resume=None):
    start = time.perf_counter()
    banks, corrections, adjusted = [], [], []
    with torch.inference_mode():
        for j in range(0, len(ids), BATCH):
            if j % 256 == 0:
                guard()
                print('INFERENCE', cond, j, len(ids), flush=True)
            stops = min(j+BATCH, len(ids))
            if resume and (resume / f'{j:05d}.npz').exists():
                with np.load(resume / f'{j:05d}.npz', allow_pickle=False) as cached:
                    require(np.array_equal(cached['id'], ids[j:stops]), 'inference cache ID mismatch')
                    bank = cached['logits']
                    require(bank.shape == (stops-j, views, 10) and np.isfinite(bank).all(),
                            'inference cache logits invalid')
                    require(str(cached['sha256']) == hashlib.sha256(bank.tobytes()).hexdigest(),
                            'inference cache payload changed')
                    banks.append(bank)
                continue
            a = images(ids[j:stops], source, cond)
            if candidate == 'F':
                a, pred, accepted, conf = correction(a, helper)
                corrections.extend(zip(ids[j:stops], [ORDERS[k] for k in pred], accepted, conf, strict=True))
            if candidate == 'A5':
                a = augment(a, 'A5', None)
            a = resized(a, native_size(candidate))
            logits, embeddings = [], []
            for v in range(views):
                x = input_tensor(a, np.full(len(a), v), net)
                z = forward(net, x, bf16)
                finite(z)
                logits.append(z.cpu().numpy())
                if candidate == 'E_specialist' and v < 4:
                    embeddings.append(frozen_embed(helper[1], x).cpu().numpy())
            bank = np.stack(logits, axis=1)
            if embeddings:
                adjusted.append(helper[0].predict_proba(np.mean(embeddings, axis=0)))
            banks.append(bank)
            if resume:
                np_save(resume / f'{j:05d}.npz', id=ids[j:stops], logits=bank,
                        sha256=hashlib.sha256(bank.tobytes()).hexdigest())
    logits = np.concatenate(banks)
    p = average(logits)
    if adjusted:
        p = specialist_probabilities(p, np.concatenate(adjusted))
    diagnostics = {'seconds': time.perf_counter() - start, 'views': views}
    if corrections:
        frame = pd.DataFrame(corrections, columns=['id', 'predicted_order', 'accepted', 'confidence'])
        known = cond.startswith('perm_') or cond in ('clean_d4', 'identity')
        diagnostics['coverage'] = float(frame.accepted.mean())
        diagnostics['changed_fraction'] = float((frame.accepted & (frame.predicted_order != 'RGB')).mean())
        if known:
            expected = cond[5:] if cond.startswith('perm_') else 'RGB'
            diagnostics['order_accuracy'] = float((frame.predicted_order == expected).mean())
            accepted = frame[frame.accepted]
            diagnostics['accepted_order_accuracy'] = (float((accepted.predicted_order == expected).mean())
                                                       if len(accepted) else None)
    return p, logits, diagnostics


def approved_membership():
    membership = FINAL / 'final_train.csv'
    family = FINAL / 'final_membership_with_families.csv'
    verify(membership, TRAIN_SHA)
    verify(family, FAMILY_SHA)
    d, f = pd.read_csv(membership), pd.read_csv(family)
    reference = clean()
    require(len(d) == 2979 and d.id.is_unique and d[COLS].equals(f[COLS]), 'final membership count/metadata')
    require(d[COLS].equals(reference[reference.id.isin(d.id)][COLS].reset_index(drop=True)), 'approved clean set')
    require(f.groupby('acquisition_family').label.nunique().max() == 1, 'discordant final family')
    verify(ROOT / 'data/sample_submission.csv', TEMPLATE_SHA)
    labels = pd.read_csv(ROOT / 'data/train.csv').set_index('id')
    require(np.array_equal(labels.loc[d.id, 'label'].to_numpy(), d.label.to_numpy()), 'official label mismatch')
    return d


def evaluate(net, candidate, evaluation, out, bf16, helper):
    from analysis import json_clean

    panel = D2_EXTRAS[candidate] if candidate == 'D2_extra' else (*CONDITIONS, *D2_EXTRAS.get(candidate, ()))
    logs = {}
    for cond in panel:
        guard()
        p, logits, timing = predict(net, candidate, evaluation.id.to_numpy(dtype=str),
                                    C.TRAIN_DIR, cond, 8 if cond == 'clean_d4' else 4,
                                    bf16, helper=helper)
        C.save_probs(out / f'{cond}.csv', evaluation, p)
        np_save(out / f'{cond}_logits.npz', id=evaluation.id.to_numpy(dtype=str),
                fold=evaluation.fold.to_numpy(), group=evaluation.group.to_numpy(),
                label=evaluation.label.to_numpy(), logits=logits, class_order=np.arange(10),
                logit_role='unmodified D2' if candidate == 'E_specialist' else 'classifier')
        logs[cond] = dict(**C.metrics(p, evaluation.label.to_numpy()), **timing)
        print('EVAL', cond, logs[cond]['weighted_f1'], flush=True)
    if candidate == 'F':
        logs['cost_contract'] = 'One CPU prediction per image, unchanged D2 forwards and views'
        logs['matched_reference_forward_views'] = {key: val['views'] for key, val in logs.items()
                                                   if isinstance(val, dict)}
    write(out / 'metrics.json', json_clean(logs))


def args_parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('qualify', 'develop', 'final'))
    p.add_argument('candidate')
    p.add_argument('out', type=Path)
    p.add_argument('--fold', type=int, choices=(1, 2, 3, 4))
    p.add_argument('--lock-fd', type=int, required=True)
    return p.parse_args()


def main():
    args = args_parse()
    require(os.path.samestat(os.fstat(args.lock_fd), os.stat(CAMPAIGN / 'accelerator.lock')), 'campaign lock FD')
    out = args.out.resolve()
    require(out.is_relative_to(CAMPAIGN / 'continuation'), 'worker output outside campaign continuation')
    require(not (out / 'completion.json').exists(), 'completed worker output is immutable')
    require((out / 'request.json').is_file(), 'controller request missing')
    req = read(out / 'request.json')
    require(req['candidate'] == args.candidate and req['scope'] == args.mode and
            req['fold'] == args.fold and req['strict_sha256'] == STRICT_SHA, 'worker request mismatch')
    remaining = int(req['deadline_epoch'] - time.time())
    require(remaining > 0, 'global deadline elapsed')
    signal.alarm(remaining)
    torch.set_num_threads(4)
    guard()
    torch.manual_seed(42)
    torch.xpu.manual_seed_all(42)
    candidate = args.candidate
    if args.mode == 'qualify':
        qualify(candidate, out)
        complete(out)
        return
    q = req.get('qualification')
    if q is not None:
        verify(Path(q['path']), q['sha256'])
        bf16 = read(q['path'])['selected']['bf16']
    else:
        require(candidate in FROZEN_RUNS, 'training requires successful qualification')
        bf16 = True

    helper = None
    train_seconds = 0.
    if args.mode == 'develop':
        m = A.dataset()
        require(args.fold is not None, 'outer fold required')
        train, evaluation = m[m.fold != args.fold], m[m.fold == args.fold]
        assert_group_split(train, evaluation)
        atomic(out / 'evaluation_membership.csv', evaluation.to_csv(index=False))
    else:
        require(candidate not in FROZEN_RUNS and not args.fold, 'final scope unavailable')
        decision = Path(req['promotion']['path'])
        verify(decision, req['promotion']['sha256'])
        require(bool(read(decision)['confirmed_by']), 'independent promotion missing')
        train = approved_membership()

    atomic(out / 'training_membership.csv', train.to_csv(index=False))
    config = dict(request=req, torch=str(torch.__version__), batch=BATCH, bf16=bf16, seed=42,
                  epochs=EPOCHS.get(candidate, 0), weights=None, train_n=len(train))
    if candidate in FROZEN_RUNS:
        net, base_hash = frozen_d2(args.fold)
        config.update(archived_d2_sha256=base_hash, weights=net.info)
        write(out / 'config.json', config)
        start = time.perf_counter()
        if candidate == 'F':
            helper = fit_permutation(train)
        elif candidate == 'E_specialist':
            helper = fit_specialist(train, net)
        train_seconds = time.perf_counter() - start
    else:
        net = build(candidate).to(DEVICE)
        if isinstance(net, Adaptation):
            config.update(weights=net.info, frozen_prefix_sha256=A.tensorhash(net.prefix))
        hist = fit(net, candidate, train, config, out, bf16)
        train_seconds = sum(h['seconds'] for h in hist)
    net.eval()
    if args.mode == 'develop':
        evaluate(net, candidate, evaluation, out, bf16, helper)
    else:
        ids = template().id.to_numpy(dtype=str)
        cache = out / 'test_batches'
        cache.mkdir(exist_ok=True)
        cache_contract = cache / 'contract.json'
        cache_key = dict(checkpoint_sha256=sha(out / 'final.pt'), template_sha256=TEMPLATE_SHA, request=req)
        if cache_contract.exists():
            require(read(cache_contract) == cache_key, 'final inference cache configuration mismatch')
        else:
            write(cache_contract, cache_key)
        p, logits, timing = predict(net, candidate, ids, ROOT / 'data/test', 'clean_d4', 8, bf16,
                                    resume=cache)
        np_save(out / 'test_logits.npz', id=ids, logits=logits, class_order=np.arange(10))
        atomic(out / 'probabilities.csv', pd.DataFrame(p, columns=PC).assign(id=ids)[['id', *PC]].to_csv(index=False))
        atomic(out / 'submission.csv', pd.DataFrame({'id': ids, 'label': p.argmax(1)}).to_csv(index=False))
        report = validate(out / 'submission.csv', out / 'probabilities.csv')
        write(out / 'submission_validation.json', report)
        write(out / 'provenance.json', dict(request=req, training_membership_sha256=TRAIN_SHA,
              family_sha256=FAMILY_SHA, test_template_sha256=TEMPLATE_SHA,
              checkpoint_sha256=sha(out / 'final.pt'), infer=timing, **report))
    complete(out, train_seconds=train_seconds, peak_xpu_mib=torch.xpu.max_memory_allocated()/2**20,
             rss_mib=C.rss_mib())


if __name__ == '__main__':
    main()
