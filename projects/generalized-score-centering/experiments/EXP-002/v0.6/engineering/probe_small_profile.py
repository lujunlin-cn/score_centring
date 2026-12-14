"""Profile the seven-projection 0.6B learner on fixed g02 author_smoke prefixes.

Run this standalone next to the reviewed engineering modules and probe_block_reference.
No updates or extra draws. Compare the uninstrumented and instrumented full-gradient
hashes. Timing events are consumed after the entire backward pass has drained.
Device ranges describe stream elapsed time (including submission gaps), not pure
kernel occupancy. Projection and attention estimates use the exact invocation
counts weighted by sampled layers. Whole-forward/backward timings are measured.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager, ExitStack
import cProfile
import csv
from pathlib import Path
import socket
import sys
import time
from unittest.mock import patch

from probe_block_reference import bind, checksum, q_hash, smoke


LENGTHS = (32, 128, 384, 1024)
FAMILIES = {'v_proj', 'k_proj', 'q_proj', 'down_proj', 'gate_proj', 'up_proj', 'o_proj'}


def work_counts(length, layers, sizes, parameters, dx_width=4):
    """Count active calls, including history-only top K/V and first-copy FP32 traffic."""
    from objective import time_intervals
    intervals = time_intervals(length)
    widths = [stop-max(start, 1) for start, stop in intervals]
    if len(intervals) != 8 or min(widths) <= 1 or max(widths) > 128 or set(sizes) != FAMILIES:
        raise ValueError('Expected one nontrivial decode tile in each of eight intervals')
    calls = tiles = rounded = 0
    for i, width in enumerate(widths):
        visits = len(intervals)-i
        for name, elements in sizes.items():
            # For the final layer only K and V link a tile to later losses.
            active = visits * (layers-1) + (visits if name in ('k_proj', 'v_proj') else 1)
            calls += active
            tiles += active * ((width+dx_width-1)//dx_width)
            rounded += active * width * elements
    return dict(dw_calls=calls, dx_matmuls=tiles, ordered_pair_updates=rounded,
                kv_calls=2*((layers-1)*sum(range(1, 9))+8), lm_head_decode_calls=8,
                fp32_accumulations=8, tensor_bytes_first_microbatch=parameters*(6+7*10),
                tensor_bytes_later_microbatch=parameters*8*10)


class Meter:
    """Record sparse same-stream event pairs and all call counts, grouped by size."""
    def __init__(self, device, layers):
        import torch
        self.npu = torch.npu if device.type == 'npu' else None
        self.stream = self.npu.current_stream(device.index) if self.npu else None
        self.layers = set(layers)
        self.counts = Counter()
        self.samples = defaultdict(list)
        self.interval = 0
        self.dw_key = None

    def stamp(self):
        event = None
        if self.npu:
            event = self.npu.Event(enable_timing=True)
            event.record(self.stream)
        return event, time.perf_counter_ns(), time.thread_time_ns()

    def note(self, key, start, stop):
        self.counts[key] += 1
        if start:
            self.samples[key].append((start, stop))

    @contextmanager
    def span(self, name):
        start = self.stamp()
        try:
            yield
        finally:
            self.note((name, '', self.interval, 0), start, self.stamp())

    def results(self):
        # The caller drains the stream exactly once before this method.
        rows = []
        for key, calls in sorted(self.counts.items()):
            stage, family, segment, width = key
            values = self.samples[key]
            row = dict(stage=stage, family=family, interval=segment, width=width,
                       calls=calls, sampled=len(values))
            if values:
                scale = calls / len(values)
                elapsed = sum(b[1]-a[1] for a, b in values) / 1e6
                cpu = sum(b[2]-a[2] for a, b in values) / 1e6
                row.update(host_ms=elapsed*scale, thread_cpu_ms=cpu*scale)
                if self.npu:
                    row['stream_ms'] = sum(a[0].elapsed_time(b[0]) for a, b in values) * scale
            rows.append(row)
        return rows


class TimedKernel:
    """Keep Triton's grid syntax and time just the launch after all operand copies."""
    def __init__(self, kernel, meter):
        self.kernel = kernel
        self.meter = meter

    def __getitem__(self, grid):
        launch = self.kernel[grid]
        if self.meter.dw_key is None:
            return launch

        def timed(*args, **kwargs):
            start = self.meter.stamp()
            result = launch(*args, **kwargs)
            self.meter.note(('dw_kernel', *self.meter.dw_key), start, self.meter.stamp())
            return result
        return timed


@contextmanager
def instrument(model, meter):
    """Annotate the actual backward entry points, never replace their arithmetic."""
    import torch
    import ordered_attention
    from triton_projection import OrderedWithInputTiles
    from input_shapes import ShapeLinear
    from ordered_attention import ReverseKV
    weights = {}
    for layer, block in enumerate(model.model.layers):
        for name, module in block.named_modules():
            family = name.split('.')[-1]
            if family in FAMILIES:
                weights[module.weight.data_ptr()] = (layer, family)
    if len(weights) != len(model.model.layers) * 7:
        raise RuntimeError('Expected all seven projections on every layer')
    projection = OrderedWithInputTiles.backward
    head = ShapeLinear.backward
    attention = ReverseKV.backward
    kv_forward = ReverseKV.forward
    current_layer = 0
    original_backward = torch.Tensor.backward
    parameters = model.named_parameters
    reduce_pending = False

    def linear(ctx, grad, later):
        if grad is None:
            return projection(ctx, grad, later)
        inputs, weight = ctx.saved_tensors
        layer, family = weights[weight.data_ptr()]
        key = family, meter.interval, inputs.size(1)
        if layer not in meter.layers:
            if meter.npu:
                meter.note(('dw_kernel', *key), None, None)
            for stage in ('projection_dx', 'projection_dw'):
                meter.note((stage, *key), None, None)
            return projection(ctx, grad, later)
        reduce = ctx.reduce
        start = meter.stamp()

        def timed_weight(*args):
            boundary = meter.stamp()
            meter.dw_key = key
            try:
                output = reduce(*args)
            finally:
                meter.dw_key = None
            end = meter.stamp()
            meter.note(('projection_dx', *key), start, boundary)
            meter.note(('projection_dw', *key), boundary, end)
            return output

        ctx.reduce = timed_weight
        try:
            return projection(ctx, grad, later)
        finally:
            ctx.reduce = reduce

    def lm_head(ctx, incoming):
        if ctx.saved_tensors[1].data_ptr() != model.lm_head.weight.data_ptr():
            raise RuntimeError('Unexpected native dW path outside LM head')
        with meter.span('lm_head_decode'):
            return head(ctx, incoming)

    def remember_layer(ctx, *args):
        nonlocal current_layer
        ctx.profile_layer = current_layer
        current_layer = (current_layer + 1) % len(model.model.layers)
        return kv_forward(ctx, *args)

    def kv(ctx, incoming, later_k, later_v):
        if incoming is None:
            return attention(ctx, incoming, later_k, later_v)
        key = '', meter.interval, incoming.shape[1]
        if ctx.profile_layer not in meter.layers:
            for stage in ('attention_dq', 'kv_key', 'kv_value'):
                meter.note((stage, *key), None, None)
            return attention(ctx, incoming, later_k, later_v)
        if ctx.which == 'triton':
            import triton_kv as backend
        else:
            backend = ordered_attention
        accumulate = backend.accumulate
        stamps = []

        def measured(*args):
            stamps.append(meter.stamp())
            return accumulate(*args)

        with patch.object(backend, 'accumulate', measured):
            start = meter.stamp()
            result = attention(ctx, incoming, later_k, later_v)
            end = meter.stamp()
        key_start, value_start = stamps
        meter.note(('attention_dq', *key), start, key_start)
        meter.note(('kv_key', *key), key_start, value_start)
        meter.note(('kv_value', *key), value_start, end)
        return result

    def backward(loss, *args, **kwargs):
        nonlocal reduce_pending
        meter.interval += 1
        with meter.span('vjp'):
            result = original_backward(loss, *args, **kwargs)
        reduce_pending = True
        return result

    def named(*args, **kwargs):
        nonlocal reduce_pending
        if reduce_pending:
            reduce_pending = False
            with meter.span('fp32_accumulate'):
                yield from parameters(*args, **kwargs)
        else:
            yield from parameters(*args, **kwargs)

    with ExitStack() as stack:
        if meter.npu:
            import triton_weight_kernel as module
            kernel = TimedKernel(module.reverse_weight_kernel, meter)
            stack.enter_context(patch.object(module, 'reverse_weight_kernel', kernel))
        for cls, method, wrapper in ((OrderedWithInputTiles, 'backward', linear),
                                     (ShapeLinear, 'backward', lm_head),
                                     (ReverseKV, 'forward', remember_layer), (ReverseKV, 'backward', kv)):
            stack.enter_context(patch.object(cls, method, staticmethod(wrapper)))
        stack.enter_context(patch.object(torch.Tensor, 'backward', backward))
        stack.enter_context(patch.object(model, 'named_parameters', named))
        yield


def measured_python(profile):
    """Count exclusive host-thread Python CPU, keeping dispatch and waits separate."""
    rows = []
    for entry in profile.getstats():
        code = entry.code
        if isinstance(code, str):
            continue
        rows.append(dict(source=Path(code.co_filename).name, line=code.co_firstlineno, function=code.co_name,
                         calls=entry.callcount, self_cpu_ms=1000 * entry.inlinetime))
    return sorted(rows, key=lambda row: row['self_cpu_ms'], reverse=True)


def distribution(rows):
    import torch
    from policy import probabilities
    with torch.no_grad():
        return torch.stack([probabilities(row) for _, part in rows for row in part.unbind()])


def pin_trace(model, prompt, tokens, identity):
    """Recover all prefix q from one 1024-position replay checked against the archived bytes."""
    import accelerated_learner as learner
    import torch
    from policy import probabilities
    if len(tokens) != 1024 or set(learner.ORDERED) != FAMILIES or len(learner.ORDERED) != 7:
        raise RuntimeError('Expected the fixed seven-projection 1024-token trace')
    rows = learner.replay(model, prompt, tokens, None, None, 'A', trace=True)
    with torch.no_grad():
        q = torch.stack([probabilities(row) for _, row in rows])
    if q.shape != (1024, 2, 151936) or q_hash(q) != identity['q_sha256']:
        raise RuntimeError('Full g02 behavior probability SHA-256 mismatch')
    return q.detach()


def run_pass(model, prompt, tokens, q, factors, arm, *, layers=None, python_profile=False):
    import accelerated_learner as learner
    import torch
    from gradient_gate import inspect
    from objective import backward_fp32
    from recovery_gate import tensor_digest
    npu = torch.npu if prompt.device.type == 'npu' else None
    sync = npu.synchronize if npu else lambda: None
    model.zero_grad(set_to_none=True)
    meter = Meter(prompt.device, layers) if layers is not None else None
    profile = cProfile.Profile(time.thread_time) if python_profile else None
    logits = []
    original = learner.teacher_logits

    def remember(*args, **kwargs):
        chunks = original(*args, **kwargs)
        logits.extend((start, part.detach()) for start, part in chunks)
        return chunks

    grads = {}
    with ExitStack() as stack:
        if meter:
            stack.enter_context(instrument(model, meter))
        stack.enter_context(patch.object(learner, 'teacher_logits', remember))
        sync()
        if npu:
            npu.reset_peak_memory_stats(0)
        started = time.perf_counter()
        terms = learner.replay(model, prompt, tokens, q if arm == 'B' else None, factors, arm)
        sync()
        forward = time.perf_counter() - started
        digest = q_hash(distribution(logits))
        if digest != q_hash(q):
            raise RuntimeError(f'Changed prefix q at length {len(tokens)}: {digest}')
        losses = torch.stack(terms).detach().cpu()
        if not torch.isfinite(losses).all():
            raise RuntimeError('Nonfinite loss')
        logits.clear()
        sync()
        start_cpu = time.thread_time()
        started = time.perf_counter()
        if profile:
            profile.enable()
        try:
            backward_fp32(model, terms, grads)
        finally:
            if profile:
                profile.disable()
        submitted = time.perf_counter() - started
        thread_cpu = time.thread_time() - start_cpu
        sync()
        backward = time.perf_counter() - started
        peak = npu.max_memory_allocated(0) if npu else None
    del terms
    stats = inspect(model, grads)
    info = dict(length=len(tokens), arm=arm, forward_loss_s=forward, backward_s=backward,
                backward_submit_s=submitted, backward_drain_s=backward-submitted,
                backward_host_thread_cpu_s=thread_cpu, peak_bytes=peak, q_sha256=digest,
                loss_sha256=q_hash(losses), gradient_sha256=tensor_digest(grads),
                tensors=stats['tensors'], elements=stats['elements'], gradient_norm=stats['norm'])
    if meter:
        rows = meter.results()
        if meter.interval != 8 or sum(r['stage'] == 'fp32_accumulate' for r in rows) != 8:
            raise RuntimeError('Missing one or more FP32 intervals')
        if {r['family'] for r in rows if r['stage'] == 'projection_dw'} != FAMILIES:
            raise RuntimeError('Unexpected projection layout')
        if any(not r['sampled'] for r in rows):
            raise RuntimeError('Unsampled operator group, select a non-terminal layer')
        info.update(sampled_layers=sorted(meter.layers), rows=rows, breakdown=breakdown(rows))
    if profile:
        functions = measured_python(profile)
        info.update(python_top=functions[:40], python_self_cpu_ms=sum(r['self_cpu_ms'] for r in functions))
    return info


def breakdown(rows):
    """Report nested intervals separately. Miscellaneous VJP work includes native prefill."""
    totals = defaultdict(float)
    calls = Counter()
    for row in rows:
        key = row['stage']
        totals[key] += row.get('stream_ms', row['host_ms'])
        calls[key] += row['calls']
    nested = ('fp32_accumulate', 'vjp', 'dw_kernel')
    exclusive = {name: value for name, value in totals.items() if name not in nested}
    return dict(clock='npu_stream' if 'stream_ms' in rows[0] else 'host', calls=dict(calls),
                vjp_ms=totals['vjp'], fp32_ms=totals['fp32_accumulate'], sampled_ms=exclusive,
                dw_kernel_within_projection_dw_ms=totals.get('dw_kernel'),
                residual_vjp_ms=totals['vjp']-sum(exclusive.values()))


def match(reference, trial):
    for name in ('q_sha256', 'loss_sha256', 'gradient_sha256', 'tensors', 'elements', 'length', 'arm'):
        if trial[name] != reference[name]:
            raise RuntimeError(f'Profile altered {name} at length {trial["length"]}')
    return trial['backward_s'] / reference['backward_s']


def bench(output, args, node):
    import accelerated_learner as learner
    import torch
    import torch_npu
    import triton
    from build_data import record
    torch.npu.set_device(0)
    identity, model, prompt, tokens, factors = smoke(node, args.arm)
    count = len(model.model.layers)
    layers = args.layers if args.layers is not None else [count//2]
    if min(layers) < 0 or max(layers) >= count or min(layers) == count - 1:
        raise ValueError('Select layers in range and at least one non-terminal layer')
    files = [Path(__file__).with_name(name + '.py') for name in (
        'probe_small_profile', 'probe_block_reference', 'accelerated_learner', 'block_replay', 'exact_forward',
        'wide_replay', 'ordered_attention', 'input_shapes', 'triton_projection', 'triton_weight',
        'triton_weight_kernel', 'triton_kv', 'triton_kv_kernel')]
    sizes = {name.split('.')[-1]: module.weight.numel() for name, module in model.model.layers[0].named_modules()
             if name.split('.')[-1] in FAMILIES}
    parameters = sum(p.numel() for p in model.parameters())
    counts = {length: work_counts(length, count, sizes, parameters) for length in args.lengths}
    record(output / 'input.json', dict(command=sys.argv, identity=identity, plan=learner.plan(), host=socket.gethostname(),
            expected_counts=counts, projection_elements=sizes,
            layers=layers, all_layers=count, training_updates=0, engineering_only=True,
            torch=torch.__version__, torch_npu=torch_npu.__version__, triton=triton.__version__,
            files={file.name: checksum(file) for file in files}))
    q = pin_trace(model, prompt, tokens, identity)
    print('Q_MATCH', identity['model'], args.arm, identity['q_sha256'], flush=True)
    # The first short pass compiles both the carry and the no-carry variants.
    def measure(length, **kwargs):
        return run_pass(model, prompt, tokens[:length], q[:length], factors[:length], args.arm, **kwargs)

    warmup = measure(32)
    record(output / 'warmup.json', warmup)
    print('WARMUP', warmup['backward_s'], flush=True)
    summary = []
    for length in args.lengths:
        reference = measure(length)
        record(output / f'baseline_{length}.json', reference)
        print('BASELINE', length, reference['forward_loss_s'], reference['backward_s'], flush=True)
        profile = measure(length, layers=layers)
        record(output / f'events_{length}.json', profile)
        ratio = match(reference, profile)
        calls = profile['breakdown']['calls']
        if (calls['projection_dw'] != counts[length]['dw_calls'] or calls['projection_dx'] != calls['projection_dw']
                or calls['dw_kernel'] != calls['projection_dw']
                or calls['kv_key'] + calls['kv_value'] != counts[length]['kv_calls']):
            raise RuntimeError('Measured call counts differ from eight-tile causal schedule')
        row = dict(length=length, baseline_s=reference['backward_s'], event_overhead_ratio=ratio,
                   breakdown=profile['breakdown'])
        with (output / f'events_{length}.csv').open('x', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(profile['rows'][0]))
            writer.writeheader()
            writer.writerows(profile['rows'])
        if args.python:
            python = measure(length, python_profile=True)
            record(output / f'python_{length}.json', python)
            row.update(python_overhead_ratio=match(reference, python), python_self_cpu_ms=python['python_self_cpu_ms'])
        summary.append(row)
        print('PROFILE', row, flush=True)
    record(output / 'summary.json', dict(results=summary, exact_hashes=True, training_updates=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', type=int, choices=(2, 3), required=True)
    parser.add_argument('--arm', choices=('A', 'B'), default='A')
    parser.add_argument('--lengths', nargs='+', type=int, choices=LENGTHS, default=LENGTHS)
    parser.add_argument('--layers', nargs='+', type=int)
    parser.add_argument('--python', action='store_true', help='Separate host-thread cProfile pass per length')
    args = parser.parse_args()
    if len(args.lengths) != len(set(args.lengths)):
        parser.error('Use unique lengths')
    output = args.output.resolve()
    node = bind(args.device, args.arm)
    if node != 0:
        parser.error('The seven-projection probe requires the 0.6B primary host')
    output.mkdir()
    try:
        bench(output, args, node)
    except BaseException as error:
        from build_data import record
        record(output / 'failure.json', dict(error=repr(error), command=sys.argv))
        raise


if __name__ == '__main__':
    main()
