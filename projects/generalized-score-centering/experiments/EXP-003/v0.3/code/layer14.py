"""Time four isolated 9/11/11/9-layer stages with engineering cotangents."""
import sys
from contextlib import ExitStack
from time import perf_counter
from pathlib import Path
import multiprocessing as mp

from probe import ROOT, initialize
from sampler14 import PATH
from model_layout import QWEN14_STAGES, stage_parameter_map


def _load_stage_parameters(model, names, device, restored):
    """Only module attributes are stage-local. Both weight sources use global keys."""
    import torch
    if restored is not None:
        if not isinstance(restored, dict) or list(restored) != list(names.values()):
            raise ValueError('Stage checkpoint parameter order or global names changed')
        for local, key in names.items():
            value = restored[key]
            if (not isinstance(value, torch.Tensor) or value.device.type != 'cpu'
                    or value.dtype != torch.float32 or value.shape != model.get_parameter(local).shape):
                raise ValueError(f'Invalid CPU FP32 master for {key}')
        for local, key in names.items():
            parent, attr = local.rsplit('.', 1)
            tensor = restored[key].detach().bfloat16().to(device)
            setattr(model.get_submodule(parent), attr, torch.nn.Parameter(tensor))
        return

    from safetensors import safe_open
    from runtime11 import read
    index = read(PATH/'model.safetensors.index.json')['weight_map']
    groups = {}
    for local, key in names.items():
        groups.setdefault(index[key], []).append((local, key))
    for part, keys in groups.items():
        with safe_open(PATH/part, framework='pt', device='cpu') as source:
            for local, key in keys:
                tensor = source.get_tensor(key)
                parent, attr = local.rsplit('.', 1)
                module = model.get_submodule(parent)
                if tensor.shape != getattr(module, attr).shape or tensor.dtype != torch.bfloat16:
                    raise ValueError(f'Changed tensor {key}')
                setattr(module, attr, torch.nn.Parameter(tensor.to(device)))


def build(stage, rank, state_root=None, master_state=None):
    import torch
    from transformers import AutoConfig, Qwen3ForCausalLM
    cfg = AutoConfig.from_pretrained(PATH, local_files_only=True)
    if (cfg.num_hidden_layers, cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads) != (40,5120,40,8):
        raise ValueError('Unexpected pinned Qwen3 architecture')
    cfg._attn_implementation = 'eager'
    begin,end = QWEN14_STAGES[stage]
    cfg.num_hidden_layers = end-begin
    cfg.layer_types = cfg.layer_types[begin:end]
    with torch.device('meta'):
        model = Qwen3ForCausalLM(cfg)
    # Only real stage parameters are loaded. Rotary buffers are rebuilt from the pinned config.
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
    model.model.rotary_emb = Qwen3RotaryEmbedding(config=cfg, device='cpu')
    restored = master_state
    if state_root is not None and master_state is not None:
        raise ValueError('Pass either state_root or master_state, not both')
    if state_root is not None:
        # A formal update checkpoint stores one CPU FP32 master per stage.
        # Load only the active stage and project it to the model's BF16 runtime.
        checkpoint = Path(state_root) / f'A_{stage:03d}.pt'
        if not checkpoint.is_file() or checkpoint.is_symlink():
            raise ValueError(f'Missing stage checkpoint {checkpoint}')
        payload = torch.load(checkpoint, map_location='cpu', mmap=True,
                             weights_only=True)
        if not isinstance(payload, dict) or payload.get('version') != 1:
            raise ValueError(f'Invalid stage checkpoint {checkpoint}')
        restored = payload.get('master')
        if not isinstance(restored, dict):
            raise ValueError(f'Missing stage master {checkpoint}')
    names = stage_parameter_map(model, stage)
    device = torch.device(f'npu:{rank}')
    _load_stage_parameters(model, names, device, restored)
    model.model.rotary_emb.to(device)
    if stage != 0:
        model.model.embed_tokens = None
    if stage != 3:
        model.model.norm = torch.nn.Identity()
        model.lm_head = torch.nn.Identity()
    model.eval()
    if list(dict(model.named_parameters())) != list(names):
        raise ValueError('Lost or reordered stage parameters')
    return model, list(names.values())


def contexts(model, device, optimized, *, forward_cap=4, tile=128):
    from graph_norms import ReductionGraphs, graph_norms, learner_graph_stream
    from graph_dx import DxGraphs, graph_dx
    from input_shapes import PROJECTIONS, NORMS
    from fast_learner import InputBank, RowBank
    from wide_replay import forward_caps
    from exact_forward import decode_layout
    from ordered_attention import ordered_attention
    from probe_paired_step import scoped
    from contextlib import contextmanager
    import torch
    import kv_five
    import ordered_attention as ordered
    from unittest.mock import patch
    projections = [s for s in PROJECTIONS if s != 'lm_head' or isinstance(model.lm_head,torch.nn.Linear)]
    if not hasattr(model, '_stage_graphs'):
        current = torch.npu.current_stream(device.index)
        current.synchronize()
        with learner_graph_stream():
            norms = ReductionGraphs(model, tile=tile)
            dx = DxGraphs(model, tile, families=projections)
        norms.stream = dx.stream = current
        model._stage_graphs = norms, dx
    norms, dx = model._stage_graphs
    if norms.tile != tile or dx.tile != tile:
        raise ValueError('Stage graph tile mismatch')
    @contextmanager
    def activate():
        with ExitStack() as stack:
            stack.enter_context(decode_layout(model, 'down8_mean' if stage_has_norm else 'down8'))
            stack.enter_context(forward_caps(model, projections, forward_cap))
            # Installed only within this isolated process including all retained VJPs.
            if optimized:
                stack.enter_context(patch.object(ordered, 'accumulate', kv_five.accumulate))
            stack.enter_context(ordered_attention(model, chunk=8, which='both'))
            stack.enter_context(graph_dx(model, InputBank(dx, head=False, tail=True) if optimized else dx))
            if isinstance(model.model.norm, torch.nn.Identity):
                # Drop only the final RMSNorm from the original context for non-final stages.
                custom = scoped(graph_norms.__wrapped__, NORMS=tuple(x for x in NORMS if x != 'norm'))
                norm_context = contextmanager(custom)
            else:
                norm_context = graph_norms
            stack.enter_context(norm_context(model, RowBank(norms) if optimized else norms))
            yield
    stage_has_norm = not isinstance(model.model.norm, torch.nn.Identity)
    return activate()


def release_stage(model):
    """Release each captured graph on the device that owns its runtime context."""
    import torch
    if getattr(model, '_stage_graphs', None) is None:
        return
    norms, dx = model._stage_graphs
    with torch.npu.device(dx.device.index):
        torch.npu.synchronize()
        for captured in norms.graphs.values():
            captured.graph.reset()
        for _, captured in dx.graphs.values():
            captured.graph.reset()
        norms.graphs.clear()
        dx.graphs.clear()
        del model._stage_graphs


def forward(model, stage, prefix, ids, injected):
    import torch
    from block_replay import tiles
    def one(x, past, keep):
        args = dict(input_ids=x) if stage == 0 else dict(inputs_embeds=x)
        output = model(**args, past_key_values=past, use_cache=True,
                       logits_to_keep=1 if keep and stage == 3 else 0)
        return output.logits, output.past_key_values

    prefill = prefix if stage == 0 else injected[:, :prefix.shape[1]].contiguous()
    state, past = one(prefill, None, True)
    rows = [(0, state[:, -1:])]
    for start,stop in tiles(len(ids), 128):
        offset = prefix.shape[1]+start-1
        tile = ids[start-1:stop-1,:,0].T if stage == 0 else injected[:,offset:offset+stop-start]
        value,past = one(tile.contiguous(),past,False)
        rows.append((start,value))
    return rows


def measure(model, stage, names, prefix, ids, injected, optimized):
    import torch
    from objective import time_intervals
    from recovery_gate import tensor_digest
    device = prefix.device
    model.zero_grad(set_to_none=True)
    ctx = contexts(model, device, optimized)
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    start = perf_counter()
    grad = {}
    with ctx:
        chunks = forward(model, stage, prefix, ids, injected)
        terms = []
        for t,x in chunks:
            z = x.transpose(0,1).contiguous().float()
            if stage == 3:
                y = z.log_softmax(-1).gather(-1, ids[t:t+len(z)]).squeeze(-1)
            else:
                y = z[:, :, :64].sum(-1)
            terms.extend((y[:,0]-y[:,1]).unbind())
        if len(terms) != len(ids):
            raise RuntimeError('Incomplete stage')
        torch.npu.synchronize()
        forward_s = perf_counter()-start
        for begin,end in time_intervals(len(terms)):
            loss = torch.stack(terms[begin:end]).sum()
            model.zero_grad(set_to_none=True)
            loss.backward(retain_graph=end<len(terms))
            for name,p in zip(names,model.parameters(),strict=True):
                if p.grad is None:
                    raise RuntimeError(f'Missing {name}')
                if name in grad:
                    grad[name].add_(p.grad)
                else:
                    grad[name] = p.grad.detach().float()
                p.grad = None
            if injected is not None:
                injected.grad = None
        torch.npu.synchronize()
        elapsed = perf_counter()-start
        peak = torch.npu.max_memory_allocated()
    outputs = tensor_digest({str(i):x for i,x in chunks})
    norms = torch.stack([g.norm() for g in grad.values()]).cpu().double()
    if not torch.isfinite(norms).all() or norms.norm().item() <= 0:
        raise RuntimeError('Invalid stage gradient')
    return dict(stage=stage, optimized=optimized, length=len(ids), forward_s=forward_s, total_s=elapsed,
                peak_bytes=peak, tensors=len(grad), parameters=sum(g.numel() for g in grad.values()),
                grad_sha256=tensor_digest(grad), output_sha256=outputs, norm=norms.norm().item())


def worker(folder, rank, barrier):
    initialize(folder/f'worker_{rank}')
    import gc
    import torch
    from runtime11 import publish, read
    import kv_five
    torch.npu.set_device(rank)
    device = torch.device(f'npu:{rank}')
    trace = read(ROOT/'sample14a/trace.json')
    verified = read(ROOT/'sample14a/result.json')
    if verified['force']['max_abs'] > 2e-6 or verified['trace'] != __import__('runtime11').digest(trace):
        raise RuntimeError('Missing sample verification')
    prefix = torch.tensor([trace['prompt']]*2, device=device)
    # Cycle only the two saved smoke prefixes for the synthetic 1024-position stress case.
    ids = torch.tensor([(x['tokens']*32)[:1024] for x in trace['outcomes'][:2]],
                       dtype=torch.long,device=device).T.contiguous().unsqueeze(-1)
    for stage in ((0,1) if rank==0 else (3,2)):
        m, names = build(stage, rank)
        publish(folder/f'params_{stage}.json', names)
        print('LOADED', stage, len(names), flush=True)
        rng = torch.Generator().manual_seed(711+stage)
        injected = None
        if stage:
            injected = torch.randn((2,prefix.shape[1]+1023,5120),generator=rng).bfloat16().to(device)
            injected.requires_grad_(True)
        barrier.wait(timeout=900)
        for i, length in enumerate((64, 508, 1024)):
            reference = None
            for fast in ((False,True) if i!=1 else (True,False)):
                report = measure(m,stage,names,prefix,ids[:length],injected,fast)
                publish(folder/f'stage_{stage}_{length}_{int(fast)}.json', report)
                print('STAGE', stage, fast, length, report['total_s'], report['peak_bytes'],flush=True)
                key = (report['grad_sha256'], report['output_sha256'])
                if reference and key != reference:
                    raise ValueError(f'14B stage mismatch {stage} {length}')
                reference = key
        release_stage(m)
        del m, injected
        gc.collect()
        torch.npu.empty_cache()


if __name__ == '__main__':
    folder = ROOT/sys.argv[1]
    folder.mkdir(exist_ok=False)
    ctx = mp.get_context('spawn')
    barrier = ctx.Barrier(2)
    processes = [ctx.Process(target=worker, args=(folder, rank, barrier)) for rank in range(2)]
    for p in processes:
        p.start()
    try:
        while any(p.is_alive() for p in processes):
            if any(p.exitcode not in (None,0) for p in processes):
                raise RuntimeError('14B stage error')
            for p in processes:
                p.join(1)
        if any(p.exitcode for p in processes):
            raise RuntimeError('14B stage process error')
    finally:
        for p in processes:
            if p.is_alive():
                p.terminate()
            p.join(10)
    import json
    records = [json.loads(path.read_bytes()) for path in sorted(folder.glob('stage_*.json'))]
    names = [key for i in range(4) for key in json.loads((folder/f'params_{i}.json').read_bytes())]
    if len(names)!=443 or len(set(names))!=443 or len(records)!=24:
        raise ValueError('Missing stage tests')
    if sum(x['parameters'] for x in records if x['optimized'] and x['length']==1024)!=14768307200:
        raise RuntimeError('Incomplete 14B parameter coverage')
    with (folder/'done.json').open('x') as f:
        json.dump(dict(tests=records,tensors=len(names)), f)
