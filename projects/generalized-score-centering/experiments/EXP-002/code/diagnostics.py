"""Full-sequence and sampled-token gradient diagnostics and paired prompt summaries."""
import math
import random

import numpy as np
import torch

from analysis_metrics import summarize
from countdown_data import digest, encode, stable_seed, write_json
from policy import (GROUP_SIZE, LEARNER, RESPONSE_LIMIT, probability_hashes, selected_objective,
                    sequence_logits, source_weights, text_parameters)


def energy(gradients):
    total = torch.stack([gradient.float().norm().square() for gradient in gradients]).sum().item()
    if not math.isfinite(total):
        raise RuntimeError("Non-finite parameter gradient")
    return total


def inner(first, second):
    return math.fsum(torch.dot(a.float().flatten(), b.float().flatten()).item()
                     for a, b in zip(first, second, strict=True))


def sample_positions(length, seed):
    n_bins = min(length, 4)
    rng = random.Random(seed)
    positions = []
    for idx in range(n_bins):
        lower, upper = length * idx // n_bins, length * (idx + 1) // n_bins
        positions.append((rng.randrange(lower, upper), upper - lower))
    return positions


def trajectory(learner, initial, group, lane, parameters, positions, reward_sum, total_score):
    response = group.tokens[lane]
    prompt = group.row["input_ids"]
    q = source_weights(group, lane, LEARNER)
    logits = sequence_logits(learner, prompt, response, LEARNER)
    action = torch.tensor(response, dtype=torch.long, device=LEARNER)
    with torch.no_grad():
        log_p = sequence_logits(learner, prompt, response, LEARNER).log_softmax(dim=-1)
        log_p0 = sequence_logits(initial, prompt, response, LEARNER).log_softmax(dim=-1)
        p0 = log_p0.exp()
        p = log_p.exp()
        log_q = torch.where(q > 0, q.log(), 0)
        kl_qp = (q * (log_q - log_p)).sum(dim=-1)
        kl_p0p = (p0 * (log_p0 - log_p)).sum(dim=-1)
        log_ratio = (log_q - log_p).gather(1, action[:, None]).flatten()
        proxy = 1 + q.square().sum(dim=-1) - 2 * q.gather(1, action[:, None]).flatten()
        row = dict(reward=group.rewards[lane], response_tokens=len(response),
                   logit_local_energy=proxy.sum().item(), kl_qp=kl_qp.mean().item(),
                   kl_p0p=kl_p0p.mean().item(), mean_abs_log_ratio=log_ratio.abs().mean().item(),
                   same_path_max_probability_change=(p0 - p).abs().max().item())
    centered = selected_objective(logits, action, q)
    full_gradients = torch.autograd.grad(centered.sum(), parameters, retain_graph=bool(positions))
    row["full_energy"] = energy(full_gradients)
    for idx, gradient in enumerate(full_gradients):
        total_score[idx].add_(gradient)
        if reward_sum is not None and row["reward"]:
            reward_sum[idx].add_(gradient)
    del full_gradients
    vectors = {}
    if positions:
        local_energy = 0.0
        position_records = []
        for position_index, (position, weight) in enumerate(positions):
            local = torch.autograd.grad(centered[position], parameters, retain_graph=True)
            local_norm = energy(local)
            del local
            numerical = q[position] - p0[position]
            policy = p0[position] - p[position]
            drift_num = torch.autograd.grad((logits[position] * numerical).sum(), parameters,
                                            retain_graph=True)
            drift_policy = torch.autograd.grad((logits[position] * policy).sum(), parameters,
                                               retain_graph=position_index + 1 < len(positions))
            local_energy += weight * local_norm
            position_records.append(dict(position=position, ht_weight=weight, local_energy=local_norm,
                                         numerical_logit_norm=numerical.norm().item(),
                                         policy_logit_norm=policy.norm().item(),
                                         numerical_parameter_energy=energy(drift_num),
                                         policy_parameter_energy=energy(drift_policy),
                                         parameter_inner=inner(drift_num, drift_policy)))
            for name, probability in (("q", q), ("p0", p0), ("p", p)):
                vectors[f"{lane}_{position}_{name}"] = probability[position].cpu().numpy()
            del drift_num, drift_policy
        row.update(local_energy_ht=local_energy, cross_energy_ht=row["full_energy"] - local_energy,
                   positions=position_records)
    return row, vectors


def diagnostic_order(rows, seed, local_count):
    ordered = sorted(rows, key=lambda row: digest(f"{seed}:local-split:{row['semantic_id']}".encode()))
    return ordered[:local_count], ordered[local_count:]


def group_trace(group):
    # Hash the exact multinomial weights with one host transfer per prompt group.
    return {**group.trace, "q_sha256": probability_hashes(group)}


def run_diagnostics(learner, initial, sampler, tokenizer, rows, case_dir, local_count, seed, replay):
    case_dir.mkdir()
    probability_directory = case_dir / "sampled_probabilities"
    probability_directory.mkdir()
    local, rest = diagnostic_order(rows, seed, local_count)
    n_calibration = len(local) // 2
    parameters = tuple(text_parameters(learner).values())
    total_score = [torch.zeros_like(parameter, dtype=torch.float32) for parameter in parameters]
    calibration, evaluation, cpu_vectors = [], [], []
    total_rewards = 0
    trajectory_count = 0
    all_measures = []
    with (case_dir / 'groups.jsonl').open('xb', buffering=0) as handle:
        for number, row in enumerate([*local, *rest]):
            semantic_id = row["semantic_id"]
            seed_group = stable_seed(seed, "diagnostic-rollout", semantic_id)
            group = sampler.sample_groups([row], [seed_group], limit=RESPONSE_LIMIT,
                                          count=GROUP_SIZE)[0]
            trace = group_trace(group)
            if semantic_id in replay:
                if replay[semantic_id] != [trace['prompt_sha256'], trace['responses_sha256'], trace['q_sha256']]:
                    raise RuntimeError(f"Diagnostic behavior replay calibration mismatch for {semantic_id}")
            else:
                replay[semantic_id] = [trace['prompt_sha256'], trace['responses_sha256'], trace['q_sha256']]
            measure_local = number < local_count
            evaluate_group = n_calibration <= number < local_count
            group_reward_sum = [torch.zeros_like(parameter, dtype=torch.float32)
                                for parameter in parameters] if evaluate_group else None
            values, probabilities = [], {}
            for lane, tokens in enumerate(group.tokens):
                positions = sample_positions(len(tokens), stable_seed(seed, "positions", semantic_id, lane)) if measure_local else []
                result, arrays = trajectory(learner, initial, group, lane, parameters, positions,
                                            group_reward_sum, total_score)
                if case_dir.name == "shared0" and result["same_path_max_probability_change"] != 0:
                    raise RuntimeError("Shared initial weights disagree on the same diagnostic path")
                values.append(result)
                probabilities.update(arrays)
                total_rewards += result["reward"]
                trajectory_count += 1
                all_measures.append(result)
            if probabilities:
                with (probability_directory / f"{semantic_id}.npz").open('xb') as output:
                    np.savez_compressed(output, **probabilities)
            if number < n_calibration:
                calibration.append(values)
            elif evaluate_group:
                evaluation.append(values)
                cpu_vectors.append([value.cpu() for value in group_reward_sum])
            handle.write(encode({"behavior": trace, "metrics": values}) + b'\n')
            print(f"{case_dir.name} diagnostic prompt {number + 1}/{len(rows)}", flush=True)
            del group, group_reward_sum
    gram = [[0.0] * len(cpu_vectors) for _ in cpu_vectors]
    for i, first in enumerate(cpu_vectors):
        for j in range(i + 1):
            gram[i][j] = gram[j][i] = inner(first, cpu_vectors[j])
    report = summarize(calibration, evaluation, gram, stable_seed(seed, "bootstrap"))
    cross = [value["cross_energy_ht"] for group in calibration + evaluation for value in group]
    def average(key):
        return math.fsum(row[key] for row in all_measures) / len(all_measures)

    site_records = [point for row in all_measures for point in row.get("positions", [])]
    drift = {field: math.fsum(site[field] for site in site_records) / len(site_records)
             for field in ("numerical_logit_norm", "policy_logit_norm", "numerical_parameter_energy",
                           "policy_parameter_energy", "parameter_inner")}
    report.update(mean_kl_qp=average("kl_qp"), mean_kl_p0p=average("kl_p0p"),
                  mean_abs_log_ratio=average("mean_abs_log_ratio"), **drift,
                  max_policy_probability_change=max(r["same_path_max_probability_change"] for r in all_measures),
                  policy_signal=any(r["same_path_max_probability_change"] != 0 for r in all_measures),
                  prompt_groups=len(rows), trajectories=trajectory_count,
                  mean_full_energy=average("full_energy"),
                  signed_cross_mean=math.fsum(cross) / len(cross),
                  ht_cross_quantiles=np.quantile(cross, [0, .25, .5, .75, 1]).tolist(),
                  mean_centered_score_norm=math.sqrt(energy(total_score)) / trajectory_count,
                  reward_rate=total_rewards / trajectory_count, gram=gram)
    write_json(case_dir / "summary.json", report)
    return report
