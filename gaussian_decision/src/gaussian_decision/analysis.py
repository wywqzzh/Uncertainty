"""Self-contained validation, closed-loop summaries and scientific figures."""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import torch
from scipy.special import ndtr
from scipy.stats import norm, wasserstein_distance
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from .checkpoint import load
from .data import atomic_json, prepare
from .metrics import predict, metrics, evaluate
from .simulation import simulate, simulated_frame
from .task import PATHS, PRIOR_VARIANCE, geometry
from .posterior import WinnerProbability

COLORS = {'1': '#0072B2', '.25': '#009E73', '.125': '#E69F00', '.0625': '#CC79A7', 'no_mask': '#555555'}
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.dpi': 170, 'pdf.fonttype': 42})


def save_figure(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix('.png'), bbox_inches='tight')
    fig.savefig(path.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)


def history_figure(record, path):
    history = [h for h in record['history'] if 'validation' in h]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3), layout='constrained')
    epochs = [h['epoch'] for h in history]
    axes[0].plot(epochs, [h['validation']['mean']['selection_score'] for h in history])
    axes[0].set(ylabel='Validation NLL', xlabel='Epoch')
    for key, label in [('fixation_top1', 'Fixation'), ('terminal_stop_top1', 'Terminal STOP'), ('choice_top1', 'Choice')]:
        axes[1].plot(epochs, [h['validation']['mean'][key] for h in history], label=label)
    axes[1].set(ylabel='Accuracy', xlabel='Epoch', ylim=(0, 1)); axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].legend(frameon=False, fontsize=8)
    for key, label in [('near_precision', 'Near precision'), ('retention', 'Retention')]:
        axes[2].plot(epochs, [h['parameters'][key] for h in history], label=label)
    axes[2].legend(frameon=False); axes[2].set(xlabel='Epoch', ylabel='Parameter')
    for ax in axes:
        ax.axvline(record['best_epoch'], color='.5', ls=':', lw=1)
    save_figure(fig, path)


def parameter_figures(model, prepared, folder):
    parameters = model.parameter_summary()
    atomic_json(folder/'parameters.json', parameters)
    d = np.linspace(0, geometry()[1].max(), 300)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), layout='constrained')
    for c, p in enumerate(prepared):
        label = p['name'].split('-c')[1].split('_')[0] if '-c' in p['name'] else 'No mask'
        precision = parameters['near_precision']*(parameters['a_far']+(1-parameters['a_far'])*
                                                  (1-d/d.max())**parameters['gamma'][c])
        gain = PRIOR_VARIANCE*precision/(1+PRIOR_VARIANCE*precision)
        axes[0].plot(d, precision, label=label)
        axes[1].plot(d, gain, label=label)
    axes[0].set(xlabel='Distance / edge length', ylabel='Observation precision')
    axes[1].set(xlabel='Distance / edge length', ylabel='Prior-state update gain', ylim=(0, 1))
    for ax in axes:
        ax.legend(frameon=False, title='Contrast', fontsize=7)
    save_figure(fig, folder/'figs/2_observation')
    fig, axes = plt.subplots(1, 2, figsize=(9, 3), layout='constrained')
    labels = ['Bias', 'Node certainty', 'Path certainty']
    coefficients = [parameters['stop_bias'], *parameters['stop_weights']]
    if 'confidence_weight' in parameters:
        labels.append('Max probability'); coefficients.append(parameters['confidence_weight'])
    axes[0].bar(labels, coefficients, color='#009E73'); axes[0].axhline(0, color='.5', lw=.7)
    axes[0].set(ylabel='STOP coefficient'); axes[0].tick_params(axis='x', labelrotation=20)
    if 'value_weights' in parameters:
        x = np.arange(len(parameters['value_weights']))+1
        axes[1].bar(x-.18, parameters['value_weights'], width=.36, label='Value', color='#0072B2')
        axes[1].bar(x+.18, -np.array(parameters['sd_weights']), width=.36, label='SD penalty', color='#D55E00')
        axes[1].set(xlabel='Depth' if len(x) == 3 else 'Node', ylabel='Choice coefficient', xticks=x)
        axes[1].legend(frameon=False)
    elif 'penalty' in parameters:
        axes[1].bar(['Mean', 'SD'], [1/parameters['temperature'], -parameters['penalty']/parameters['temperature']],
                    color=['#0072B2', '#D55E00'])
        axes[1].set(ylabel='Choice coefficient')
    else:
        axes[1].axis('off'); axes[1].text(.5, .5, 'Choice = posterior winner probability', ha='center')
    save_figure(fig, folder/'figs/3_parameters')


def prediction_figures(m, folder):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), layout='constrained')
    count = np.asarray(m['fixation_step_count'])
    keep = count >= 10
    for key, label in [('fixation_step_top1', 'Top1'), ('fixation_step_top2', 'Top2')]:
        axes[0].plot((np.arange(len(count))+1)[keep], np.asarray(m[key])[keep], 'o-', ms=3, label=label)
    axes[0].set(xlabel='Fixation number', ylabel='Fixation accuracy', ylim=(0, 1)); axes[0].legend(frameon=False)
    keys = ['continue_top1', 'terminal_stop_top1', 'stop_top1']
    axes[1].bar(['Continue', 'Terminal', 'All states'], [m[k] for k in keys], color='#009E73')
    axes[1].set(ylabel='STOP accuracy', ylim=(0, 1))
    axes[2].bar(['Top1', 'Top2'], [m['choice_top1'], m['choice_top2']], color='#D55E00')
    axes[2].set(ylabel='Choice accuracy', ylim=(0, 1))
    for ax in axes:
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    save_figure(fig, folder/'1_prediction')
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), layout='constrained')
    for ax, key, title in zip(axes, ['fixation_confusion', 'stop_confusion', 'choice_confusion'], ['Fixation', 'STOP', 'Choice']):
        c = np.asarray(m[key], dtype=float)
        c = c/np.maximum(c.sum(1, keepdims=True), 1)
        image = ax.imshow(c, vmin=0, vmax=1, cmap='Blues')
        ax.set(xlabel='Predicted', ylabel='Observed', title=title)
    fig.colorbar(image, ax=axes, shrink=.7, label='Row probability')
    save_figure(fig, folder/'2_confusion')


def behavior_metrics(frame, result):
    actual = np.array([len(s) for s in frame.fixation_seq])
    simulated = result['lengths']
    rewards = np.array(frame.node_values.tolist())[:, PATHS-1].sum(-1)
    chosen = result['choices']
    ranks = (rewards > rewards[np.arange(len(frame)), chosen, None]).sum(-1)+1
    real_choice = (np.array(frame.chosen_path.tolist())[:,None] == PATHS).all(-1).argmax(-1)
    real_ranks = (rewards > rewards[np.arange(len(frame)), real_choice, None]).sum(-1)+1
    return dict(real_mean=float(actual.mean()), simulated_mean=float(simulated.mean()),
        real_tail_ge10=float((actual>=10).mean()), simulated_tail_ge10=float((simulated>=10).mean()),
        wasserstein=float(wasserstein_distance(actual, simulated)), truncated=float(result['truncated'].mean()),
        real_top1=float((real_ranks<=1).mean()), real_top2=float((real_ranks<=2).mean()),
        simulated_top1=float((ranks<=1).mean()), simulated_top2=float((ranks<=2).mean()))


def behavior_figure(frame, simulations, stats, path):
    real = np.array([len(s) for s in frame.fixation_seq])
    maximum = max(real.max(initial=0), max(s['lengths'].max(initial=0) for s in simulations))
    x = np.arange(maximum+1)
    real_p = np.bincount(real, minlength=maximum+1)/len(real)
    sim_p = np.array([np.bincount(s['lengths'], minlength=maximum+1)/len(real) for s in simulations])
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), layout='constrained')
    axes[0].plot(x, real_p, 'o-', ms=3, label='Observed', color='.15')
    axes[0].plot(x, sim_p.mean(0), 'o-', ms=3, label='Simulated', color='#0072B2')
    axes[0].fill_between(x, sim_p.min(0), sim_p.max(0), color='#0072B2', alpha=.2)
    axes[0].set(xlabel='Fixation count', ylabel='Trial proportion')
    axes[0].legend(frameon=False)
    def hazard(p):
        support = np.cumsum(p[::-1])[::-1]
        return np.divide(p, support, out=np.full_like(p, np.nan), where=support>0)
    axes[1].plot(x, hazard(real_p), label='Observed', color='.15')
    stop_counts = np.array([np.bincount(s['lengths'][~s['truncated']], minlength=maximum+1)
                            for s in simulations]).sum(0)
    at_risk = np.array([(s['lengths'][:,None]>=x).sum(0) for s in simulations]).sum(0)
    sim_hazard = np.divide(stop_counts, at_risk, out=np.full(len(x), np.nan), where=at_risk>0)
    axes[1].plot(x, sim_hazard, label='Simulated', color='#0072B2')
    axes[1].set(xlabel='Completed fixations', ylabel='Empirical stop probability', ylim=(0, 1))
    axes[1].legend(frameon=False)
    axes[2].bar(np.arange(2)-.18, [stats[0]['real_top1'], stats[0]['real_top2']], .36, color='.2', label='Observed')
    values = np.array([[s['simulated_top1'], s['simulated_top2']] for s in stats])
    axes[2].bar(np.arange(2)+.18, values.mean(0), .36, color='#0072B2', label='Simulated', yerr=values.std(0))
    axes[2].set(xticks=[0,1], xticklabels=['Top1 reward', 'Top2 reward'], ylabel='Choice proportion', ylim=(0, 1))
    axes[2].legend(frameon=False)
    for ax in axes:
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    save_figure(fig, path)


def belief_figure(prediction, batch, path):
    lengths = batch.lengths.cpu().numpy()
    fixations = batch.fixations.cpu().numpy()
    variance = prediction['variance']
    count = variance.shape[1]
    seen = np.zeros((len(lengths), 14), dtype=bool)
    seen_means, unseen_means, supports = [], [], []
    for t in range(count):
        if t:
            idx = np.where(lengths >= t)[0]
            seen[idx, fixations[idx, t-1]-1] = True
        active = lengths >= t
        valid = np.isfinite(variance[:, t]) & active[:, None]
        def avg(mask):
            return float(variance[:, t][mask].mean()) if mask.any() else np.nan
        seen_means.append(avg(valid & seen)); unseen_means.append(avg(valid & ~seen))
        supports.append(int(active.sum()))
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), layout='constrained')
    axes[0].plot(seen_means, label='Fixated nodes'); axes[0].plot(unseen_means, label='Unfixated nodes')
    axes[0].axhline(PRIOR_VARIANCE, color='.5', ls=':', label='Prior')
    axes[0].set(xlabel='Completed fixations', ylabel='Mean node variance'); axes[0].legend(frameon=False)
    axes[1].plot(supports); axes[1].set(xlabel='Completed fixations', ylabel='Trials remaining')
    save_figure(fig, path)


def trial_figure(frame, prediction, batch, model, path):
    choice = batch.choices.cpu().numpy()
    predicted = prediction['choice_log_probs'].argmax(-1)
    errors = np.flatnonzero(choice != predicted)
    # Fixed validation rule: first two incorrect and first correct trials in source order.
    selected = [*errors[:2], *np.flatnonzero(choice == predicted)[:1]]
    xy, _ = geometry()
    nodes = PATHS-1
    for i in selected:
        row = frame.iloc[i]; t = len(row.fixation_seq)
        m, p = prediction['mean'][i, t], prediction['variance'][i, t]
        pm, pp = m[nodes].mean(-1), p[nodes].sum(-1)/9.
        rewards = np.asarray(row.node_values)[nodes].sum(-1)
        fig, axes = plt.subplots(1, 3, figsize=(14, 5), layout='constrained', gridspec_kw={'width_ratios':[1.4,1, .7]})
        for route in PATHS:
            chain = np.r_[0, route]
            axes[0].plot(xy[chain,0], xy[chain,1], color='.8', lw=1)
        for j in range(14):
            x,y = xy[j+1]
            axes[0].scatter(x,y, s=160, facecolor='white', edgecolor='.3', zorder=3)
            axes[0].text(x,y,str(j+1), ha='center', va='center', fontsize=8)
            axes[0].text(x,y-.18, f'{3.5+2.5*m[j]:.2f} ± {2.5*np.sqrt(p[j]):.2f}', ha='center', fontsize=7)
        axes[0].set_aspect('equal'); axes[0].axis('off')
        axes[0].set_title('Node mean ± SD')
        r = np.linspace(0,21,600)
        for j in range(8):
            width = 2 if j == choice[i] else 1
            axes[1].plot(r, norm.pdf(r,10.5+7.5*pm[j],7.5*np.sqrt(pp[j])), lw=width, label=f'P{j+1}')
        axes[1].set(xlabel='Path total reward', ylabel='Probability density')
        axes[1].legend(ncol=2, frameon=False, fontsize=7)
        prob = np.exp(prediction['choice_log_probs'][i])
        colors = ['#0072B2' if j == choice[i] else '.65' for j in range(8)]
        axes[2].barh(np.arange(8), prob, color=colors)
        axes[2].set(yticks=np.arange(8), yticklabels=[f'P{j+1}' for j in range(8)], xlabel='Choice probability', xlim=(0,1))
        axes[2].invert_yaxis(); axes[2].xaxis.set_major_formatter(PercentFormatter(1))
        fig.suptitle(f'Trial {row.trial_uid} | observed P{choice[i]+1}, predicted P{predicted[i]+1} | '
                     f'reward-best P{rewards.argmax()+1}\nFixations: '+ ' → '.join(map(str,row.fixation_seq)), fontsize=10)
        save_figure(fig, path/f'trial_{row.trial_uid}')


def analyze(folder, split_root, device='cpu', limit=None):
    folder = Path(folder)
    model, best = load(folder/'best.pt', device)
    _, last = load(folder/'last.pt', 'cpu')
    config = best['config']
    prepared = prepare(config, split_root, device, limit=limit)
    model.eval()
    history_figure(last, folder/'figs/1_training')
    parameter_figures(model, prepared, folder)
    summaries, sim_summaries = [], []
    for c, entry in enumerate(prepared):
        name, part = entry['name'], entry['validation']
        output = folder/'validation'/name
        output.mkdir(parents=True, exist_ok=True)
        pred = predict(model, part['batch'], c, beliefs=True)
        metric = metrics(pred, part['batch'])
        if config['variant'] == 'posterior':
            original = model.winner
            model.winner = WinnerProbability(max(1024, config['integration_points']*4)).to(device)
            dense = predict(model, part['batch'], c)
            model.winner = original
            dense_metrics = metrics(dense, part['batch'])
            numerical = dict(integration_points=config['integration_points'],
                reference_points=max(1024, config['integration_points']*4),
                choice_probability_max_difference=float(np.abs(np.exp(pred['choice_log_probs'])-
                                                             np.exp(dense['choice_log_probs'])).max()),
                selection_score_difference=abs(metric['selection_score']-dense_metrics['selection_score']),
                raw_mass_error_max=pred['posterior_mass_error_max'])
            atomic_json(output/'integration_audit.json', numerical)
            if (numerical['choice_probability_max_difference'] > .002 or
                numerical['selection_score_difference'] > .001 or numerical['raw_mass_error_max'] > .005):
                raise RuntimeError(f'Fitted posterior resolution requires refinement: {name}: {numerical}')
        joblib.dump(pred, output/'prediction.joblib', compress=3)
        atomic_json(output/'metrics.json', metric)
        summaries.append(dict(dataset=name, **{k:v for k,v in metric.items() if not isinstance(v, list)}))
        figs = folder/'figs'/name
        prediction_figures(metric, figs)
        belief_figure(pred, part['batch'], figs/'4_belief')
        trial_figure(part['frame'], pred, part['batch'], model, figs/'trials')
        simulations, stats = [], []
        for seed in (1234,1235,1236):
            result = simulate(model, part['batch'].values, c, seed=seed)
            generated = simulated_frame(part['frame'], result)
            sim_path = folder/'simulation'/name/f'seed_{seed}'
            sim_path.mkdir(parents=True, exist_ok=True)
            joblib.dump(generated, sim_path/f'{name}.joblib', compress=3)
            joblib.dump(dict(seed=seed, max_fixations=30, policy='stochastic',
                source_trial_ids=part['frame'].trial_uid.to_numpy(), **result), sim_path/'metadata.joblib', compress=3)
            stat = behavior_metrics(part['frame'], result)
            stats.append(stat); simulations.append(result)
            sim_summaries.append(dict(dataset=name, seed=seed, **stat))
        deterministic = simulate(model, part['batch'].values, c, deterministic=True)
        joblib.dump(deterministic, output/'deterministic_check.joblib', compress=3)
        behavior_figure(part['frame'], simulations, stats, figs/'3_behavior')
        # Diagnose support outside the task range; no clipping or renormalization.
        t = part['batch'].lengths.cpu().numpy(); idx = np.arange(len(t))
        m,p = pred['mean'][idx,t],pred['variance'][idx,t]
        outside = ndtr((-1-m)/np.sqrt(p))+ndtr((m-1)/np.sqrt(p))
        atomic_json(output/'belief_diagnostics.json', dict(terminal_outside_mass_mean=float(outside.mean()),
            terminal_outside_mass_max=float(outside.max()), terminal_variance_mean=float(p.mean())))
    pd.DataFrame(summaries).to_csv(folder/'validation_metrics.csv', index=False)
    pd.DataFrame(sim_summaries).to_csv(folder/'simulation_metrics.csv', index=False)
    train = evaluate(model, prepared, 'train')
    atomic_json(folder/'train_metrics.json', train)
    k = sum(p.numel() for p in model.parameters())
    n = sum(v['trials'] for v in train['conditions'].values())
    raw_nll = sum(v['raw_nll_sum'] for v in train['conditions'].values())
    pd.DataFrame([dict(parameters=k, train_trials=n, raw_train_nll=raw_nll,
        aic=2*raw_nll+2*k, bic=2*raw_nll+k*np.log(n),
        interpretation='Descriptive only: validation-selected, normalized-loss, non-MLE checkpoint')]).to_csv(folder/'information_criteria.csv', index=False)
    atomic_json(folder/'status.json', dict(stage='complete', epoch=last['epoch'],
        target=last['config']['epochs'], best_epoch=best['epoch'], best_score=best['best_score'],
        test_evaluated=False, simulations=3*len(prepared)))


def summarize(root):
    root = Path(root)
    rows, simulations = [], []
    for path in sorted((root/'fits').glob('*/*/*/validation_metrics.csv')):
        monkey, partition, variant = path.relative_to(root/'fits').parts[:3]
        frame = pd.read_csv(path).assign(monkey=monkey, partition=partition, variant=variant)
        rows.append(frame)
        simulations.append(pd.read_csv(path.parent/'simulation_metrics.csv').assign(monkey=monkey, partition=partition, variant=variant))
    if not rows:
        return
    folder = root/'summary'; folder.mkdir(parents=True, exist_ok=True)
    frame = pd.concat(rows, ignore_index=True)
    frame.to_csv(folder/'validation_metrics.csv', index=False)
    pd.concat(simulations, ignore_index=True).to_csv(folder/'simulation_metrics.csv', index=False)
    for monkey in frame.monkey.unique():
        data = frame[frame.monkey == monkey]
        order = [f'{"Xixi_mask_bhv" if monkey == "xixi" else "Yaya_mask_mvb"}-c{c}_dedup' for c in ('0.0625','0.125','0.25','1')]
        order += ['Xixi5_dedup' if monkey == 'xixi' else 'Yaya20_dedup']
        fig, axes = plt.subplots(1,4,figsize=(14,3),layout='constrained')
        for ax, key, label in zip(axes, ['fixation_top1','terminal_stop_top1','stop_top1','choice_top1'],
                                  ['Fixation','Terminal STOP','All STOP','Choice']):
            for variant in data.variant.unique():
                values = data[data.variant == variant].set_index('dataset')[key].reindex(order)
                ax.plot(range(5), values, 'o-', ms=3, label=variant.replace('_',' '))
            ax.set(xticks=range(5),xticklabels=['.0625','.125','.25','1','No mask'],ylabel=f'{label} accuracy',ylim=(0,1))
            ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.tick_params(axis='x',labelrotation=25)
        axes[0].legend(frameon=False,fontsize=6)
        save_figure(fig, folder/f'{monkey}_accuracy')
