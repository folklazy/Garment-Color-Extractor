"""Bounded CPU timing supplement for M2; never relaunch the seven-method suite.

Uses the previous timing runner's region loaders and timer. Only RGB->LAB,
11-anchor histogram, frozen class projection and frozen Multicolor rule are timed.
Image/mask I/O, erosion, fitting, parsing and website IPC are outside that scope.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import resource
import time
import warnings
from datetime import datetime, timezone


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    args_parser = argparse.ArgumentParser(description=__doc__)
    args_parser.add_argument('--output', type=Path, required=True)
    args_parser.add_argument('--workspace', type=Path, required=True)
    args_parser.add_argument('--cctv-root', type=Path, required=True)
    args = args_parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
        os.environ[key] = '2'
    legacy = repo/'outputs/color-timing-benchmark-20261130/benchmark_color_speed.py'
    parent_summary = repo/'outputs/color-timing-benchmark-20261130/TIMING_SUMMARY.json'
    source = repo/'src/garment_color/research_methods.py'
    artifact = repo/'outputs/color-methods-20261101/classic_m2_m5.joblib'
    bound = json.loads((repo/'outputs/color-methods-20261101/m4_category_lab_prototypes_v1.json').read_text())
    assert digest(artifact) == bound['source_joblib_sha256'], 'Frozen suite artifact mismatch'
    spec = importlib.util.spec_from_file_location('previous_color_timing', legacy)
    helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
    helper.REPO = repo
    helper.WORKSPACE = args.workspace.resolve()
    helper.CCTV600_DIR = args.cctv_root.resolve()
    helper.cv2.setNumThreads(2); helper.torch.set_num_threads(2)
    assert not helper.torch.cuda.is_initialized(), 'CPU-only supplement'
    start = time.perf_counter()
    sources = {str(p.relative_to(repo)): digest(p) for p in [Path(__file__), legacy, parent_summary, source, artifact]}
    config = dict(method='M2',implementation='RGB_LAB_11_ANCHOR_SOFT_PROJECTION',rounds=3,
        warmup='one full population pass',threads=2,device='CPU',
        measurement_scope='Prepared original RGB pixels -> LAB -> 11-anchor soft histogram -> frozen projection -> color ID; excludes I/O, mask erosion, model loading, parsing, palette, API/DB',
        sources_sha256=sources,started_utc=datetime.now(timezone.utc).isoformat())
    (output/'MANIFEST.json').write_text(json.dumps(config, indent=2))
    suite = helper.joblib.load(artifact)

    def predict(item):
        hist = suite._bcn11_hist(helper.srgb_to_cielab(item['pixels']))
        probs = (hist @ suite.bcn_to_ccihp)[1:12]
        probs /= probs.sum()
        return 12 if 1 - probs.max() >= suite.tau_multi_m2 else int(probs.argmax() + 1)

    expected_summary = json.loads(parent_summary.read_text())
    results = {}
    membership = {}
    for group, loader in [
        ('ccihp_614', lambda: helper.load_ccihp_614()[0]),
        ('cctv600_first200', lambda: helper.load_cctv600_regions(max_images=200)[0]),
    ]:
        print('LOAD', group, flush=True)
        with helper.threadpool_limits(limits=2):
            items = loader()
            expected_n = expected_summary[group]['population']['regions']
            assert len(items) == expected_n, 'Changed population count'
            counts = helper.np.array([it['n_pixels'] for it in items])
            prior = expected_summary[group]['population']
            assert counts.min() == prior['pixels_min'] and counts.max() == prior['pixels_max']
            assert round(float(counts.mean()),1) == prior['pixels_mean']
            keys = set(); h = hashlib.sha256()
            for item in items:
                key = (str(item['image_id']),item['person_id'],item['category'])
                assert key not in keys, 'Duplicate region'; keys.add(key)
                h.update(json.dumps(key,separators=(',',':')).encode())
                h.update(helper.np.ascontiguousarray(item['pixels']).tobytes())
            membership[group] = h.hexdigest()
            # Independent original reference path for M2, outside the timed region.
            # Same histogram source, complete suite features; no M5 prediction.
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', UserWarning)
                reference = []
                for item in items:
                    features = suite.extract_kmeans_and_features(item['pixels'],item['pixels'])
                    p = (features['bcn_hist'] @ suite.bcn_to_ccihp)[1:12]
                    p /= p.sum()
                    reference.append(12 if 1 - p.max() >= suite.tau_multi_m2 else int(p.argmax() + 1))
                predictions, stats = helper.run_timed(items, predict, rounds=3, sync_cuda=False)
            assert predictions == reference, 'M2 complete-feature parity failed'
            if group == 'ccihp_614':
                with helper.np.load(repo/'outputs/color-methods-20261101/validation_predictions.npz',allow_pickle=False) as f:
                    frozen = f['M2'].tolist()
                assert len(frozen) == len(predictions) and predictions == frozen, 'Frozen M2 predictions differ'
            results[group] = dict(stats=stats,ordered_population_pixels_sha256=membership[group],
                exact_parity_complete_feature_reference=len(predictions),
                frozen_prediction_match=len(predictions) if group=='ccihp_614' else None,
                old_population_summary_matches=True)
            print(group, json.dumps(stats), flush=True)
            (output/'PROGRESS.json').write_text(json.dumps(results, indent=2))
    assert all(digest(repo/name) == value for name,value in sources.items()), 'Source changed during timing'
    assert not helper.torch.cuda.is_initialized()
    result=dict(**config,finished_utc=datetime.now(timezone.utc).isoformat(),python=platform.python_version(),
        cpu_count=os.cpu_count(),max_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        elapsed_seconds=time.perf_counter()-start,results=results,
        new_parser_or_detector_calls=0,training_calls=0,website_changed=False,
        limitations=['Separate timing session on a shared server; not paired with prior methods.',
          'Legacy run has no ordered pixel hash for byte-level cross-run comparison; matched loaders, counts and pixel summaries plus frozen CCIHP output parity.',
          'Percentiles summarize three-round average times per region, not all individual calls.',
          'M5 remains one timed round in the historical runner; no claim of equal rounds across all seven.'])
    (output/'TIMING_SUMMARY.json').write_text(json.dumps(result,indent=2))
    print('DONE', flush=True)

if __name__ == '__main__':
    main()
