"""CPU-only, bounded timing for seven existing color methods. No fit or parsing.

External resources: previous timing loader under ignored outputs, frozen suite/
MLP artifacts, CIHP archive and CCTV600 manifest. Fresh output is mandatory.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time
import traceback
import warnings


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic(path, obj):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False)+'\n')
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--cctv-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    out = args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    protocol_path = repo/'configs/COLOR_METHOD_TIMING_V2.json'
    protocol = json.loads(protocol_path.read_text())
    os.environ['CUDA_VISIBLE_DEVICES']=''
    for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
        os.environ[key]=str(protocol['threads'])
    began=time.monotonic()
    progress=dict(status='PREPARING',pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat())
    def status(**values):
        progress.update(values);atomic(out/'STATUS.json',progress)
    def guard():
        if time.monotonic()-began>protocol['max_elapsed_seconds']:raise RuntimeError('TIME_GUARD')
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2>protocol['max_rss_gib']:raise RuntimeError('RSS_GUARD')
        if shutil.disk_usage(out).free/2**30<protocol['min_free_disk_gib']:raise RuntimeError('DISK_GUARD')
    status()
    try:
        helper_path=repo/'outputs/color-timing-benchmark-20261130/benchmark_color_speed.py'
        spec=importlib.util.spec_from_file_location('legacy_timing_loader',helper_path)
        h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
        h.REPO=repo;h.WORKSPACE=args.workspace.resolve();h.CCTV600_DIR=args.cctv_root.resolve()
        h.cv2.setNumThreads(protocol['threads']);h.torch.set_num_threads(protocol['threads'])
        assert not h.torch.cuda.is_initialized()
        artifact=repo/'outputs/color-methods-20261101/classic_m2_m5.joblib'
        bound=json.loads((repo/'outputs/color-methods-20261101/m4_category_lab_prototypes_v1.json').read_text())
        assert sha(artifact)==bound['source_joblib_sha256']
        sources=[Path(__file__).resolve(),protocol_path,helper_path,artifact,
            repo/'src/garment_color/research_methods.py',repo/'src/garment_color/features.py',
            repo/'src/garment_color/classifier.py',repo/'src/garment_color/learned.py',
            repo/'src/garment_color/preprocessor.py',
            repo/'outputs/t4-pilot-20261101/learned_color.pt',
            repo/'outputs/t4-pilot-20261101/REGIONS.json',
            repo/'outputs/color-methods-20261101/validation_predictions.npz']
        hashes={str(p.relative_to(repo)):sha(p) for p in sources}
        env={name:importlib.metadata.version(name) for name in ['numpy','scipy','torch','scikit-learn','threadpoolctl']}
        manifest=dict(protocol=protocol,protocol_sha256=sha(protocol_path),sources_sha256=hashes,
            launch_commit=os.popen('git rev-parse HEAD').read().strip(),packages=env,
            python=sys.version,cpu_count=os.cpu_count(),cv2=h.cv2.__version__,
            load_average=os.getloadavg(),device='CPU',started_utc=progress['started_utc'])
        atomic(out/'MANIFEST.json',manifest)
        suite=h.joblib.load(artifact)
        mlp=h.LearnedColorPredictor(repo/'outputs/t4-pilot-20261101/learned_color.pt',device='cpu',expected_sha256='4145b416f9020422e389210af6eab6adc6d92d6c37af6033f60ffc712969bfde')
        library=h.PrototypeRuleClassifier()
        def m2(it):
            p=(suite._bcn11_hist(h.srgb_to_cielab(it['pixels']))@suite.bcn_to_ccihp)[1:12];p/=p.sum()
            return 12 if 1-p.max()>=suite.tau_multi_m2 else int(p.argmax()+1)
        def m5(it):
            f=suite.extract_kmeans_and_features(it['pixels'],it['pixels'])
            m4=suite._eval_clusters_m3(f,it['target']);hg,et,_=suite.ml_models[it['target']]
            x=h.np.r_[f['feat_vec'],m4['soft_probs11'],m4['eff_sec']].reshape(1,-1)
            p=h.blend_m5(hg.predict_proba(x)[0],hg.classes_,et.predict_proba(x)[0],et.classes_,m4['soft_probs11'])
            return int(p[1:].argmax()+1)
        methods={
            'M1':lambda it:int(h.predict_m1_garment(h.srgb_to_hsv(it['pixels']))['pred']),
            'M2':m2,
            'M3':lambda it:int(suite._eval_clusters_m3(h.m4_extract_kmeans_minimal(it['pixels']),None)['pred']),
            'M4':lambda it:int(suite._eval_clusters_m3(h.m4_extract_kmeans_minimal(it['pixels']),it['target'])['pred']),
            'M5':m5,
            'prototype_rules_v2':lambda it:int(library.classify(h.extract_features(it['pixels']),target_part='upper' if it['target']=='UPPER' else 'lower').color_id),
            'T4_MLP_62_64_32_12_v1':lambda it:int(mlp.predict_pixels(it['pixels'],it['category'])['color_id'])}
        with h.np.load(repo/'outputs/color-methods-20261101/validation_predictions.npz',allow_pickle=False) as f:
            expected={key:f[key].tolist() for key in protocol['roster']}
        results={};populations={}
        with h.threadpool_limits(limits=protocol['threads']),warnings.catch_warnings():
            warnings.simplefilter('ignore',UserWarning)
            for group in protocol['populations']:
                guard();status(status='LOADING',population=group)
                items=(h.load_ccihp_614()[0] if group=='ccihp_614' else h.load_cctv600_regions(200)[0])
                assert len(items)==protocol['populations'][group]
                keys=set();pixel_hash=hashlib.sha256()
                for it in items:
                    key=(str(it['image_id']),it['person_id'],it['category'])
                    assert key not in keys;keys.add(key)
                    pixel_hash.update(json.dumps(key,separators=(',',':')).encode());pixel_hash.update(h.np.ascontiguousarray(it['pixels']).tobytes())
                populations[group]=dict(regions=len(items),ordered_population_pixels_sha256=pixel_hash.hexdigest())
                atomic(out/'POPULATIONS.json',populations)
                for method in protocol['execution_order']:
                    fn=methods[method];times=[];rounds=[];predictions=None
                    with (out/(group+'_'+method+'_CALLS.csv')).open('w') as stream:
                        writer=csv.writer(stream);writer.writerow(['phase','round','region_index','pixels','elapsed_ns','color_id'])
                        for rnd in range(4):
                            phase='WARMUP' if rnd==0 else 'MEASURED'
                            status(status=phase,population=group,method=method,round=rnd,completed_regions=0,total_regions=len(items))
                            per_round=[];preds=[];round_start=time.perf_counter()
                            for i,it in enumerate(items):
                                if i%50==0:guard();status(completed_regions=i)
                                t=time.perf_counter_ns();pred=fn(it);elapsed=time.perf_counter_ns()-t
                                assert isinstance(pred,int) and 1<=pred<=12 and elapsed>=0
                                if group=='ccihp_614':assert pred==int(expected[method][i]),'FROZEN_PREDICTION_MISMATCH:'+method
                                writer.writerow([phase,rnd,i,it['n_pixels'],elapsed,pred])
                                if rnd:per_round.append(elapsed/1e6)
                                preds.append(pred)
                            if predictions is None:predictions=preds
                            else:assert predictions==preds,'NONDETERMINISTIC_OUTPUT:'+method
                            stream.flush();os.fsync(stream.fileno())
                            if rnd:
                                times.extend(per_round);rounds.append(dict(round=rnd,mean_ms=float(h.np.mean(per_round)),wall_seconds=time.perf_counter()-round_start))
                    a=h.np.asarray(times)
                    results.setdefault(group,{})[method]=dict(regions=len(items),warmup_passes=1,measured_passes=3,measured_calls=len(times),mean_ms=float(a.mean()),p50_ms=float(h.np.percentile(a,50)),p95_ms=float(h.np.percentile(a,95)),p99_ms=float(h.np.percentile(a,99)),rounds=rounds,exact_frozen_parity=group=='ccihp_614',repeat_predictions_identical=True)
                    atomic(out/'CHECKPOINT.json',dict(completed=results))
        assert all(sha(repo/p)==value for p,value in hashes.items()),'SOURCE_CHANGED'
        assert not h.torch.cuda.is_initialized()
        for group in protocol['populations']:
            assert set(results[group])==set(protocol['roster'])
        summary=dict(status='COMPLETE',protocol_id=protocol['protocol_id'],manifest_sha256=sha(out/'MANIFEST.json'),populations=populations,results=results,elapsed_seconds=time.monotonic()-began,max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,load_average_end=os.getloadavg(),finished_utc=datetime.now(timezone.utc).isoformat(),new_parsing_calls=0,training_calls=0,website_modified=False)
        atomic(out/'TIMING_SUMMARY.json',summary)
        report=['# ผลจับเวลาเทคนิคสี 7 วิธี ภายใต้ protocol เดียวกัน','',
            'CPU2threads; batch1region; warmupครบชุด1รอบและวัด3รอบทุกวิธี รวมM5 ไม่มีpalette/YOLO/Parsing/อ่านไฟล์/API/DBในเวลา แต่รวมการเตรียมfeaturesที่แต่ละวิธีจำเป็นต้องใช้ ไม่แชร์featuresข้ามวิธี', '',
            '| วิธี | CCIHP614 Mean ms/บริเวณ | P95 ms | CCTV463 Mean ms/บริเวณ | P95 ms |','|---|---:|---:|---:|---:|']
        for method in protocol['roster']:
            a=results['ccihp_614'][method];b=results['cctv600_first200'][method]
            report.append(f"| {method} | {a['mean_ms']:.4f} | {a['p95_ms']:.4f} | {b['mean_ms']:.4f} | {b['p95_ms']:.4f} |")
        report+=['','หนึ่งบริเวณคือเสื้อผ้าส่วนบนหรือส่วนล่าง ไม่ใช่ทั้งภาพ/คน ค่าpercentilesใช้ทุกmeasured call ไม่ใช่percentilesของค่าเฉลี่ยรายบริเวณแบบรอบเก่า',
            'CCTVใช้200ภาพแรกของmanifest CCTV600 ไม่ใช่CCTV90 และไม่มีการประเมินaccuracyสีCCTVใหม่',
            'ตรวจCCIHPทุกwarmupและรอบวัดตรงfrozen predictions614ต่อวิธี ทุกวิธี/รอบใช้original RGBpixelsในmemoryชุดเดียวกันและเก็บorderedpixelhash ส่วนCCTVตรวจrepeat outputsตรงกัน',
            'เซิร์ฟเวอร์ใช้ร่วมกัน ไม่มีCPUreservation จึงอาจมีcontention มีorder effects ไม่อ้างstatistical significanceหรือguaranteedเว็บไซต์latency ไม่เปลี่ยนthreshold/weightsเพื่อช่วยคะแนน',
            'M3/M4ใช้minimal method path; M5ใช้full96D descriptorตามreference MLPใช้58D+category4D ด้านต่างนี้เป็นต้นทุนวิธีที่เปรียบเทียบ ไม่ใช่classifier-only timing',
            'ใช้ผลใหม่นี้เป็นtimingชุดหลักสำหรับเทียบ7วิธี ไม่ผสมค่าจากรอบเก่า การเลือกวิจัยMLP/การเลือกเว็บM4และactive rosterM1/M4/MLPคงเดิม',
            'MANIFEST.json และPOPULATIONS.jsonบันทึกprotocol/source/artifact/environment/inputbindings; *_CALLS.csvบันทึกทุกwarmup/measuredcallแยกกัน ไม่เขียนทับผลเก่า','']
        (out/'REPORT_TH.md').write_text('\n'.join(report))
        status(status='COMPLETE',finished_utc=summary['finished_utc'],elapsed_seconds=summary['elapsed_seconds'])
    except BaseException as error:
        (out/'ERROR.txt').write_text(traceback.format_exc())
        status(status='FAILED',error_type=type(error).__name__,error=str(error)[:500],finished_utc=datetime.now(timezone.utc).isoformat())
        raise

if __name__=='__main__':main()
