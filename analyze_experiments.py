"""Compare completed studies, select by CV, and quantify held-out paired gains."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np

from wine_training import CLASS_NAMES, load_reviews, rating_band, write_json
from wine_experiments import SCORES, StudyPreparation


def macro_f1_from_counts(counts):
    counts = np.asarray(counts).reshape(-1, 3, 3)
    denominator = counts.sum(axis=1) + counts.sum(axis=2)
    numerator = 2 * np.diagonal(counts, axis1=1, axis2=2)
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float), where=denominator > 0).mean(axis=1)


def paired_intervals(rows, result, baseline, task, seed=42, repetitions=2000):
    groups = sorted({row['group'] for row in rows})
    positions = {group: i for i, group in enumerate(groups)}
    if task == 'classification':
        candidate_counts = np.zeros((len(groups), 9))
        baseline_counts = candidate_counts.copy()
        for row in rows:
            idx, y = positions[row['group']], rating_band(row['review_rating'])
            candidate_counts[idx, 3*y + int(row['predictions'][result])] += 1
            baseline_counts[idx, 3*y + int(row['predictions'][baseline])] += 1
    else:
        candidate_counts = np.zeros((len(groups), 6))
        baseline_counts = candidate_counts.copy()
        for row in rows:
            idx, y = positions[row['group']], rating_band(row['review_rating'])
            for counts, name in ((candidate_counts,result),(baseline_counts,baseline)):
                counts[idx, y] += abs(row['review_rating'] - row['predictions'][name])
                counts[idx, 3+y] += 1
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(len(groups), np.full(len(groups),1/len(groups)), size=repetitions)
    candidate, reference = draws @ candidate_counts, draws @ baseline_counts
    if task == 'classification':
        gain = macro_f1_from_counts(candidate) - macro_f1_from_counts(reference)
        return {'metric': 'macro_f1', 'gain_direction': 'candidate minus baseline',
                '95_percent_interval': np.quantile(gain,[0.025,0.975]).tolist(),
                'bootstrap_repetitions':repetitions,'independent_test_groups':len(groups)}
    candidate_mae = candidate[:,:3].sum(axis=1)/candidate[:,3:].sum(axis=1)
    baseline_mae = reference[:,:3].sum(axis=1)/reference[:,3:].sum(axis=1)
    candidate_macro = (candidate[:,:3]/np.maximum(candidate[:,3:],1)).mean(axis=1)
    baseline_macro = (reference[:,:3]/np.maximum(reference[:,3:],1)).mean(axis=1)
    return {'gain_direction':'baseline error minus candidate error',
            'mae_gain_95_percent_interval':np.quantile(baseline_mae-candidate_mae,[0.025,0.975]).tolist(),
            'macro_band_mae_gain_95_percent_interval':np.quantile(baseline_macro-candidate_macro,[0.025,0.975]).tolist(),
            'bootstrap_repetitions':repetitions,'independent_test_groups':len(groups)}


def analyze(study_dirs, output_dir):
    studies = [(Path(d),json.loads((Path(d)/'report.json').read_text())) for d in study_dirs]
    hashes = {r['input_sha256'] for _,r in studies}
    if len(hashes)!=1:
        raise ValueError('Studies must use the same dataset')
    if hashlib.sha256(Path(studies[0][1]['input_file']).read_bytes()).hexdigest()!=next(iter(hashes)):
        raise ValueError('The dataset changed after the studies were run')
    manifests = [(d/'cv_assignments.jsonl').read_bytes() for d,_ in studies]
    if any(m!=manifests[0] for m in manifests):
        raise ValueError('Studies must use identical development folds and held-out groups')
    output_dir.mkdir(parents=True,exist_ok=True)
    all_results = [(d,r,c) for d,r in studies for c in r['cv_results']]
    classifiers=[item for item in all_results if item[2]['specification']['task']=='classification']
    regressors=[item for item in all_results if item[2]['specification']['task']=='regression']
    unique_regressors={item[2]['specification']['name']:item for item in regressors}
    frontier=[]
    for name,(directory,report,result) in unique_regressors.items():
        mae,macro=result['cv_mean']['mae'],result['cv_mean']['macro_band_mae']
        dominated=any(other['cv_mean']['mae']<=mae and other['cv_mean']['macro_band_mae']<=macro
                      and (other['cv_mean']['mae']<mae or other['cv_mean']['macro_band_mae']<macro)
                      for _,_,other in unique_regressors.values())
        if not dominated:
            frontier.append({'candidate':name,'study':str(directory),'cv_mae':mae,'cv_macro_band_mae':macro,
                'cv_low_mae':float(np.mean([fold['scores']['by_rating_band']['low']['mae'] for fold in result['folds']]))})
    frontier.sort(key=lambda r:r['cv_mae'])
    choices={
        'classification':max(classifiers,key=lambda i:i[2]['cv_mean']['macro_f1']),
        'regression':min(regressors,key=lambda i:i[2]['cv_mean']['mae']),
        'balanced_regression':min(regressors,key=lambda i:i[2]['cv_mean']['macro_band_mae']),
    }
    test_rows={str(d):list(map(json.loads,(d/'test_predictions.jsonl').read_text().splitlines())) for d,_ in studies}
    selections={}
    for goal,(directory,report,result) in choices.items():
        name=result['specification']['name']
        expected_role={'classification':'best_classification','regression':'best_regression','balanced_regression':'best_balanced_regression'}[goal]
        role=expected_role if report['selections'][expected_role]==name else next(k for k,v in report['selections'].items() if v==name)
        task=result['specification']['task']
        baseline='baseline_classification' if task=='classification' else 'baseline_regression'
        selections[goal]={
            'candidate':name,'study':str(directory),'artifact':str(directory/'models'/f'{role}.joblib'),
            'cv_mean':result['cv_mean'],'cv_std':result['cv_std'],
            'test_scores':report['test_results'][role]['scores'],
            'baseline_test_scores':report['test_results'][baseline]['scores'],
            'paired_group_bootstrap':paired_intervals(test_rows[str(directory)],role,baseline,task),
        }
    reviews=load_reviews(Path(studies[0][1]['input_file']))
    preparation=StudyPreparation(enabled=True)
    audit={
        'rows':len(reviews),
        'rating_band_counts':{name:sum(rating_band(r.rating)==k for r in reviews) for k,name in enumerate(CLASS_NAMES)},
        'explicit_score_expression_reviews':sum(bool(SCORES.search(r.text)) for r in reviews),
        'prepared_text_changed_reviews':sum(preparation.transform([r.text])[0]!=r.text for r in reviews),
        'source_policy':'Source records and target ratings are preserved; transformations are inside feature pipelines only.',
    }
    summary={
        'input_sha256':next(iter(hashes)), 'studies':[str(d) for d,_ in studies],
        'distinct_configurations':len({c['specification']['name'] for _,_,c in all_results}),
        'development_rows':studies[0][1]['development_rows'],'test_rows':studies[0][1]['held_out_rows'],
        'selection_policy':'Select across both studies by mean grouped-CV objective only; held-out metrics do not select candidates.',
        'selections':selections,
        'data_audit':audit,
        'regression_pareto_frontier':frontier,
        'frontier_policy':'Non-dominated development-CV tradeoffs between overall MAE and macro rating-band MAE. Unselected configurations have no held-out scores.',
    }
    write_json(output_dir/'summary.json',summary)
    # Development-only mistakes support future error analysis without mining test examples.
    source_lookup={r.source_line:r for r in reviews}
    errors={}
    for goal,(directory,report,result) in choices.items():
        name=result['specification']['name']; buckets={k:[] for k in CLASS_NAMES}
        with (directory/'oof_predictions.jsonl').open() as source:
            for line in source:
                row=json.loads(line); original=source_lookup[row['source_line']]
                value=row['predictions'][name]; label=rating_band(original.rating)
                if goal=='classification' and int(value)==label: continue
                buckets[CLASS_NAMES[label]].append({'source_line':original.source_line,'wine_id':original.wine_id,
                    'review_rating':original.rating,'prediction':value,'review_text':original.text[:500],
                    'error':abs(label-value) if goal=='classification' else abs(original.rating-value)})
        errors[goal]={k:sorted(v,key=lambda r:r['error'],reverse=True)[:10] for k,v in buckets.items()}
    write_json(output_dir/'development_errors.json',errors)
    insights={}
    for goal,selection in selections.items():
        artifact=joblib.load(selection['artifact']); pipeline=artifact['pipeline']
        features=pipeline.named_steps['features']; estimator=pipeline.named_steps['estimator']
        if not hasattr(features,'named_steps') or not hasattr(estimator,'model_') or not hasattr(estimator.model_,'coef_'):
            insights[goal]={'note':'Latent semantic features or non-linear coefficients; use development error examples for inspection.'}
            continue
        names=features.named_steps['vectorize'].get_feature_names_out()
        coefficients=np.atleast_2d(estimator.model_.coef_)
        labels=CLASS_NAMES if goal=='classification' else ('rating',)
        insights[goal]={label:{
            'positive':[{'feature':str(names[i]),'coefficient':float(weights[i])} for i in np.argsort(weights)[-15:][::-1]],
            'negative':[{'feature':str(names[i]),'coefficient':float(weights[i])} for i in np.argsort(weights)[:15]],
        } for label,weights in zip(labels,coefficients)}
    write_json(output_dir/'feature_insights.json',insights)
    with (output_dir/'comparison.csv').open('w',newline='') as target:
        fields=['study','role','candidate','task','test_macro_f1','test_mae','test_macro_band_mae','test_low_mae']
        writer=csv.DictWriter(target,fieldnames=fields);writer.writeheader()
        for directory,report in studies:
            for role,result in report['test_results'].items():
                scores=result['scores']
                writer.writerow({'study':str(directory),'role':role,'candidate':result['candidate'],'task':result['task'],
                    'test_macro_f1':scores.get('macro_f1'),'test_mae':scores.get('mae'),
                    'test_macro_band_mae':scores.get('macro_band_mae'),
                    'test_low_mae':scores.get('by_rating_band',{}).get('low',{}).get('mae')})
    print(f"Compared {summary['distinct_configurations']} configurations; outputs: {output_dir}")
    for goal,selection in selections.items():
        print(f"{goal}: {selection['candidate']} ({selection['artifact']})")
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--studies',nargs='+',type=Path,default=[Path('results/experiments'),Path('results/semantic'),Path('results/robust')])
    parser.add_argument('--output-dir',type=Path,default=Path('results/comparison'))
    args=parser.parse_args()
    analyze(args.studies,args.output_dir)
