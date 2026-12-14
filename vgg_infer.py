"""VGG inference that replays the input profile saved with each experiment."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from zodiac.common import CHINESE,LABELS,project_path,read_config,save_json
from vgg_preprocessing import (PROFILES,input_profile,load_rgb,profile_description,
                               profile_for_saved_run,use_input_profile)


def run_settings(directory,override=None):
    cfg=read_config(Path(directory)/'config.json')
    if cfg['model']!='vgg16':
        raise ValueError('This entry point supports only VGG16.')
    training_profile=profile_for_saved_run(directory,cfg)
    active=dict(cfg)
    if override is not None:
        active['input_profile']=override
    profile=input_profile(active)
    return active,dict(training_input_profile=training_profile,input_profile=profile,
        preprocessing_diagnostic=(profile!=training_profile),preprocessing=profile_description(profile))


def prediction_tensor(path,cfg):
    from zodiac.data import build_transform
    image=load_rgb(path,profile=input_profile(cfg))
    return build_transform(False,cfg['image_size'])(image)


def load_model(directory,cfg):
    import paddle
    from paddle import nn
    from zodiac.models import build_model
    from vgg_additional import apply_dropout
    checkpoint=Path(directory)/'best.pdparams'
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint}')
    model=build_model('vgg16',pretrained=False)
    apply_dropout(model,cfg.get('dropout_probability',0.5),nn)
    missing,unexpected=model.set_state_dict(paddle.load(str(checkpoint)))
    if missing or unexpected:
        raise ValueError(f'Checkpoint keys do not match the model: {missing}, {unexpected}')
    model.eval()
    return model


def checkpoint_digest(directory):
    result=hashlib.sha256()
    with (Path(directory)/'best.pdparams').open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024**2),b''):
            result.update(chunk)
    return result.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    predict=sub.add_parser('predict')
    evaluate=sub.add_parser('evaluate')
    for item in (predict,evaluate):
        item.add_argument('--run-dir',required=True,help='The training-output directory containing config.json and best.pdparams.')
        item.add_argument('--device',default='cpu')
        item.add_argument('--input-profile',choices=PROFILES,
                          help='Explicit diagnostic override; otherwise replay the saved training profile.')
    predict.add_argument('--image',required=True)
    evaluate.add_argument('--split',choices=['valid','test'],default='valid')
    evaluate.add_argument('--output-dir',required=True,help='A new, non-existing output directory.')
    args=parser.parse_args()
    directory=project_path(args.run_dir)
    cfg,metadata=run_settings(directory,args.input_profile)
    import paddle
    paddle.set_device(args.device)
    if args.action=='predict':
        model=load_model(directory,cfg)
        tensor=prediction_tensor(project_path(args.image),cfg).unsqueeze(0)
        with paddle.no_grad():
            scores=paddle.nn.functional.softmax(model(tensor),axis=1).numpy()[0]
        candidates=sorted(range(12),key=lambda index:float(scores[index]),reverse=True)[:3]
        result=dict(**metadata,candidates=[dict(label=LABELS[i],chinese=CHINESE[i],score=float(scores[i])) for i in candidates])
        print(json.dumps(result,ensure_ascii=False,indent=2))
        return
    from zodiac.data import ZodiacDataset
    from zodiac.engine import evaluate as evaluate_model
    from zodiac.metrics import save_metrics
    destination=project_path(args.output_dir)
    if destination.exists():
        raise FileExistsError('Choose a new evaluation output directory; historical artifacts are never overwritten.')
    destination.mkdir(parents=True,exist_ok=False)
    with use_input_profile(cfg):
        dataset=ZodiacDataset(project_path(cfg['data_dir']),args.split,cfg['image_size'])
        loader=paddle.io.DataLoader(dataset,batch_size=cfg['batch_size'],num_workers=cfg['num_workers'])
        model=load_model(directory,cfg)
        report,truth,predicted=evaluate_model(model,loader)
    save_metrics(destination,report)
    metadata.update(split=args.split,checkpoint_sha256=checkpoint_digest(directory),training_performed=False)
    save_json(destination/'input-preprocessing.json',metadata)
    with (destination/'predictions.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.writer(stream)
        writer.writerow(['image','true_label','predicted_label'])
        writer.writerows((str(sample[0]),LABELS[t],LABELS[p]) for sample,t,p in zip(dataset.samples,truth,predicted))
    print(json.dumps(dict(**metadata,accuracy=report['accuracy'],macro_f1=report['macro_f1'],output_dir=str(destination)),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
