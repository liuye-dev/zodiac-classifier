"""Process-local VGG additions; the shared trainer and model factory stay unchanged."""
import csv
import json
from pathlib import Path
import time


def validate_additional_config(cfg, root, run_id=None):
    run_id = run_id or cfg.get('run_id') or Path(cfg['output_dir']).parent.name
    probabilities = {'vgg16-06': 0.3, 'vgg16-07': 0.4, 'vgg16-08': 0.5, 'vgg16-09': 0.4}
    if run_id not in probabilities:
        raise ValueError(f'Unsupported additional experiment: {run_id}')
    if 'run_id' in cfg and cfg['run_id'] != run_id:
        raise ValueError('Config run_id must match the requested experiment.')
    reference='vgg16-07' if run_id=='vgg16-09' else 'vgg16-03'
    baseline_path = Path(root) / f'outputs/{reference}/requested-config.json'
    if not baseline_path.is_file():
        baseline_path = Path(root) / f'configs/experiments/{reference}.json'
    baseline = json.loads(baseline_path.read_text(encoding='utf-8-sig'))
    expected = {k: v for k, v in baseline.items() if k not in ('run_id', 'output_dir')}
    expected.update(output_dir=f'outputs/{run_id}/training-output', dropout_probability=probabilities[run_id],
                    reference_run=reference)
    if run_id == 'vgg16-08':
        expected['batch_size'] = 8
    if run_id == 'vgg16-09':
        expected['input_profile']='alpha-white-v1'
    actual = {k: v for k, v in cfg.items() if k != 'run_id'}
    if actual != expected:
        raise ValueError(f'{run_id} must match {reference} with its planned batch size, output_dir, Dropout and input profile; reference_run must be {reference}.')


def apply_dropout(model, probability, nn):
    indices = [i for i, layer in enumerate(model.classifier) if isinstance(layer, nn.Dropout)]
    if indices != [2, 5]:
        raise ValueError(f'Unexpected VGG classifier Dropout positions: {indices}')
    before = str(model)
    parameter_count = sum(int(parameter.numel()) for parameter in model.parameters())
    for index in indices:
        model.classifier[index] = nn.Dropout(p=probability)
    if sum(int(parameter.numel()) for parameter in model.parameters()) != parameter_count:
        raise AssertionError('Dropout change unexpectedly changed parameter count.')
    actual = [float(model.classifier[i].p) for i in indices]
    if actual != [probability, probability]:
        raise AssertionError(f'Dropout probabilities not applied: {actual}')
    return dict(before_structure=before, dropout_indices=indices, applied_probabilities=actual,
                parameters_before=parameter_count, parameters_after=parameter_count,
                classifier_dimensions=[[model.classifier[i].weight.shape[0],
                                        model.classifier[i].weight.shape[1]] for i in (0, 3, 6)])


def run_with_recording(cfg, root):
    import paddle
    from paddle import nn
    import train
    import zodiac.engine as engine
    import zodiac.models as models
    from zodiac.common import save_json
    from vgg_preprocessing import use_input_profile,input_profile,profile_description

    validate_additional_config(cfg, root)
    output = Path(root) / cfg['output_dir']
    original_build, original_evaluate = models.build_model, engine.evaluate
    epoch_number = 0

    def build(name, pretrained=False):
        # Same original call preserves weight loading and random initialization order.
        model = original_build(name, pretrained)
        details = apply_dropout(model, cfg['dropout_probability'], nn)
        if details['parameters_after'] != 134309708:
            raise AssertionError('Unexpected VGG16 twelve-class parameter count.')
        if any(parameter.stop_gradient for parameter in model.parameters()):
            raise AssertionError('All parameters must remain trainable as in run 03.')
        details.update(reference_run=cfg['reference_run'],
                       initialization='Original shared ImageNet loader and original 12-class replacement, then parameter-free Dropout replacement.',
                       frozen_parameters=0, dropout_mode='Active in train mode; disabled in eval mode.',
                       classifier_pretrained='fc6/fc7 inherited from ImageNet; final 12-class layer initialized by original factory.')
        save_json(output / 'dropout-verification.json', details)
        if 'input_profile' in cfg:
            save_json(output/'input-preprocessing.json',profile_description(input_profile(cfg)))
        print('Verified two Dropout layers:', details['applied_probabilities'],
              'parameters:', details['parameters_after'], flush=True)
        return model

    def evaluate(model, loader):
        nonlocal epoch_number
        started = time.perf_counter()
        # Exactly one original validation pass per epoch, no extra evaluation or RNG use.
        report, truth, predictions = original_evaluate(model, loader)
        validation_seconds = time.perf_counter() - started
        epoch_number += 1
        save_json(output / 'validation-epochs' / f'epoch-{epoch_number:02}.json',
                  dict(epoch=epoch_number, validation_seconds=validation_seconds, **report))
        fields = ['epoch', 'accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'loss',
                  'num_samples', 'validation_seconds']
        with (output / 'validation-history.csv').open('a', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            if epoch_number == 1:
                writer.writeheader()
            writer.writerow(dict(epoch=epoch_number, validation_seconds=validation_seconds,
                                 **{k: report[k] for k in fields if k in report}))
        return report, truth, predictions

    models.build_model, engine.evaluate = build, evaluate
    try:
        with use_input_profile(cfg):
            train.main()
    finally:
        models.build_model, engine.evaluate = original_build, original_evaluate
