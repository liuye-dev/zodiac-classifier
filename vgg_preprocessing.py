"""Versioned VGG image loading. Shared data.py and historical profiles stay intact."""
from contextlib import contextmanager
from functools import partial

from PIL import Image,ImageOps

LEGACY='legacy-rgb-v1'
ALPHA_WHITE='alpha-white-v1'
PROFILES=(LEGACY,ALPHA_WHITE)


def input_profile(cfg):
    profile=cfg.get('input_profile',LEGACY)
    if profile not in PROFILES:
        raise ValueError(f'Unknown VGG input profile: {profile!r}')
    return profile


def profile_description(profile):
    input_profile({'input_profile':profile})
    return dict(profile=profile,exif_orientation='Apply before RGB conversion.',
        alpha_handling=('Composite over opaque white before RGB conversion.' if profile==ALPHA_WHITE
                        else 'Historical direct RGB conversion; alpha is discarded.'),
        alpha_background_rgb=[255,255,255] if profile==ALPHA_WHITE else None,
        scope='Image decoding only; original resize/crop, augmentation and ImageNet normalization are unchanged.')


def load_rgb(path,*,profile):
    input_profile({'input_profile':profile})
    with Image.open(path) as source:
        image=ImageOps.exif_transpose(source)
        if profile==ALPHA_WHITE and ('A' in image.getbands() or 'transparency' in image.info):
            rgba=image.convert('RGBA')
            background=Image.new('RGBA',rgba.size,(255,255,255,255))
            return Image.alpha_composite(background,rgba).convert('RGB')
        return image.convert('RGB')


@contextmanager
def use_input_profile(cfg):
    """Patch decoding only inside this process and restore on every exit path."""
    profile=input_profile(cfg)
    if cfg.get('model','vgg16')!='vgg16':
        raise ValueError('The VGG input wrapper is restricted to vgg16.')
    if profile!=LEGACY and cfg.get('num_workers',0)!=0:
        raise ValueError('The process-local VGG loader requires num_workers=0 on Windows.')
    import zodiac.data as data_module
    original=data_module.load_rgb
    data_module.load_rgb=partial(load_rgb,profile=profile)
    try:
        yield profile_description(profile)
    finally:
        data_module.load_rgb=original


def profile_for_saved_run(directory,cfg):
    """New runs carry a manifest; old configs without a profile replay as legacy."""
    import json
    from pathlib import Path
    profile=input_profile(cfg)
    path=Path(directory)/'input-preprocessing.json'
    if path.exists():
        recorded=json.loads(path.read_text(encoding='utf-8'))
        if recorded.get('profile')!=profile:
            raise ValueError('Saved preprocessing manifest disagrees with config.json.')
    elif profile!=LEGACY:
        raise FileNotFoundError('Corrected VGG runs must include input-preprocessing.json with their weights.')
    return profile
