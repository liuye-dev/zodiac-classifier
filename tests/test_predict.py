import tempfile
import unittest
from pathlib import Path

from PIL import Image

from predict import check_run, predict, read_image
from zodiac.common import LABELS, ROOT, project_path, read_config, save_json


class PredictionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name)
        self.config = self.run / 'config.json'
        self.weights = self.run / 'best.pdparams'
        self.cfg = read_config('configs/resnet50-baseline.json')

    def test_paths_and_config(self):
        self.assertEqual(project_path('outputs'), ROOT / 'outputs')
        save_json(self.config, self.cfg)
        self.assertEqual(read_config(self.config), self.cfg)
        for key, value in [('model', 'resnet18'), ('image_size', 256), ('epochs', False),
                           ('num_workers', -1), ('learning_rate', '0.1'), ('batch_size', 1.5)]:
            with self.subTest(key=key):
                save_json(self.config, {**self.cfg, key: value})
                with self.assertRaises(ValueError):
                    read_config(self.config)

    def test_bad_json(self):
        for text in ['{', '[]', '{}']:
            self.config.write_text(text)
            with self.assertRaises(ValueError):
                read_config(self.config)

    def test_missing_and_mismatched_files(self):
        with self.assertRaisesRegex(FileNotFoundError, 'config.json'):
            check_run(self.run)
        save_json(self.config, self.cfg)
        with self.assertRaisesRegex(FileNotFoundError, 'best.pdparams'):
            check_run(self.run)
        self.weights.touch()
        with self.assertRaises(FileNotFoundError):
            check_run(self.run)
        with self.assertRaisesRegex(ValueError, 'vgg16'):
            check_run(self.run, 'vgg16')
        with self.assertRaisesRegex(ValueError, '预处理'):
            check_run(self.run, profile='alpha-white-v1')
        save_json(self.run / 'labels.json', LABELS[::-1])
        with self.assertRaisesRegex(ValueError, '类别顺序'):
            check_run(self.run)

    def test_vgg07_profile_follows_config_not_path(self):
        cfg = read_config('configs/vgg16-baseline.json')
        self.weights.write_bytes(b'placeholder')
        save_json(self.config, cfg)
        self.assertEqual(check_run(self.run)[2], 'legacy-rgb-v1')
        save_json(self.config, dict(cfg, run_id='vgg16-07'))
        self.assertEqual(check_run(self.run)[2], 'alpha-white-v1')
        self.assertEqual(check_run(self.run, profile='legacy-rgb-v1')[2], 'legacy-rgb-v1')

    def test_transparency(self):
        path = self.run / '透明 图片.png'
        Image.new('RGBA', (5, 5), (0, 0, 0, 0)).save(path)
        self.assertEqual(read_image(path, 'legacy-rgb-v1').getpixel((0, 0)), (0, 0, 0))
        self.assertEqual(read_image(path, 'alpha-white-v1').getpixel((0, 0)), (255, 255, 255))

    def test_image_and_weight_errors(self):
        save_json(self.config, self.cfg)
        self.weights.write_bytes(b'broken')
        image = self.run / 'example.png'
        with self.assertRaisesRegex(FileNotFoundError, '图片'):
            predict(self.run, image)
        image.write_bytes(b'broken')
        with self.assertRaisesRegex(ValueError, '无法读取图片'):
            predict(self.run, image)
        Image.new('RGB', (32, 32)).save(image)
        with self.assertRaisesRegex(ValueError, '权重'):
            predict(self.run, image)
