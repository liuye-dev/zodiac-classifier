import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from demo import results


class DemoTests(unittest.TestCase):
    def test_missing_runs_do_not_show_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            html = results({'resnet50': (Path(tmp), None)}, 'resnet50')
            self.assertIn('等待模型文件', html)
            self.assertNotIn('class="score"', html)

    @patch('demo.predict')
    def test_dual_mode_keeps_available_results(self, predict):
        runs = {'resnet50': ('resnet', None), 'vgg16': ('vgg', 'alpha-white-v1')}
        predict.side_effect = [ValueError('错误 <文件>'), [
            {'chinese': '猴', 'score': 0.6888}, {'chinese': '虎', 'score': 0.15},
            {'chinese': '蛇', 'score': 0.11}]]
        html = results(runs, 'both', 'image.png')
        self.assertIn('ResNet50 暂不可用', html)
        self.assertIn('&lt;文件&gt;', html)
        self.assertIn('VGG16', html)
        self.assertIn('68.88%', html)
        self.assertEqual(html.count('class="score"'), 3)
        predict.assert_called_with('vgg', 'image.png', profile='alpha-white-v1',
                                   expected_model='vgg16')
