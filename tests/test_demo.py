import tempfile
import unittest
from io import BytesIO
from unittest.mock import patch

from PIL import Image

from demo import classify
from predict import DEFAULT_RUNS, predict_both


class DemoTests(unittest.TestCase):
    def test_missing_models_return_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = predict_both('image.png', {name: (tmp, None) for name in DEFAULT_RUNS})
        for name in DEFAULT_RUNS:
            self.assertIn('config.json', result[name]['error'])
            self.assertNotIn('candidates', result[name])

    @patch('predict.predict')
    def test_model_failure_keeps_other_result_even_for_low_scores(self, predict):
        scores = [{'chinese': '猴', 'score': 0.11}, {'chinese': '虎', 'score': 0.10},
                  {'chinese': '蛇', 'score': 0.09}]
        predict.side_effect = [ValueError('错误 <文件>'), scores]
        data = BytesIO()
        Image.new('RGBA', (32, 32), (255, 0, 0, 0)).save(data, format='PNG')
        result = classify(data.getvalue(), DEFAULT_RUNS)
        self.assertEqual(result['resnet50']['error'], '错误 <文件>')
        self.assertEqual(result['vgg16']['candidates'], scores)
        self.assertEqual(predict.call_count, 2)
        for call, name in zip(predict.call_args_list, DEFAULT_RUNS):
            self.assertEqual(call.args, (DEFAULT_RUNS[name][0], data.getvalue()))
            self.assertEqual(call.kwargs['expected_model'], name)

    @patch('demo.predict_both')
    def test_bad_upload_does_not_call_models(self, predict):
        self.assertIn('error', classify(b'bad image', DEFAULT_RUNS))
        predict.assert_not_called()
