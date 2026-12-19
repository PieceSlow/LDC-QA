"""检查专用分数复用必须核对完整输入，不改变真实模型输出。"""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from ldcqa.check_compression import reuse_diagnostic_logits


class DiagnosticReuseTests(unittest.TestCase):
    def test_identical_inputs_reuse_original_output_but_changed_mask_does_not(self):
        import torch
        first, second = object(), object()
        original = Mock(side_effect=[first, second])
        model = SimpleNamespace(training=False, forward=original)
        ids = torch.tensor([[1, 2]])
        mask = torch.tensor([[True, True]])
        with reuse_diagnostic_logits(model) as (stats, cache):
            self.assertIs(model.forward(input_ids=ids, attention_mask=mask), first)
            self.assertIs(model.forward(input_ids=ids.clone(), attention_mask=mask.clone()), first)
            self.assertIs(model.forward(input_ids=ids, attention_mask=~mask), second)
            self.assertEqual(stats, {'real_forward_calls': 2, 'reused_forward_calls': 1})
            self.assertEqual(len(cache), 2)
        self.assertIs(model.forward, original)

    def test_training_mode_is_rejected_and_exception_restores_forward(self):
        model = SimpleNamespace(training=True, forward=Mock())
        with self.assertRaisesRegex(ValueError, 'evaluation mode'):
            with reuse_diagnostic_logits(model):
                pass
        model.training = False
        original = model.forward
        with self.assertRaisesRegex(RuntimeError, 'test error'):
            with reuse_diagnostic_logits(model):
                raise RuntimeError('test error')
        self.assertIs(model.forward, original)


if __name__ == '__main__':
    unittest.main()
