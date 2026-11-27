"""Regression tests for the InternLM embedding hook and prefill activation capture."""
import unittest
from unittest.mock import patch
import torch
from counting_vlm_backend import resolve_embedding_module, run_internvl_chat_with_all_activations


class Backbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.tok_embeddings = torch.nn.Embedding(10, 4)
        self.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)])

    def get_input_embeddings(self):
        return self.tok_embeddings


class ToyVLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = Backbone()


class InternVLHooksTest(unittest.TestCase):
    def test_internlm_embedding_accessor(self):
        model = ToyVLM()
        self.assertIs(resolve_embedding_module(model), model.language_model.tok_embeddings)

    def test_prefill_last_token_survives_cached_decode(self):
        model = ToyVLM()
        expected = []
        def chat(**kwargs):
            hidden = model.language_model.tok_embeddings(torch.tensor([[1, 2, 3]]))
            expected.append(hidden[:, -1].detach().clone())
            for layer in model.language_model.layers:
                hidden = layer(hidden)
                expected.append(hidden[:, -1].detach().clone())
            # A cached decode step must not overwrite the prompt activations.
            hidden = model.language_model.tok_embeddings(torch.tensor([[4]]))
            for layer in model.language_model.layers: hidden = layer(hidden)
            return '{3}'
        with patch('counting_vlm_backend.run_internvl_chat', side_effect=chat):
            response, captured = run_internvl_chat_with_all_activations(model, None, '', '')
        self.assertEqual(response, '{3}')
        self.assertEqual(len(captured), 3)
        for actual, wanted in zip(captured, expected):
            torch.testing.assert_close(actual.reshape(1, 4), wanted)
        for module in model.modules(): self.assertFalse(module._forward_hooks)

    def test_hooks_removed_when_generation_fails(self):
        model = ToyVLM()
        with patch('counting_vlm_backend.run_internvl_chat', side_effect=RuntimeError('generation failed')):
            with self.assertRaisesRegex(RuntimeError, 'generation failed'):
                run_internvl_chat_with_all_activations(model, None, '', '')
        for module in model.modules(): self.assertFalse(module._forward_hooks)


if __name__ == '__main__':
    unittest.main()
