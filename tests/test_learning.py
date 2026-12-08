"""CPU integration: real tiny Qwen, gradients, adapter round-trip and a paired experiment."""
import contextlib
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from testguided.common import ROOT, config, init_run, read, write
from testguided.corpus import build
from testguided.judge import score
from testguided.worker import predict

HAS_ML = all(importlib.util.find_spec(k) for k in ("torch", "transformers", "tokenizers", "safetensors"))


@unittest.skipUnless(HAS_ML, "install requirements.txt for model integration tests")
class LearningTest(unittest.TestCase):
    def setUp(self):
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.run = root / "run"
        self.device = torch.device("cpu")
        self.original_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, self.original_threads)
        vocab = {w:i for i,w in enumerate("<pad> <eos> <unk> def solve return x for in if else int len list max min + - 1 2".split())}
        backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
        backend.pre_tokenizer = Whitespace()
        tok = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")
        tok.chat_template = "{% for m in messages %}{{ m['role'] }} {{ m['content'] }} {% endfor %}{% if add_generation_prompt %}assistant {% endif %}"
        modelpath = root/"tiny"
        tok.save_pretrained(modelpath)
        torch.manual_seed(7)
        model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(vocab), hidden_size=16, intermediate_size=32,
                    num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                    max_position_embeddings=1024, eos_token_id=1, pad_token_id=0, bos_token_id=1))
        model.save_pretrained(modelpath)
        self.c = dict(config(ROOT/"configs/experiment.json"), model=str(modelpath), variants=1,
                      private_cases=4, attempts=1, epochs=1, global_batch=2, max_new_tokens=2, rank=2, alpha=4)
        build(self.run, self.c, init_run(self.run, self.c))

    def test_real_generate_gradients_and_adapter_roundtrip(self):
        import torch
        from testguided.model import attach, base_model, generate, load_adapter, save_adapter, tokenizer
        tok = tokenizer(self.c)
        model = base_model(self.c, self.device).eval()
        task = read(self.run/"data/train.json")[0]
        _, n, prompt = generate(model, tok, task, self.c, self.device, sample=False)
        self.assertGreater(prompt, 0)
        self.assertIn(n, (1,2))
        x = torch.tensor([[2,3,4,5,6]])
        with torch.no_grad():
            initial = model(x).logits.clone()
        attach(model, self.c)
        torch.testing.assert_close(model(x).logits, initial)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.02)
        model(x, labels=x).loss.backward()
        self.assertTrue(all(p.grad is None for n,p in model.named_parameters() if "lora_" not in n))
        opt.step()
        logits = model(x).logits
        self.assertGreater((logits-initial).abs().max().item(), 0)
        dest = self.run/"adapter"
        save_adapter(model, dest, self.c)
        other = load_adapter(base_model(self.c, self.device), dest, self.c).eval()
        torch.testing.assert_close(logits, other(x).logits)

    def test_pipeline_with_known_candidate_fixtures(self):
        from testguided import experiment, report, training
        # Generation is replaced only in this plumbing test. Execute only known source constants.
        refs = read(self.run/"data/train-references.json")
        fixture = "def solve(x):\n    return 0"
        codes = {code: code for code in refs.values()}
        for key, source in refs.items():
            if key.startswith("clip_values"):
                buggy = source.replace("    return", "    if not x:\n        return [0]\n    return", 1)
                codes[buggy] = buggy
                refs[key] = buggy
        codes[fixture] = fixture
        def fake_generation(model, tok, task, c, device, sample):
            code = refs[task["id"]] if sample else fixture
            return code, 8, 10
        def fixture_judge(image, code, groups):
            trusted = codes[code]
            return [score(cases, predict(trusted, [e["x"] for e in cases])) for cases in groups]
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch("testguided.model.generate", side_effect=fake_generation))
            stack.enter_context(patch("testguided.experiment.bind_image", return_value="fixture"))
            stack.enter_context(patch("testguided.experiment.judge_sets", side_effect=fixture_judge))
            stack.enter_context(patch("testguided.model.device_for", return_value=self.device))
            stack.enter_context(patch("testguided.training.device_for", return_value=self.device))
            experiment.sample(self.run, self.c)
            experiment.prepare(self.run, self.c)
            pairs = (self.run/"pairs.json").read_bytes()
            self.assertGreater(experiment.audit(self.run, self.c)["false_positives"], 0)
            self.assertEqual(pairs, (self.run/"pairs.json").read_bytes())
            for arm in ("reference", "filtered"):
                training.train(self.run, self.c, arm)
            for arm in ("base", "reference", "filtered"):
                experiment.evaluate(self.run, self.c, arm, 1)
            write(self.run/"timings.json", [{"stage":"sample","seconds":3600,"gpus":1}])
            report.render(self.run, self.c, rate=2)
            report_text = (self.run/"report.md").read_text()
            self.assertIn("1.0000 GPU·h", report_text)
            self.assertIn("clip_values-01", report_text)
            for arm in ("reference","filtered"):
                self.assertTrue((self.run/f"training/{arm}-1/MODEL_CARD.md").exists())

    @unittest.skipUnless(os.environ.get("TESTGUIDED_DDP") == "1", "two local Gloo workers require loopback sockets")
    def test_two_cpu_workers_match_single_worker_update(self):
        import subprocess
        import sys
        import torch
        from safetensors.torch import load_file
        from testguided import training
        pairs = [
            {"id": "a", "prompt": [2, 3], "reference": [4, 5, 1], "filtered": [5, 1], "labels": 2},
            {"id": "b", "prompt": [3, 4, 5], "reference": [4, 3, 5, 1], "filtered": [4, 5, 3, 1], "labels": 4},
        ]
        write(self.run/"pairs.json", {"pairs":pairs, "excluded":{}})
        path = self.run/"fixture-config.json"
        write(path, self.c)
        with patch("testguided.training.device_for", return_value=self.device):
            one = training.train(self.run, self.c, "reference")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", HF_HUB_OFFLINE="1")
        subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
                        "--module", "testguided", "--run", str(self.run), "--config", str(path),
                        "train", "--arm", "reference"], check=True, env=env, timeout=180)
        two = read(self.run/"training/reference-2/metrics.json")
        for k in ("global_batch", "supervised_tokens", "dense_positions", "steps", "schedule_hash"):
            self.assertEqual(one[k], two[k])
        self.assertEqual(len(two["devices"]), 2)
        single = load_file(str(self.run/"training/reference-1/adapter.safetensors"))
        distributed = load_file(str(self.run/"training/reference-2/adapter.safetensors"))
        for name, weights in single.items():
            torch.testing.assert_close(weights, distributed[name], rtol=1e-4, atol=1e-6)
