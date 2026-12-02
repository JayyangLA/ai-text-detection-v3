"""Local native backends. ML imports occur only during explicit model loading."""
from __future__ import annotations
import gc
import importlib.util
import math
import os
import sys
from pathlib import Path
from project import ROOT, inspect_asset, read_json, resolve_path


def softmax_probability(logits, index):
    peak = max(logits)
    weights = [math.exp(value - peak) for value in logits]
    return weights[index] / sum(weights)


def superannotate_category(probability):
    return ('generated' if probability > .9 else 'probably_generated' if probability > .7 else
            'uncertain' if probability > .3 else 'probably_human' if probability > .1 else 'human')


def split_super(text, tokenizer, sentence_splitter=None):
    """Retain upstream v1.1.0 chunk arithmetic, including its boundary behavior."""
    if len(tokenizer.encode(text)) < 512:
        return [text]
    if sentence_splitter is None:
        from nltk.tokenize import sent_tokenize
        sentence_splitter = sent_tokenize
    chunks, current, count = [], '', 0
    for sentence in sentence_splitter(text):
        size = len(tokenizer.encode(sentence))
        if count + size > 512:
            chunks.append(current.strip())
            current, count = sentence, size
        else:
            count += size
            current += ' ' + sentence
    chunks.append(current.strip())
    return chunks


def runtime(config):
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    dependency = resolve_path(config['detection']['dependency_path'])
    if dependency.is_dir() and str(dependency) not in sys.path:
        sys.path.insert(0, str(dependency))
    import torch
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch


def asset_path(config, key):
    report = inspect_asset(config, key, full_hash=True)
    if report['missing']:
        raise FileNotFoundError(f'Missing local model files for {key}: {report["missing"]}')
    return Path(report['path'])


def load_view_tokenizer(config):
    runtime(config)
    from transformers import AutoTokenizer
    path = asset_path(config, config['detection']['tokenizer_asset'])
    return AutoTokenizer.from_pretrained(path, local_files_only=True)


class NativeBackend:
    def __init__(self, spec, config):
        self.spec, self.config = spec, config
        self.torch = runtime(config)
        self.device = config['detection']['device']
        self.path = asset_path(config, spec['model_asset'])
        self.load()
        self.model.float().eval().to(self.device)

    def close(self):
        del self.model
        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()

    def batch(self, text, **kwargs):
        full = self.tokenizer.encode(text, add_special_tokens=True)
        encoded = self.tokenizer(text, return_tensors='pt', truncation=True,
                                 max_length=self.spec['max_input_tokens'], **kwargs).to(self.device)
        return encoded, {'tokens_before_truncation': len(full), 'model_tokens': int(encoded.input_ids.shape[-1]),
                         'truncated': len(full) > self.spec['max_input_tokens']}


class FastCurvature(NativeBackend):
    def load(self):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.tokenizer = AutoTokenizer.from_pretrained(self.path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(self.path, local_files_only=True, torch_dtype=self.torch.float32)

    def score(self, text):
        torch = self.torch
        # Same-model analytic Fast-DetectGPT statistic and float64 reduction as B2.1.
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        observed = ids[:self.spec['max_input_tokens']]
        if len(observed) < 2:
            raise ValueError('Fast curvature requires at least two tokens')
        x = torch.tensor([observed], device=self.device)
        with torch.inference_mode():
            lp = torch.log_softmax(self.model(input_ids=x, use_cache=False).logits[:, :-1].float(), dim=-1)
            probability = lp.exp()
            actual = lp.gather(-1, x[:, 1:, None]).squeeze(-1).double()
            mean = (probability * lp).sum(-1).double()
            variance = (probability * lp.square()).sum(-1).double() - mean.square()
            denominator = variance.clamp_min(0).sum(-1)
            if torch.any(denominator <= 0):
                raise ValueError('Degenerate Fast-GPT2 variance')
            score = ((actual.sum(-1) - mean.sum(-1)) / denominator.sqrt()).item()
        return {'score': score, 'audit': {'tokens_before_truncation': len(ids), 'model_tokens': len(observed),
                                         'truncated': len(observed) < len(ids), 'auxiliary_log_likelihood': actual.mean().item()}}


class SequenceClassifier(NativeBackend):
    def load(self):
        from transformers import AutoConfig, AutoTokenizer, AutoModelForSequenceClassification
        asset = self.config['models'][self.spec['model_asset']]
        self.tokenizer = AutoTokenizer.from_pretrained(self.path, local_files_only=True)
        if (self.path / 'pytorch_model.bin').exists() and not (self.path / 'model.safetensors').exists():
            # Strict local construction avoids a remote model class or base checkpoint.
            self.model = AutoModelForSequenceClassification.from_config(AutoConfig.from_pretrained(self.path, local_files_only=True))
            state = self.torch.load(self.path / 'pytorch_model.bin', map_location='cpu', weights_only=True, mmap=True)
            for key in ['roberta.embeddings.position_ids', 'roberta.embeddings.token_type_ids']:
                if key in state and key not in self.model.state_dict():
                    del state[key]
            self.model.load_state_dict(state, strict=True)
        else:
            self.model = AutoModelForSequenceClassification.from_pretrained(self.path, local_files_only=True, torch_dtype=self.torch.float32)
        if self.spec['score_type'] == 'logit_margin':
            labels = {str(value).lower(): int(key) for key, value in self.model.config.id2label.items()}
            self.ai = labels[self.spec['ai_label']]
            self.human = labels[self.spec['human_label']]

    def score(self, text):
        batch, audit = self.batch(text)
        with self.torch.inference_mode():
            logits = self.model(**batch).logits[0].float()
            if self.spec['score_type'] == 'logit_margin':
                value = (logits[self.ai] - logits[self.human]).item()
            elif self.spec['score_type'] == 'class_probability':
                value = self.torch.log_softmax(logits, -1)[self.spec['ai_class']].exp().item()
            else:
                raise ValueError('Unknown classifier score type')
        return {'score': value, 'audit': {**audit, 'logits': logits.tolist()}}


class MeanPoolClassifier(NativeBackend):
    def load(self):
        from transformers import AutoTokenizer, AutoConfig, AutoModel, PreTrainedModel
        torch = self.torch

        class Model(PreTrainedModel):
            config_class = AutoConfig
            base_model_prefix = 'model'

            def __init__(self, config):
                super().__init__(config)
                self.model = AutoModel.from_config(config, trust_remote_code=False)
                self.classifier = torch.nn.Linear(config.hidden_size, 1)
                self.post_init()

            def forward(self, input_ids, attention_mask, **kwargs):
                hidden = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
                mask = attention_mask.unsqueeze(-1).expand(hidden.size()).float()
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1e-9)
                return self.classifier(pooled)

        self.tokenizer = AutoTokenizer.from_pretrained(self.path, local_files_only=True, use_fast=True)
        self.model = Model.from_pretrained(self.path, local_files_only=True, trust_remote_code=False, torch_dtype=torch.float32)

    def score(self, text):
        batch, audit = self.batch(text)
        with self.torch.inference_mode():
            logit = self.model(**batch).item()
        return {'score': logit, 'audit': audit}


class CLSSigmoid(NativeBackend):
    def load(self):
        from transformers import RobertaConfig, RobertaModel, RobertaTokenizer
        from safetensors.torch import load_file
        torch = self.torch
        config = read_json(self.path / 'config.json')
        base = ROOT / self.spec['base_config']

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.roberta = RobertaModel(RobertaConfig.from_json_file(base), add_pooling_layer=False)
                self.dropout = torch.nn.Dropout(config['classifier_dropout'])
                self.dense = torch.nn.Linear(self.roberta.config.hidden_size, config['num_labels'])

            def forward(self, **inputs):
                return self.dense(self.dropout(self.roberta(**inputs).last_hidden_state[:, 0, :]))

        self.model = Model()
        state = load_file(self.path / 'model.safetensors', device='cpu')
        for key in ['roberta.embeddings.position_ids', 'roberta.embeddings.token_type_ids']:
            if key in state and key not in self.model.state_dict():
                del state[key]
        self.model.load_state_dict(state, strict=True)
        self.tokenizer = RobertaTokenizer.from_pretrained(self.path, local_files_only=True, do_lower_case=True)
        spec = importlib.util.spec_from_file_location('b3_official_preprocessing', ROOT / 'source/upstream/preprocessing.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.preprocess = module.preprocessing_text
        import nltk
        path = str(resolve_path(self.config['detection']['nltk_data_path']))
        if path not in nltk.data.path:
            nltk.data.path.insert(0, path)

    def score(self, text):
        processed = self.preprocess(text)
        probabilities, details = [], []
        for chunk in split_super(processed, self.tokenizer):
            batch, audit = self.batch(chunk, padding=True, return_token_type_ids=True)
            with self.torch.inference_mode():
                logits = self.model(**batch)
                value = self.torch.sigmoid(logits).item()
            probabilities.append(value)
            details.append({**audit, 'text': chunk, 'logits': logits.squeeze(0).tolist(), 'probability': value})
        score = float(sum(self.torch.tensor(probabilities, dtype=self.torch.float32)) / len(probabilities))
        return {'score': score, 'audit': {'processed_text': processed, 'preprocessing_changed': processed != text,
                                         'chunks': details, 'native_category': superannotate_category(score)}}


BACKENDS = {'fast_curvature': FastCurvature, 'sequence_classifier': SequenceClassifier,
            'mean_pool_classifier': MeanPoolClassifier, 'cls_sigmoid': CLSSigmoid}


def make_backend(spec, config):
    try:
        factory = BACKENDS[spec['backend']]
    except KeyError:
        raise ValueError('Unknown native backend: ' + spec['backend'])
    return factory(spec, config)
