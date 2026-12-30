# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
from types import SimpleNamespace

from swift.dev.config import (CheckpointConfig, DatasetConfig, DistributedConfig, ModelConfig, RewardConfig, RLConfig,
                              TemplateConfig, TrainConfig, TunerConfig)
from swift.dev.recipe.configs import RecipeConfigs


def _configs(**over):
    base = dict(
        model=ModelConfig(model='unused'),
        template=TemplateConfig(),
        dataset=DatasetConfig(),
        train=TrainConfig(),
        distributed=DistributedConfig(),
        tuner=TunerConfig())
    base.update(over)
    return RecipeConfigs(**base)


def test_15f5_policy_group_requests_one_group_per_model_channel():
    from swift.dev.recipe.policy.assembly import policy_group_requests
    requests = policy_group_requests(
        _configs(rl=RLConfig(rl_type='grpo', num_generations=4), reward=RewardConfig(orm=['a'], prm=['p0', 'p1'])))
    names = [name for name, _ in requests]
    assert 'reward_0' in names and 'prm_0' in names and 'prm_1' in names
    assert 'prm_2' not in names and 'reward_1' not in names


def test_15f5_plugin_prm_gets_no_device_group():
    from swift.dev.recipe.policy.assembly import policy_group_requests
    from swift.dev.reward.rules import REWARD
    from swift.dev.utils.plugin import PluginRegistry

    # the report's 'plugin:x' slot = a RULE channel; use a real registered rule name
    rule = sorted(PluginRegistry.kind(REWARD).entries)[0]
    requests = policy_group_requests(
        _configs(rl=RLConfig(rl_type='grpo', num_generations=4), reward=RewardConfig(orm=['a'], prm=['p0', rule])))
    names = [name for name, _ in requests]
    assert names.count('prm_0') == 1 and 'prm_1' not in names


@pytest.mark.parametrize('task,expected', [('embedding', False), ('decision', False), ('causal_lm', True)])
def test_20d2_supervised_micro_kwargs_follows_the_task_registry(task, expected):
    from swift.dev.recipe.sft.run_sft import _supervised_micro_kwargs
    kwargs = _supervised_micro_kwargs(task)([], micro_batch_size=2)
    assert kwargs['task'] == task and kwargs['gradient_accumulation_steps'] == 1
    if expected:
        assert kwargs['micro_batch_size'] == 2
    else:
        assert 'micro_batch_size' not in kwargs


def test_r3_whole_batch_eval_tasks_is_the_registry_union():
    from twinkle.processor.tasks import TASKS

    from swift.dev.recipe.supervised import _WHOLE_BATCH_EVAL_TASKS
    non_micro = {task for task, spec in TASKS.items() if not spec.micro_batchable}
    assert _WHOLE_BATCH_EVAL_TASKS == non_micro | {'reranker', 'generative_reranker'}


def test_r3_embedding_evaluation_runs_whole_batch():
    from swift.dev.recipe.supervised import _Evaluation
    evaluation = _Evaluation(
        model=None,
        eval_dataloader=None,
        forward_task='embedding',
        state=None,
        train_config=TrainConfig(per_device_eval_batch_size=4),
        generative=None,
        micro_step_fn=None,
        output_dir='out',
        manual_gc=False,
        manual_gc_eval=False,
        greater_is_better=True)
    assert evaluation.micro_batch_size is None
    # contrast: a micro_batchable task keeps the configured eval batch size
    causal = _Evaluation(
        model=None,
        eval_dataloader=None,
        forward_task='causal_lm',
        state=None,
        train_config=TrainConfig(per_device_eval_batch_size=4),
        generative=None,
        micro_step_fn=None,
        output_dir='out',
        manual_gc=False,
        manual_gc_eval=False,
        greater_is_better=True)
    assert causal.micro_batch_size == 4


def test_r17_final_eval_follows_eval_strategy():
    """``--eval_strategy no`` means no evaluation at all: a val dataset only makes the run
    eval-CAPABLE, so the final pass must not run."""
    from swift.dev.recipe.supervised import _Evaluation

    def build(strategy):
        evaluation = _Evaluation(
            model=None,
            eval_dataloader=[1],
            forward_task='causal_lm',
            state=None,
            train_config=TrainConfig(eval_strategy=strategy),
            generative=None,
            micro_step_fn=None,
            output_dir='out',
            manual_gc=False,
            manual_gc_eval=False,
            greater_is_better=True)
        evaluation.state = SimpleNamespace(global_step=1)
        calls = []
        evaluation.evaluate = lambda: calls.append(1)
        return evaluation, calls

    silent, calls = build('no')
    silent.final_eval()
    assert calls == [] and not silent.eval_capable()
    for strategy in ('steps', None):
        active, calls = build(strategy)
        active.final_eval()
        assert calls == [1], strategy


def test_r18_unnamed_actor_param_dtype_stores_a_lora_base_in_the_compute_dtype():
    """The strategy upcasts only params requiring grad, so a frozen LoRA base stores in the compute
    dtype (None); full-parameter keeps float32 and a named --actor_param_dtype wins."""
    from swift.dev.config import TunerConfig
    from swift.dev.recipe.preparation import actor_storage_dtype

    unnamed, named = RLConfig(), RLConfig(actor_param_dtype='float32')
    assert actor_storage_dtype('float32', TunerConfig(tuner='lora'), unnamed) is None
    assert actor_storage_dtype('float32', TunerConfig(tuner='lora'), named) == 'float32'
    assert actor_storage_dtype('float32', None, unnamed) == 'float32'
    assert actor_storage_dtype('float32', TunerConfig(tuner='full'), unnamed) == 'float32'
    assert actor_storage_dtype('bfloat16', TunerConfig(tuner='lora'), unnamed) == 'bfloat16'
    assert actor_storage_dtype('float32', TunerConfig(tuner='lora'), None) == 'float32'


def test_r16_sentence_transformer_rejects_non_default_micro_options():
    from swift.dev.model.sentence_transformer_model import SentenceTransformerModel
    with pytest.raises(ValueError, match='cannot micro-batch'):
        SentenceTransformerModel._reject_micro_batching({'micro_batch_size': 2})
    # defaults pass: the recipe forwards its options verbatim, defaults included
    SentenceTransformerModel._reject_micro_batching({
        'micro_batch_size': None,
        'dynamic_batching': False,
        'micro_batch_order': 'none'
    })


def test_15d3_raising_on_train_end_does_not_fail_a_completed_run(tmp_path):
    from swift.dev.recipe.sft.run_sft import _supervised_micro_kwargs
    from swift.dev.recipe.supervised import run_supervised

    class Model:

        def __init__(self):
            self.device_mesh = SimpleNamespace(data_world_size=1)
            self.calls, self.steps, self.saved = [], 0, []

        def forward_backward(self, **kwargs):
            self.calls.append(kwargs)

        def clip_grad_and_step(self, **kwargs):
            self.steps += 1

        def calculate_metric(self, **kwargs):
            return {'loss': 0.0}

        def save(self, name, **kwargs):
            self.saved.append(name)

    model = Model()
    rows = [{'input_ids': [i], 'labels': [i]} for i in range(4)]
    cluster = SimpleNamespace(
        model=model,
        dataloader=[rows[:2], rows[2:]],
        total_opt_steps=2,
        eval_dataloader=None,
        template=None,
        processor=None,
        forward_task=None)
    fired = []

    def wire(handler):

        def raising():
            fired.append(True)
            raise RuntimeError('temperature fit diverged')

        handler.on_train_end = raising

    history = run_supervised(
        cluster,
        _configs(
            train=TrainConfig(per_device_train_batch_size=2, gradient_accumulation_steps=1, max_steps=2),
            checkpoint=CheckpointConfig(save_steps=1000)),
        micro_step_fn=_supervised_micro_kwargs('causal_lm'),
        output_dir=str(tmp_path),
        _save_final=False,
        wire_callbacks=wire)
    assert fired == [True]  # the callback really ran and really raised
    assert model.steps == len(history) == 2  # the run still counts as completed


def test_15f5_ppo_critic_plans_its_own_device_group():
    """The critic is a second trainable model: it never shares the policy's DeviceGroup; algorithms
    without a critic must not plan the group."""
    from swift.dev.recipe.policy.assembly import policy_group_requests

    ppo = policy_group_requests(_configs(rl=RLConfig(rl_type='ppo', num_generations=4), reward=RewardConfig(orm=['a'])))
    assert ('critic', None) in ppo
    grpo = policy_group_requests(
        _configs(rl=RLConfig(rl_type='grpo', num_generations=4), reward=RewardConfig(orm=['a'])))
    assert 'critic' not in [name for name, _ in grpo]


def test_ppo_reference_follows_kl_coef_not_the_critic():
    """A critic does not force a reference model: only a non-zero KL coefficient does."""
    from swift.dev.recipe.policy.assembly import policy_group_requests

    with_ref = policy_group_requests(
        _configs(tuner=None, rl=RLConfig(rl_type='ppo', num_generations=4), reward=RewardConfig(orm=['a'])))
    without_ref = policy_group_requests(
        _configs(
            tuner=None, rl=RLConfig(rl_type='ppo', num_generations=4, kl_coef=0.0), reward=RewardConfig(orm=['a'])))
    assert 'ref' in [name for name, _ in with_ref]
    assert 'critic' in [name for name, _ in without_ref]
    assert 'ref' not in [name for name, _ in without_ref]


@pytest.mark.parametrize('mode,resume', [('local', False), ('ray', False), ('local', True)])
def test_hf_training_loads_only_initial_policy_weights(tmp_path, monkeypatch, mode, resume):
    from peft import LoraConfig
    from unittest.mock import Mock

    from swift.dev.recipe.preparation import prepare_training_model

    LoraConfig(r=4, lora_alpha=8, target_modules=['q_proj', 'v_proj']).save_pretrained(tmp_path)
    tuner = TunerConfig(adapters=[str(tmp_path)], lora_rank=4, lora_alpha=8, target_modules=['v_proj', 'q_proj'])
    configs = _configs(
        distributed=DistributedConfig(mode=mode, backend='hf'),
        tuner=tuner,
        checkpoint=CheckpointConfig(resume_from_checkpoint='later' if resume else None),
        rl=RLConfig(rl_type='grpo') if mode == 'ray' else None)
    model = Mock()
    monkeypatch.setattr('swift.dev.builder.build_model', lambda *args, **kw: model)
    monkeypatch.setattr('swift.dev.builder.optimizer.configure_optimizer', lambda *args, **kw: None)
    template = SimpleNamespace(task_type='causal_lm', multimodal_graph_adapter=None, tokenizer=None)
    prepare_training_model(configs, template, num_training_steps=10, configure_loss=lambda model: None)
    if resume:
        model.load.assert_not_called()
    else:
        model.load.assert_called_once_with(str(tmp_path), adapter_name='default', load_optimizer=False)


@pytest.mark.parametrize('override,error', [
    (dict(lora_alpha=16), 'lora_alpha'),
    (dict(lora_rank=8), 'differs'),
    (dict(modules_to_save=['lm_head']), 'modules_to_save'),
    (dict(use_rslora=True), 'use_rslora'),
    (dict(target_modules=['v_proj']), 'target_modules'),
    (dict(init_weights='pissa'), 'converted LoRA'),
    (dict(adapters=['one', 'two']), 'single'),
])
def test_hf_training_rejects_incompatible_lora(tmp_path, override, error):
    from peft import LoraConfig

    from swift.dev.builder.adapter import training_adapter_path

    LoraConfig(r=4, lora_alpha=8, target_modules=['q_proj']).save_pretrained(tmp_path)
    args = dict(adapters=[str(tmp_path)], lora_rank=4, lora_alpha=8, target_modules=['q_proj'])
    with pytest.raises(ValueError, match=error):
        training_adapter_path(TunerConfig(**{**args, **override}), task_type='causal_lm')


def test_warm_lora_is_present_on_first_rollout():
    from swift.dev.builder.sampler import supports_synced_lora

    warm = TunerConfig(adapters=['trained'])
    assert not supports_synced_lora('sglang', warm)
    assert supports_synced_lora('sglang', TunerConfig())
    assert supports_synced_lora('vllm', warm)


@pytest.mark.parametrize('flag,expected', [(None, True), (True, True), (False, False)])
def test_rollout_respects_vllm_lora_channel(flag, expected):
    from swift.dev.builder.sampler import supports_synced_lora
    from swift.dev.config import RolloutConfig

    rollout = RolloutConfig(vllm_engine_kwargs={} if flag is None else {'enable_lora': flag})
    assert supports_synced_lora('vllm', TunerConfig(), rollout) is expected
    assert supports_synced_lora('vllm', TunerConfig(adapters=['trained']), rollout) is expected
    assert not supports_synced_lora('vllm', TunerConfig(tuner='full'), rollout)
    assert supports_synced_lora('sglang', TunerConfig(), rollout)


@pytest.mark.parametrize('kind', ['adaptive', 'base_modifying'])
def test_hf_warm_start_requires_a_standard_lora(tmp_path, kind):
    from peft import AdaLoraConfig, LoraConfig

    from swift.dev.builder.adapter import training_adapter_path

    source = AdaLoraConfig(total_step=100) if kind == 'adaptive' else LoraConfig(init_lora_weights='olora')
    source.save_pretrained(tmp_path)
    with pytest.raises(ValueError, match='LoRA checkpoint' if kind == 'adaptive' else 'converted LoRA'):
        training_adapter_path(TunerConfig(adapters=[str(tmp_path)]), task_type='causal_lm')
