# Copyright (c) ModelScope Contributors. All rights reserved.
"""The resolved actor EP mesh must not leak to a value or reward model."""
import json
import pytest
from types import SimpleNamespace
from unittest.mock import patch


@pytest.mark.parametrize('from_file,backend', [
    (False, {}),
    (True, {
        'expert_compute': 'fsdpturbo'
    }),
    (False, {
        'token_dispatcher': 'fsdpturbo'
    }),
    (True, {
        'expert_compute': 'fsdpturbo',
        'token_dispatcher': 'fsdpturbo'
    }),
])
def test_only_policy_inherits_expert_parallel(tmp_path, monkeypatch, from_file, backend):
    from swift.dev.builder import model as builder
    from swift.dev.config import DistributedConfig, ModelConfig

    conf = {
        'expert_parallel': {
            'enabled': True,
            'ep_size': 2,
            'rank_order': 'contiguous',
            **backend
        },
        'quantization_plan': {
            'converters': ['quantize.linear.w8a16'],
            'quant_apply_modules': ['*.layers.{*}']
        },
        'reshard_after_forward': False
    }
    filename = tmp_path / 'fsdp.json'
    filename.write_text(json.dumps({'fsdp_config': conf}))
    dist = DistributedConfig(
        mode='ray', backend='hf', fsdp=str(filename) if from_file else 'fsdp2', fsdp_config={} if from_file else conf)
    config = ModelConfig(model='/unused', torch_dtype='bfloat16')
    monkeypatch.setattr('swift.dev.utils.hub.safe_snapshot_download', lambda x, **kw: x)
    monkeypatch.setattr(builder, '_resolve_model_loader', lambda *a, **kw: None)
    monkeypatch.setattr(builder, '_build_hf_config', lambda *a: SimpleNamespace(model_type='qwen3_5_moe'))
    monkeypatch.setattr(builder, '_apply_ray_placement', lambda *a, **kw: None)
    with patch('swift.dev.model.TransformersModel', side_effect=lambda **kw: kw):
        actor = builder.build_model(config, dist)
        auxiliary = builder.build_model(config, dist, inherit_expert_parallel=False)
        assert actor['strategy'] == 'native_fsdp'
        assert actor['fsdp_config']['expert_parallel'] == conf['expert_parallel']
        assert 'expert_parallel' not in auxiliary['fsdp_config']
        assert actor['fsdp_config']['quantization_plan'] == conf['quantization_plan']
        assert 'quantization_plan' not in auxiliary['fsdp_config']
        assert auxiliary['fsdp_config']['reshard_after_forward'] is False
        actor['fsdp_config']['expert_parallel']['ep_size'] = 3
        assert builder.build_model(config, dist)['fsdp_config']['expert_parallel']['ep_size'] == 2
    assert conf['expert_parallel']['ep_size'] == 2


@pytest.mark.parametrize('qat', [False, True])
@pytest.mark.parametrize('mode', ['sft', 'gkd', 'ppo', 'grpo'])
@pytest.mark.parametrize('tuner', ['full', 'lora'])
def test_cli_retains_expert_backend_for_trainable_role(mode, tuner, qat):
    from swift.dev.cli.rl import parse_rl_configs
    from swift.dev.cli.sft import parse_sft_configs
    from swift.dev.config.process import process_and_validate_configs

    ep = {'ep_size': 2, 'rank_order': 'contiguous', 'expert_compute': 'fsdpturbo', 'token_dispatcher': 'native'}
    fsdp = {'expert_parallel': ep}
    if qat:
        fsdp['quantization_plan'] = {
            'converters': ['quantize.linear.w8a16', 'quantize.moe.w8a16'],
            'quant_apply_modules': ['model.language_model.layers.{*}'],
        }
    argv = [
        '--backend', 'hf', '--model', 'Qwen/Qwen3.5-35B-A3B', '--dataset', 'train.jsonl', '--parallel_spec', 'dp4',
        '--fsdp', 'fsdp2', '--fsdp_config',
        json.dumps(fsdp), '--torch_dtype', 'bfloat16', '--attn_impl', 'eager', '--tuner', tuner,
        '--per_device_train_batch_size', '4', '--gradient_accumulation_steps', '1', '--max_length', '512',
        '--max_steps', '4', '--logging_steps', '1', '--save_steps', '2', '--output_dir', 'output/test'
    ]
    if tuner == 'lora':
        argv += ['--target_modules', 'q_proj', 'v_proj']
    if mode == 'sft':
        configs = parse_sft_configs(['--mode', 'local', *argv])
    else:
        extra = {
            'gkd': ['--teacher_backend', 'model', '--teacher_model', 'Qwen/Qwen3.5-0.8B', '--lmbda', '0'],
            'ppo': ['--orm', 'reward', '--ref_model', 'reference'],
            'grpo': ['--orm', 'accuracy', '--beta', '0', '--num_generations', '2'],
        }[mode]
        configs = parse_rl_configs(['--mode', 'ray', '--rlhf_type', mode, '--sampler_mode', 'colocate', *extra, *argv])
        assert configs['rl_config'].rl_type == mode
    process_and_validate_configs(configs, resolve_model=False, create_output_dir=False)
    dist = configs['distributed_config']
    assert dist.fsdp_config == fsdp and dist.parallel_spec == 'dp4'
    assert dist.mode == ('local' if mode == 'sft' else 'ray')
    assert (configs['tuner_config'].tuner if configs['tuner_config'] else 'full') == tuner
    if mode == 'ppo':
        from swift.dev.recipe.reference import uses_shared_reference
        cfg = SimpleNamespace(rl=configs['rl_config'], tuner=configs['tuner_config'])
        assert not uses_shared_reference(cfg)
        assert cfg.rl.ref_model == 'reference'


def test_explicit_ppo_reference_is_scoped_to_turbo():
    from swift.dev.config import DistributedConfig, RLConfig, TunerConfig
    from swift.dev.config.validate import _check_rl_ref_model

    dist = DistributedConfig(mode='ray', backend='hf', fsdp='fsdp2')
    tuner = TunerConfig(tuner='lora')
    rl = RLConfig(rl_type='ppo', ref_model='frozen')
    with pytest.raises(ValueError, match='not used'):
        _check_rl_ref_model(tuner, rl, dist)
    dist.fsdp_config = {'expert_parallel': {'ep_size': 2, 'token_dispatcher': 'fsdpturbo'}}
    _check_rl_ref_model(tuner, rl, dist)


@pytest.mark.parametrize('role', ['ppo', 'gkd'])
def test_shared_auxiliary_cannot_claim_independent_experts(tmp_path, role):
    from swift.dev.config import DistributedConfig, ModelConfig, RLConfig, TunerConfig
    from swift.dev.config.process import _derive_rl_teacher
    from swift.dev.config.validate import _check_fsdp_config

    path = tmp_path / 'fsdp.json'
    path.write_text(json.dumps({'fsdp_config': {'expert_parallel': {'ep_size': 2, 'expert_compute': 'fsdpturbo'}}}))
    dist = DistributedConfig(mode='ray', backend='hf', fsdp=str(path))
    rl = RLConfig(rl_type=role, teacher_backend='model')
    if role == 'gkd':
        rl.teacher_model = ['policy']
        _derive_rl_teacher(ModelConfig(model='policy'), TunerConfig(tuner='lora'), rl)
    with pytest.raises(ValueError, match='independent'):
        _check_fsdp_config(dist, rl, TunerConfig(tuner='lora'))
    dist.fsdp_config = {'expert_parallel': {'ep_size': 2}}
    _check_fsdp_config(dist, rl, TunerConfig(tuner='lora'))
    dist.fsdp_config = {}
    if role == 'gkd':
        rl = RLConfig(rl_type=role, teacher_backend='model', teacher_model=['teacher'])
    else:
        rl.ref_adapters = ['reference']
    _check_fsdp_config(dist, rl, TunerConfig(tuner='lora'))


@pytest.mark.parametrize('fsdp,ep', [(None, True), ('fsdp2', []), ('fsdp2', 'fsdpturbo')])
def test_expert_config_must_be_an_object(fsdp, ep):
    from swift.dev.utils import resolve_fsdp_config

    with pytest.raises(ValueError, match='expert_parallel'):
        resolve_fsdp_config(fsdp, {'expert_parallel': ep})


def test_sampler_teacher_does_not_share_student_expert_mesh():
    from swift.dev.config import DistributedConfig, RLConfig
    from swift.dev.config.validate import _check_fsdp_config

    dist = DistributedConfig(fsdp='fsdp2', fsdp_config={'expert_parallel': {'token_dispatcher': 'fsdpturbo'}})
    rl = RLConfig(rl_type='gkd', teacher_backend='sampler', lmbda=1.0)
    _check_fsdp_config(dist, rl)


@pytest.mark.parametrize('config', [
    {
        'expert_parallel': {
            'expert_compute': 'fsdpturbo'
        }
    },
    {
        'quantization_plan': {
            'converters': ['quantize.moe.w4a8'],
            'quant_apply_modules': ['*.experts']
        }
    },
])
def test_native_router_cannot_use_hf_expert_backend(monkeypatch, config):
    from swift.dev.builder import model as builder
    from swift.dev.config import DistributedConfig, ModelConfig
    from swift.dev.model.loader.deepseek import DeepseekV41Loader

    dist = DistributedConfig(mode='ray', fsdp='fsdp2', fsdp_config=config)
    monkeypatch.setattr('swift.dev.utils.hub.safe_snapshot_download', lambda x, **kw: x)
    monkeypatch.setattr(builder, '_resolve_model_loader', lambda *a, **kw: DeepseekV41Loader)
    monkeypatch.setattr(builder, '_build_hf_config', lambda *a: SimpleNamespace(model_type='deepseek_v41'))
    with pytest.raises(ValueError, match='native model and router'):
        builder.build_model(ModelConfig(model='/unused', torch_dtype='bfloat16'), dist)


def test_unplaced_scalar_reward_does_not_reuse_actor_experts(monkeypatch):
    from unittest.mock import Mock

    from swift.dev.builder.reward import _build_frozen_reward_model
    from swift.dev.config import DistributedConfig, ModelConfig, TemplateConfig

    spec = SimpleNamespace(
        model_id='reward',
        model_type='qwen3_5_moe',
        revision=None,
        task_type='seq_cls',
        num_labels=1,
        template_name=None,
        parallel_spec=None,
        adapter=None)
    dist = DistributedConfig(mode='ray', fsdp='fsdp2', fsdp_config={'expert_parallel': {'expert_compute': 'fsdpturbo'}})
    build = Mock()
    monkeypatch.setattr('swift.dev.model.loader.resolve_model_info', lambda *a, **kw: spec)
    monkeypatch.setattr('swift.dev.builder.build_model', build)
    monkeypatch.setattr('swift.dev.builder.load_model_processor', lambda *a: (None, None))
    monkeypatch.setattr('swift.dev.builder.build_template', lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr('swift.dev.builder.adapter.configure_frozen_adapter', lambda model, *a, **kw: model)
    _build_frozen_reward_model(spec, ModelConfig(model='policy'), TemplateConfig(), distributed_config=dist)
    assert build.call_args.kwargs['inherit_expert_parallel'] is False
    assert dist.fsdp_config['expert_parallel']['expert_compute'] == 'fsdpturbo'


@pytest.mark.parametrize('converter', ['quantize.linear.w4a16', 'quantize.moe.w4a16', 'quantize.moe.w4a8'])
def test_qat_rejects_incompatible_load_and_forward_only_modes(converter):
    from swift.dev.config import DistributedConfig, RLConfig
    from swift.dev.config.validate import _check_fsdp_config

    plan = {'converters': [converter], 'quant_apply_modules': ['*.layers.{*}', '*.experts']}
    dist = DistributedConfig(mode='ray', backend='hf', fsdp='fsdp2', fsdp_config={'quantization_plan': plan})
    _check_fsdp_config(dist)
    with pytest.raises(ValueError, match='quant_method'):
        _check_fsdp_config(dist, quantize_config=SimpleNamespace(quant_method='bnb'))
    with pytest.raises(ValueError, match='forward-only'):
        _check_fsdp_config(dist, RLConfig(rl_type='grpo'))
    with pytest.raises(ValueError, match='HF training'):
        _check_fsdp_config(dist, training=False)
    with pytest.raises(ValueError, match='evaluation'):
        _check_fsdp_config(dist, train_config=SimpleNamespace(eval_on_start=False, eval_strategy='steps'))
    plan['converters'] = ['quantize.linear.w8a16', 'quantize.moe.w8a16']
    _check_fsdp_config(dist, RLConfig(rl_type='grpo'))
    with pytest.raises(ValueError, match='independent'):
        _check_fsdp_config(dist, RLConfig(rl_type='gkd', teacher_backend='model'))
