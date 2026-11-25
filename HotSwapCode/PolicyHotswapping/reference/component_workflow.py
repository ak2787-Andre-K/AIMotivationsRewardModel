"""Registered live components for PPO collection, swapping and evaluation."""
import hashlib
from functools import lru_cache
import json
import os
import platform
import re
from pathlib import Path
import subprocess
import sys

from starter_vs_starter import ROOT, EXAMPLE_DIR
from opponentPolicies.ppo.build import load_registry, compose, cpp_list

BASE_FEATURES = ("skip", "recall", "enemy_target", "camp_target", "has_gems", "bank_available", "bank_target", "farm_available", "farm_target")
BASE_MACROS = ("recall", "attack_enemy", "attack_camp", "bank", "farm", "wait", "buy_items")
PORTS = EXAMPLE_DIR / "opponentPolicies/ppo"
DEFAULT_REGISTRIES = [PORTS / name for name in ("ports.json", "starter_test_ports.json", "shield_context_ports.json")]


def port_files(port):
    files=[Path(port['header']),*map(Path,port['sources']),EXAMPLE_DIR/'starter_macros.hpp']
    known={p.resolve() for p in files}
    for file in files:
        for include in re.findall(r'^\s*#include\s+"([^"]+)"',file.read_text(),re.MULTILINE):
            dependency=(file.parent/include).resolve()
            if dependency.is_file() and dependency.is_relative_to(Path(port['header']).parent) and dependency not in known:
                known.add(dependency);files.append(dependency)
    return files


def plan_interface(payload=None, feature_extractors=None, output_macros=None, registry_paths=(), *, critic_feature_extractors=None):
    payload = payload or {}
    previous = payload.get("training_interface", {})
    paths = list(dict.fromkeys([*DEFAULT_REGISTRIES, *map(Path, previous.get("registry_paths", [])), *map(Path, registry_paths)]))
    registry = load_registry(paths)
    old_ids = list(payload.get("macro_ids", payload.get("macro_names", BASE_MACROS)))
    features = feature_extractors or previous.get("feature_extractors") or ["starter"]
    macros = output_macros or previous.get("output_macros") or ["starter_test" if "shield_ally" in old_ids else "starter"]
    desired = compose(registry, features, macros)
    critic_selection = (critic_feature_extractors if critic_feature_extractors is not None
                        else previous.get("critic_feature_extractors"))
    if critic_selection == ["auto"]:
        critic_selection = None
    elif critic_selection and "auto" in critic_selection:
        raise ValueError("use auto alone to follow the actor's critic feature pool")
    critic_ports = compose(registry, critic_selection, macros)["extractors"] if critic_selection else []
    critic_features = ([name for port in critic_ports for name in port["feature_names"]] if critic_ports
                       else list(dict.fromkeys([*BASE_FEATURES, *desired["feature_names"]])))
    if len(set(critic_features)) != len(critic_features):
        raise ValueError("selected critic feature IDs must be unique")
    if len(desired["nvec"]) != 1 or desired["action_starts"] != [0]:
        raise ValueError("this collector needs one zero-based discrete macro head")
    active_macros = desired["macro_names"]
    if len(set(active_macros)) != len(active_macros):
        raise ValueError("selected macro names must be unique")
    ids = old_ids + [name for name in active_macros if name not in old_ids]
    mapping = {}
    if desired["choices"]:
        for name, choice in zip(active_macros, desired["choices"]):
            mapping[name] = (desired["macro_sets"][choice['set']], choice['index'])
    else:
        port = desired["macro_sets"][0]
        mapping.update((name, (port, index)) for index, name in enumerate(port["macro_names"]))
    # Explicit aliases identify unchanged implementations reused by a larger set.
    for name,(port,index) in list(mapping.items()):
        alias=port.get('macro_aliases',{}).get(name)
        if alias:
            port_name,macro=alias.rsplit(':',1)
            source=registry['macro_sets'][port_name]
            if macro != name: raise ValueError('macro aliases must preserve action IDs')
            mapping[name]=(source,source['macro_names'].index(macro))
    selected_ports, choices = [], []
    previous_tokens = previous.get("canonical_macros", [])
    for name in ids:
        if name not in mapping:
            token = next((token for token in previous_tokens if token.rsplit(":", 1)[-1] == name), None)
            if token:
                port_name, _ = token.rsplit(":", 1)
                port = registry["macro_sets"][port_name]
            else:
                candidates = [port for port in registry["macro_sets"].values() if name in port["macro_names"]]
                port = next((port for port in candidates if port['name'] == 'starter'), candidates[0] if candidates else None)
            if port is None:
                raise ValueError(f"no executable port for retained macro {name}")
            mapping[name] = (port, port["macro_names"].index(name))
        port, index = mapping[name]
        if port not in selected_ports:
            selected_ports.append(port)
        choices.append(dict(set=selected_ports.index(port), index=index))
    extractors = [registry["feature_extractors"]["starter"]]
    for port in [*desired["extractors"], *critic_ports]:
        if port not in extractors:
            extractors.append(port)
    native_names = list(dict.fromkeys(name for port in extractors for name in port["feature_names"]))
    active_features = desired['feature_names']
    if len(set(active_features)) != len(active_features):
        raise ValueError("selected feature IDs must be unique")
    composition = dict(extractors=extractors, macro_sets=selected_ports, choices=choices,
                       feature_names=native_names, macro_names=ids, nvec=[len(ids)])
    config = dict(feature_extractors=list(features), output_macros=list(macros),
                  registry_paths=[str(path.resolve()) for path in paths if path not in DEFAULT_REGISTRIES],
                  canonical_macros=[f"{mapping[name][0]['name']}:{name}" for name in ids])
    if critic_selection:
        config["critic_feature_extractors"] = list(critic_selection)
    config['canonical_features'] = [f"{port['name']}:{name}" for port in desired['extractors'] for name in port['feature_names']]
    config['port_revisions'] = {}
    for group, ports in (('feature', [*desired['extractors'], *critic_ports]), ('macro', selected_ports)):
        for port in ports:
            files = port_files(port)
            config['port_revisions'][f"{group}:{port['name']}"] = hashlib.sha256(b''.join(file.read_bytes() for file in files)).hexdigest()
    return dict(composition=composition, config=config, active_features=active_features,
                active_macros=active_macros, macro_ids=ids, native_features=native_names,
                critic_features=critic_features)


@lru_cache(maxsize=64)
def _feature_indices(native_names, names):
    import numpy as np
    return np.asarray([native_names.index(name) for name in names], dtype=np.intp)


def select_features(observation, plan, names):
    import numpy as np
    indices = _feature_indices(tuple(plan['native_features']), tuple(names))
    return np.asarray(observation, dtype=np.float32)[indices]


def apply_plan(agent, plan, freeze_updates=2, previous=None):
    from macro_warmup import MacroWarmup
    validate_plan(agent, plan, freeze_updates)
    new_macros = [name for name in plan['macro_ids'] if name not in agent.macro_ids]
    new_features = [name for name in plan['active_features'] if name not in agent.feature_ids]
    changed_macros = list(new_macros)
    changed_features = list(new_features)
    if previous:
        revisions = previous['config'].get('port_revisions',{})
        changed_ports = {key for key,value in plan['config']['port_revisions'].items() if key in revisions and value != revisions[key]}
        old_map = dict(zip(previous['macro_ids'], previous['config']['canonical_macros']))
        changed_macros += [name for name, token in zip(plan['macro_ids'], plan['config']['canonical_macros'])
                           if name in old_map and (token != old_map[name] or f"macro:{token.rsplit(':',1)[0]}" in changed_ports)]
        old_features = {name: port['name'] for port in previous['composition']['extractors'] for name in port['feature_names']}
        new_features_map = {name: port['name'] for port in plan['composition']['extractors'] for name in port['feature_names']}
        changed_features += [name for name in plan['active_features']
                             if name not in previous['active_features'] or old_features.get(name) != new_features_map[name]
                             or f"feature:{new_features_map[name]}" in changed_ports]
    if new_features and not agent.use_input_projector:
        raise ValueError("adding features requires an input projector; the existing legacy backbone is not replaced automatically")
    for name in new_macros:
        agent.add_macro(name)
    for name in new_features:
        agent.add_feature(name)
    agent.set_active_macros(plan['active_macros'])
    agent.set_active_features(plan['active_features'])
    return MacroWarmup(agent, list(dict.fromkeys(changed_macros)), freeze_updates if changed_macros or changed_features else 0,
                       feature_ids=list(dict.fromkeys(changed_features)))


def validate_plan(agent, plan, freeze_updates):
    if type(freeze_updates) is not int or freeze_updates < 0:
        raise ValueError('freeze-updates must be a nonnegative integer')
    if any(name not in agent.feature_ids for name in plan['active_features']) and not agent.use_input_projector:
        raise ValueError('adding features requires an input projector')
    if 'wait' in plan['macro_ids'] and 'wait' not in plan['active_macros']:
        raise ValueError('keep wait active so turns without another eligible macro remain executable')


def wasi_sdk():
    from toolchains import find_wasi_sdk
    return find_wasi_sdk()


def component_text(plan, probability):
    c = plan['composition']
    headers = list(dict.fromkeys(port['header'] for port in [*c['extractors'], *c['macro_sets']]))
    text = f'#pragma once\n#define GYMTEST_OPPONENT_RANDOM_PROB {probability!r}\n'
    text += f'#include "{PORTS / "runtime.hpp"}"\n'
    text += ''.join(f'#include "{header}"\n' for header in headers)
    text += f'#include "{EXAMPLE_DIR / "opponentPolicies/diluted.hpp"}"\nnamespace gymtest {{\n'
    text += 'class CollectedFeatures final : public FeatureExtractor {\n std::vector<std::unique_ptr<FeatureExtractor>> ports;\npublic:\n CollectedFeatures(std::uint64_t seed, Identity id) {\n'
    for port in c['extractors']:
        text += f'ports.push_back(ppo_export::make_component<{port["cpp_type"]}>(seed, id));\n'
    text += '}\n Features extract(const LiveContext& context) override {\n Features result(' + str(len(plan['native_features'])) + ');\n'
    for index, port in enumerate(c['extractors']):
        dimension=len(port.get('source_feature_names',port['feature_names']))
        text += f'{{ auto values = ports[{index}]->extract(context); if(values.size()!={dimension}) throw std::runtime_error("extractor dimension changed");\n'
        for column, name in enumerate(port['feature_names']):
            source=port.get('feature_indices',range(dimension))[column]
            text += f'result[{plan["native_features"].index(name)}] = values[{source}];\n'
        text += '}\n'
    text += 'return result; }\n};\ninline ppo_export::Composition collected_macros(std::uint64_t seed, Identity id) { std::vector<ppo_export::Macros> ports;\n'
    for port in c['macro_sets']:
        text += 'ports.push_back({' + f'ppo_export::make_component<{port["cpp_type"]}>(seed,id),{cpp_list(port["nvec"])},{cpp_list(port["action_starts"])},{cpp_list(port["macro_names"])}' + '});\n'
    choices = '{' + ','.join(f'{{{choice["set"]},{choice["index"]}}}' for choice in c['choices']) + '}'
    text += f'return ppo_export::Composition({{}},std::move(ports),{choices}); }}\n'
    text += 'class CollectedMacros final : public MacroSet { ppo_export::Composition ports; public: CollectedMacros(std::uint64_t seed, Identity id):ports(collected_macros(seed,id)){}\n'
    text += f'std::vector<std::string> names() const override {{return {cpp_list(plan["macro_ids"])};}}\n'
    text += 'std::vector<std::int32_t> nvec(const LiveContext&) const override {return ports.nvec;}\nstd::vector<int> eligibility(const LiveContext& c) const override {return ports.eligibility(c);}\nbool execute(LiveContext& c,std::span<const std::int32_t> a) override{return ports.execute(c,a);}};\n'
    text += 'inline BotInterface learner_components(std::uint64_t seed,Identity id){auto v=default_components(seed,id);v.feature_extractor=std::make_unique<CollectedFeatures>(seed,id);v.macros=std::make_unique<CollectedMacros>(seed,id);return v;}\n'
    text += 'inline BotInterface opponent_components(std::uint64_t seed,Identity id){auto v=default_components(seed,id);v.feature_extractor=std::make_unique<StarterFeatures>();v.macros=std::make_unique<StarterMacros>();v.decision_function=std::make_unique<DilutedStarterDecision>(seed);return v;}\n}\n'
    return text


def build_interface(plan, policies, skip_build=False):
    import ctypes
    from opponentPolicies.ppo.build import verify_module
    # Check frozen inputs before spending time compiling the learner interface.
    for policy in policies:
        if policy.kind in ('ppo', 'wasm'):
            try:
                verify_module(policy.module, policy.manifest)
            except (ValueError, OSError) as error:
                raise ValueError(f"opponent {policy.name!r} is unavailable: {error}; module={policy.module}. "
                                 "Frozen opponents in GYM/build are not transferred by Git. "
                                 "Copy a bundle made with GYM/bundle_opponents.py on the source machine, "
                                 "or select an available opponent with --opponent-policy starter") from error
    files = [EXAMPLE_DIR / 'starter_macros.hpp', Path(__file__), PORTS / 'runtime.hpp',
             EXAMPLE_DIR / 'opponentPolicies/diluted.hpp', EXAMPLE_DIR / 'opponentPolicies/heuristic.hpp']
    files += list((ROOT / 'GymTest/include/gymtest').glob('*.hpp')) + [ROOT / 'GymTest/include/gymtest/c_api.h']
    files += list((ROOT / 'GymTest/src').glob('*.cpp')) + list((ROOT / 'GymTest/bridge').glob('*.cpp'))
    files += list((ROOT / 'sdk/templates/cpp/src').glob('*.h'))
    for port in [*plan['composition']['extractors'], *plan['composition']['macro_sets']]:
        files += port_files(port)
    files += list((ROOT / 'sdk/cpp').glob('*.h'))
    files += [ROOT / 'GymTest/CMakeLists.txt', ROOT / 'GymTest/tools/prepare_runtime.py', ROOT / 'GymTest/tools/linux_runtime.py']
    host = f'{sys.platform}:{platform.machine()}'.encode()
    signature = hashlib.sha256(host + json.dumps(plan,sort_keys=True).encode() + b''.join(p.read_bytes() for p in dict.fromkeys(files))).hexdigest()[:16]
    base = EXAMPLE_DIR / 'build/interfaces' / signature
    sdk = wasi_sdk()
    library = base / ('libgymtest.dylib' if sys.platform=='darwin' else 'libgymtest.so')
    bridges, modules, hashes = {}, {}, {}
    def build(directory, probability, runtime):
        directory.mkdir(parents=True, exist_ok=True)
        header = directory / 'starter_components.hpp'
        text = component_text(plan, probability)
        if not header.exists() or header.read_text()!=text:
            if skip_build: raise ValueError('component build is stale; rerun without --skip-build')
            header.write_text(text)
        if not skip_build:
            sources = list(dict.fromkeys(source for port in [*plan['composition']['extractors'],*plan['composition']['macro_sets']] for source in port['sources']))
            subprocess.run(['cmake','-S',str(ROOT/'GymTest'),'-B',str(directory),'-DCMAKE_BUILD_TYPE=Release','-DBUILD_TESTING=OFF',f'-DPython3_EXECUTABLE={sys.executable}',f'-DWASI_SDK={sdk}',f'-DGYMTEST_COMPONENTS_HEADER={header}',f'-DGYMTEST_COMPONENT_SOURCES={";".join(sources)}'],check=True)
            subprocess.run(['cmake','--build',str(directory),'--target',*(['gymtest','gymtest_bridge'] if runtime else ['gymtest_bridge']),'-j','4'],check=True)
            if runtime:
                subprocess.run([sys.executable,str(ROOT/'GymTest/tools/prepare_runtime.py'),str(ROOT/'.venv/bin/cambc'),str(directory/'cambc-live'),'--uncapped-cli-log'],check=True)
        if not (directory/'bridge.wasm').is_file(): raise ValueError(f'missing bridge: {directory}')
    build(base,0.0,True)
    if not library.exists() or not hasattr(ctypes.CDLL(str(library)), 'gymtest_artifact_options'):
        raise ValueError('rebuild the live library for streaming/retention support')
    for policy in policies:
        directory = base
        module = None
        if policy.kind=='starter' and policy.random_probability:
            directory = base / 'opponents' / policy.name
            build(directory,policy.random_probability,False)
        elif policy.kind=='agrobot':
            from opponentPolicies.build_agrobot import build as build_agrobot, module_path
            target = EXAMPLE_DIR/'build/opponentPolicies'/policy.name
            if not skip_build: build_agrobot(target,sdk)
            module = module_path(target,require_current=True)
        elif policy.kind in ('ppo','wasm'):
            from opponentPolicies.ppo.build import verify_module
            module = verify_module(policy.module,policy.manifest)
        bridges[policy.name] = directory/'bridge.wasm'
        modules[policy.name] = module
        hashes[policy.name] = hashlib.sha256((module or bridges[policy.name]).read_bytes()).hexdigest()
    return library, bridges, modules, hashes
