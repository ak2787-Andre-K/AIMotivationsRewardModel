"""List executable components, queue a live swap, or prepare a new checkpoint."""
import argparse
import json
import os
from pathlib import Path
import uuid

from checkpoints import checkpoint_path, load_checkpoint, restore_agent, save_checkpoint
from component_workflow import DEFAULT_REGISTRIES, plan_interface, apply_plan, validate_plan, build_interface
from opponentPolicies.ppo.build import load_registry
from opponents import load_opponents, OpponentPolicy
from starter_vs_starter_ppo import load_ppo, EXAMPLE_DIR
from macro_warmup import MacroWarmup
from training_design import upgrade_layout, DEFAULT_PROJECTION_WIDTH


def request_path(checkpoint):
    control=checkpoint_path(checkpoint).with_suffix('.trainer.json')
    if control.exists():
        return Path(json.loads(control.read_text())['request_file'])
    return checkpoint_path(checkpoint).with_suffix('.swap-request.json')


def metadata_for(payload, agent, plan, warmup):
    # save_checkpoint replaces all neural/optimizer/RNG fields with current state.
    metadata = dict(payload)
    metadata.update(feature_names=list(agent.active_feature_ids), macro_names=list(agent.macro_ids),
                    training_interface=plan['config'],
                    actor_interface=dict(feature_extractors=plan['config']['feature_extractors'],
                                         output_macros=plan['config']['canonical_macros']),
                    macro_warmup=warmup.state_dict())
    # CPU preparation must not carry an old GPU RNG snapshot into a later resume.
    metadata.pop('cuda_rng_states', None)
    metadata.pop('mps_rng_state', None)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    listing = commands.add_parser('list', help='list registered ports and their channels/actions')
    listing.add_argument('--registry', action='append', type=Path, default=[])
    status = commands.add_parser('status', help='show queued request, result and saved warmup countdown')
    status.add_argument('--checkpoint', type=Path, default=EXAMPLE_DIR/'Checkpoints/latest.pt')
    for name in ('request', 'prepare'):
        sub = commands.add_parser(name, help='queue a swap in the running trainer' if name=='request' else 'prepare a separate checkpoint for a stopped trainer')
        sub.add_argument('--checkpoint', type=Path, default=EXAMPLE_DIR/'Checkpoints/latest.pt')
        sub.add_argument('--feature-extractors', nargs='+')
        sub.add_argument('--critic-feature-extractors', nargs='+', help='critic ports, or auto to follow actor/starter fields')
        sub.add_argument('--output-macros', nargs='+')
        sub.add_argument('--registry', action='append', type=Path, default=[])
        sub.add_argument('--freeze-updates', type=int, default=2)
        sub.add_argument('--dry-run', action='store_true', help='print the plan without building, queuing or saving')
        if name=='prepare':
            sub.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'list':
        registry = load_registry([*DEFAULT_REGISTRIES, *args.registry])
        for group, entries in registry.items():
            print(group + ':')
            for name, port in entries.items():
                print(f"  {name}: {', '.join(port.get('feature_names',port.get('macro_names',[])))}")
        return
    payload = load_checkpoint(args.checkpoint)
    path = request_path(args.checkpoint)
    if args.command == 'status':
        print('Saved episode:',payload.get('completed_episodes'),'PPO update:',payload.get('policy_updates'))
        print('Warmup:',json.dumps(payload.get('macro_warmup',{})))
        control=checkpoint_path(args.checkpoint).with_suffix('.trainer.json')
        if control.exists():
            from artifacts import running
            trainer=json.loads(control.read_text())
            print('Trainer:',json.dumps(dict(trainer,running=running(trainer['pid']))))
        for candidate in (path,path.with_suffix('.processing.json'),path.with_suffix('.result.json')):
            if candidate.exists(): print(candidate.name + ':',candidate.read_text().strip())
        return
    if args.freeze_updates < 0: parser.error('--freeze-updates must be nonnegative')
    previous = plan_interface(payload)
    if payload.get('training_interface',{}).get('port_revisions'):
        previous['config']['port_revisions']=payload['training_interface']['port_revisions']
    plan = plan_interface(payload,args.feature_extractors,args.output_macros,args.registry,
                          critic_feature_extractors=args.critic_feature_extractors)
    agent, buffer = restore_agent(payload,load_ppo(),'cpu',{})
    validate_plan(agent,plan,args.freeze_updates)
    print('Active macros:',', '.join(plan['active_macros']))
    print('Active features:',', '.join(plan['active_features']))
    print('Critic features:',', '.join(plan['critic_features']))
    print('Freeze:',args.freeze_updates,'successful PPO updates')
    if args.dry_run: return
    if args.command == 'request':
        if path.exists() or path.with_suffix('.processing.json').exists():
            parser.error('a swap is already queued or being applied; inspect status first')
        directory = payload.get('run_config',{}).get('opponents_dir',EXAMPLE_DIR/'opponentPolicies')
        policies = load_opponents(directory)
        config = payload.get('run_config',{})
        policies = [p for p in policies if p.strength>0] if config.get('sample_opponents') else [p for p in policies if p.name==config.get('opponent_policy','starter')]
        # Make the requested implementation buildable before it reaches the trainer.
        build_interface(plan,policies)
        request = dict(request_id=uuid.uuid4().hex,feature_extractors=plan['config']['feature_extractors'],
                       critic_feature_extractors=plan['config'].get('critic_feature_extractors',['auto']),
                       output_macros=plan['config']['output_macros'],registry_paths=plan['config']['registry_paths'],
                       freeze_updates=args.freeze_updates)
        path.parent.mkdir(parents=True,exist_ok=True)
        # Exclusive create prevents concurrent requests from replacing each other.
        temporary=path.with_name(path.name+'.'+request['request_id']+'.tmp')
        try:
            temporary.write_text(json.dumps(request,indent=2)+'\n')
            os.link(temporary,path)
        finally:
            temporary.unlink(missing_ok=True)
        print('Queued:',path)
        print('The updated trainer applies this between completed games; check with the status command.')
        return
    output = checkpoint_path(args.output)
    if output.resolve()==checkpoint_path(args.checkpoint).resolve() or output.exists():
        parser.error('--output must be a new file, separate from the source checkpoint')
    build_interface(plan,[OpponentPolicy('starter',0,1)])
    warmup = MacroWarmup(agent,**payload['macro_warmup']) if payload.get('macro_warmup',{}).get('remaining',0) else None
    if buffer is not None and len(buffer):
        threshold=agent.n_steps
        try:
            agent.n_steps=len(buffer)
            if not agent.train_step(buffer).succeeded: raise ValueError('pending rollouts were not consumed')
        finally: agent.n_steps=threshold
        payload['policy_updates']=payload.get('policy_updates',0)+1
        if warmup: warmup.after_update()
    if warmup: warmup.finish()
    warmup=apply_plan(agent,plan,args.freeze_updates,previous)
    upgrade_layout(agent,None,plan['critic_features'],DEFAULT_PROJECTION_WIDTH,
                   old_critic_features=('skip','recall','enemy_target','camp_target','has_gems','bank_available','bank_target','farm_available','farm_target'))
    if agent.enable_critic_input_projector():
        print('Initialized normalized/projected critic; actor and its Adam state retained')
    save_checkpoint(output,agent,None,metadata_for(payload,agent,plan,warmup))
    print('Prepared:',output,'(source checkpoint unchanged)')


if __name__=='__main__':
    main()
