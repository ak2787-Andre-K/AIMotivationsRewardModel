"""Editable defaults for the macro PPO actor's registered live components."""
import json
from pathlib import Path


DEFAULT_COMPONENTS_CONFIG = Path(__file__).resolve().with_name('policy_components.json')
_LIST_FIELDS = ('feature_extractors', 'critic_feature_extractors', 'output_macros', 'registry_paths')


def load_components_config(path):
    path = Path(path).expanduser().resolve()
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise ValueError(f'cannot read policy components config {path}: {error}') from error
    if not isinstance(data, dict):
        raise ValueError('policy components config must be a JSON object')
    unknown = set(data) - {'schema_version', *_LIST_FIELDS}
    if unknown:
        raise ValueError(f'unknown policy components config fields: {sorted(unknown)}')
    if type(data.get('schema_version')) is not int or data['schema_version'] != 1:
        raise ValueError('policy components config requires schema_version: 1')
    for field in ('feature_extractors', 'output_macros'):
        if field not in data:
            raise ValueError(f'policy components config requires {field}')
    result = {}
    for field in _LIST_FIELDS:
        values = data.get(field, ['auto'] if field == 'critic_feature_extractors' else [])
        if (not isinstance(values, list) or any(not isinstance(v, str) or not v.strip() for v in values)
                or len(set(values)) != len(values) or (field != 'registry_paths' and not values)):
            raise ValueError(f'{field} must be a list of distinct nonempty strings')
        result[field] = list(values)
    # Registry paths in a config are relative to that file, never the shell cwd.
    result['registry_paths'] = [str((path.parent / value).resolve())
                                for value in result['registry_paths']]
    for value in result['registry_paths']:
        if not Path(value).is_file():
            raise ValueError(f'policy component registry does not exist: {value}')
    return result


def resolve_component_selection(*, payload=None, config_path=DEFAULT_COMPONENTS_CONFIG,
                                apply_config=False, feature_extractors=None,
                                critic_feature_extractors=None, output_macros=None,
                                registry_paths=()):
    """CLI selectors override JSON; ordinary resumes preserve saved selections.

    Passing --components-config explicitly opts a resumed policy into applying
    that file via the trainer's existing schema/optimizer migration workflow.
    """
    use_config = payload is None or apply_config
    config = load_components_config(config_path) if use_config else {}
    result = {key: value if value is not None else config.get(key)
              for key, value in (('feature_extractors', feature_extractors),
                                 ('critic_feature_extractors', critic_feature_extractors),
                                 ('output_macros', output_macros))}
    result['registry_paths'] = list(dict.fromkeys([*config.get('registry_paths', []),
                                                 *map(str, registry_paths)]))
    result['source'] = str(Path(config_path).expanduser().resolve()) if use_config else 'checkpoint'
    return result
