import parametrize_tests.yaml_sweep_parser
import yaml


def test_parse(config_dir):
    cases = parametrize_tests.yaml_sweep_parser.parse(config_dir / "yaml_sweep_parser.yaml")
    with open(config_dir / "yaml_sweep_parser_expected.yaml") as file:
        expected = yaml.safe_load(file)
    assert cases == expected
