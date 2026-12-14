import ast
import json
import textwrap
from pathlib import Path

import pytest

from ray_on_aml._ray_args import (
    build_ray_start_config,
    parse_ray_start_args,
    ray_start_head_command,
    ray_start_worker_command,
)


def test_ray_start_args_preserve_shell_metacharacters_as_data():
    malicious_argument = "--temp-dir=$(touch${IFS}/tmp/ray-on-aml-pwned)"

    assert parse_ray_start_args(malicious_argument) == [malicious_argument]
    assert ray_start_head_command(malicious_argument) == [
        "ray",
        "start",
        "--head",
        "--port=6379",
        malicious_argument,
    ]
    assert ray_start_worker_command("127.0.0.1", malicious_argument) == [
        "ray",
        "start",
        "--address=127.0.0.1:6379",
        malicious_argument,
    ]


def test_ray_start_args_respect_quoted_whitespace():
    assert parse_ray_start_args("--temp-dir './ray output'") == [
        "--temp-dir",
        "./ray output",
    ]


def test_ray_start_args_reject_unmatched_quotes():
    with pytest.raises(ValueError):
        parse_ray_start_args("--temp-dir 'unfinished")


def test_json_config_cannot_turn_ray_args_into_generated_python():
    malicious_argument = "');__import__('os').system('id');#"
    config = build_ray_start_config(
        60,
        "MASTER_ADDR",
        "WORLD_RANK",
        '"{}"'.format(malicious_argument),
        "",
    )
    config = json.loads(json.dumps(config))

    assert config["ray_start_head_args"] == [malicious_argument]
    assert ast.literal_eval(repr(config["ray_start_head_args"])) == [malicious_argument]


def test_generated_ray_job_script_is_valid_python():
    core_path = Path(__file__).parents[1] / "src" / "ray_on_aml" / "core.py"
    module = ast.parse(core_path.read_text(encoding="utf-8"))
    ray_class = next(node for node in module.body if isinstance(node, ast.ClassDef))
    interactive_method = next(
        node for node in ray_class.body
        if isinstance(node, ast.FunctionDef) and node.name == "getRayInteractive"
    )
    assignment = next(
        node for node in interactive_method.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "source_file_content"
            for target in node.targets
        )
    )
    generated_source = ast.literal_eval(assignment.value)

    compile(textwrap.dedent(generated_source), "<generated-ray-job>", "exec")
