from typer.testing import CliRunner

from turntable_scanner.cli import app


def test_help_lists_all_top_level_commands() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    for command_name in (
        "capture",
        "select-views",
        "segment",
        "reconstruct",
        "generate-cad",
        "validate",
        "run-pipeline",
    ):
        assert command_name in result.stdout
