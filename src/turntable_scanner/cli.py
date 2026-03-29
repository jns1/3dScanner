from __future__ import annotations

import typer


app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.command("capture")
def capture() -> None:
    typer.echo("capture not implemented")


@app.command("select-views")
def select_views() -> None:
    typer.echo("select-views not implemented")


@app.command("segment")
def segment() -> None:
    typer.echo("segment not implemented")


@app.command("reconstruct")
def reconstruct() -> None:
    typer.echo("reconstruct not implemented")


@app.command("generate-cad")
def generate_cad() -> None:
    typer.echo("generate-cad not implemented")


@app.command("validate")
def validate() -> None:
    typer.echo("validate not implemented")


@app.command("run-pipeline")
def run_pipeline() -> None:
    typer.echo("run-pipeline not implemented")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
