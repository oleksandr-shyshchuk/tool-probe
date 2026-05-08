"""Download and validate all datasets for tool-probe.

Usage:
    python scripts/download_data.py [--skip-bfcl]
"""

import argparse
import subprocess
from pathlib import Path

from datasets import load_dataset
from rich.console import Console

console = Console()
DATA_DIR = Path("data/raw")


def download_xlam():
    """Download xLAM function calling 60k dataset."""
    dest = DATA_DIR / "xlam"
    if dest.exists():
        console.print("[yellow]xLAM already exists, skipping.[/yellow]")
        return

    console.print("[bold]Downloading xLAM-60k...[/bold]")
    ds = load_dataset("Salesforce/xlam-function-calling-60k", split="train")
    ds.save_to_disk(str(dest))
    console.print(f"[green]xLAM: {len(ds)} samples saved to {dest}[/green]")

    # Quick schema check
    sample = ds[0]
    console.print(f"  Columns: {list(sample.keys())}")


def download_glaive():
    """Download Glaive function calling v2 dataset."""
    dest = DATA_DIR / "glaive"
    if dest.exists():
        console.print("[yellow]Glaive already exists, skipping.[/yellow]")
        return

    console.print("[bold]Downloading Glaive v2...[/bold]")
    ds = load_dataset("glaiveai/glaive-function-calling-v2", split="train")
    ds.save_to_disk(str(dest))
    console.print(f"[green]Glaive: {len(ds)} samples saved to {dest}[/green]")

    sample = ds[0]
    console.print(f"  Columns: {list(sample.keys())}")


def download_bfcl():
    """Clone BFCL repo for evaluation data.

    Note: clones --depth 1 from upstream master with no commit pin.
    For exact reproduction of the numbers in docs/results.md, record
    the upstream commit (`git -C data/raw/gorilla rev-parse HEAD`) and
    pin to it before re-extracting hidden states.
    """
    dest = DATA_DIR / "gorilla"
    if dest.exists():
        console.print("[yellow]BFCL/gorilla already exists, skipping.[/yellow]")
        return

    console.print("[bold]Cloning BFCL (gorilla) repo...[/bold]")
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/ShishirPatil/gorilla.git", str(dest)],
        check=True,
    )
    rev = subprocess.run(
        ["git", "-C", str(dest), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    bfcl_data = dest / "berkeley-function-call-leaderboard"
    console.print(f"[green]BFCL cloned at commit {rev}. Eval data at {bfcl_data}[/green]")
    console.print("  [dim](record this commit to pin reproduction)[/dim]")


def validate():
    """Print summary of downloaded data."""
    console.print("\n[bold]Data validation:[/bold]")
    for name in ["xlam", "glaive", "gorilla"]:
        path = DATA_DIR / name
        if path.exists():
            console.print(f"  [green]✓[/green] {name}: {path}")
        else:
            console.print(f"  [red]✗[/red] {name}: MISSING")


def main():
    parser = argparse.ArgumentParser(description="Download tool-probe datasets")
    parser.add_argument("--skip-bfcl", action="store_true", help="Skip BFCL repo clone")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    download_xlam()
    download_glaive()
    if not args.skip_bfcl:
        download_bfcl()

    validate()


if __name__ == "__main__":
    main()
