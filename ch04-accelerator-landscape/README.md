# Chapter 04. The accelerator landscape

Runnable examples for this chapter.

Every listing here is pinned and expected to run as printed.
When an engine or driver moves under it, the fix lands here first and the
change is recorded in `../appendix/`.

## Listings

Every measured number in chapter 4 comes from one command in [`01_main-chapter-code/measure/`](01_main-chapter-code/measure/), whose README holds the full table, the pins and what each flag does. The committed `results/` files are the runs the chapter prints.

| Chapter section | Command | Machine | The book's run |
|---|---|---|---|
| 4.1, the DGX Spark beside the L4 | `python run.py m02` | DGX Spark | `results/m02.json` |
| 4.2, the 2 attention backends | `python run.py m05` | AMD Instinct MI350X | `results/m05.json`, `results/m05-2026-11-27.json` |
| 4.5, layers in host memory | `python run.py m01` | rented NVIDIA L4 | `results/m01.json` |
| 4.6, the locked SM clock | `sudo -v && python run.py m07` | DGX Spark | `results/m07.json` |
| 4.7, output tokens per dollar | `python run.py m04` | none | `results/m04.json` |

Each runs from `01_main-chapter-code/measure/`, and `--dry-run` prints every command without a GPU. The baseline every chapter compares against comes from the [mini session](../examples/mini-session/), chapter 2's fixture.
