# results/

Empty in git by design: `.gitignore` keeps everything here except this file, so
a clone carries the code that produces the numbers, not the numbers themselves.

Every script under `scripts/` creates its own subdirectory here. Re-running a
script overwrites its own previous output in place, so copy a directory aside
first if you want to compare two runs.

[`../docs/PAPER_MAP.md`](../docs/PAPER_MAP.md) maps each manuscript table and
figure to the script that writes it and the artefact it lands in, and gives the
order the scripts have to run in where one consumes another's output.
