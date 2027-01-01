# Benchmarks

The 8 domains of the [IPC 2023 Learning Track benchmarks](https://github.com/ipc2023-learning/benchmarks), commit
19d6a8a, copied byte for byte (each directory's `SOURCE.txt` gives its origin). They are not covered by this
repository's licence: credit and terms are those of the source, which has no licence file at that commit.

`train/` = `training/easy`, `test-easy/` = `testing/easy`, `test-medium/` = `testing/medium`, with `domain.pddl` one
level up. Gaps in the task numbering (childsnack p25; floortile p42–p43; spanner p15–p17, p19–p23, p27, p39) are in
the upstream sets too.

Training uses all tasks of each `train/` dir (99 blocksworld, 98 childsnack, 99 ferry, 97 floortile, 99 miconic,
99 satellite, 89 spanner, 99 transport; 779 in all). Evaluation uses the 30 tasks of `test-easy/` (in-distribution)
and `test-medium/` (out-of-distribution).
