# Design rules

## Paths live next to the file that names them

Never hardcode a home directory, a user profile, a drive letter, a sibling checkout, or any other machine path. That includes `~/OcsCompress/runs`, `C:\Users\...`, and `D:\...`.

A path recorded in a checkpoint or a capabilities file is relative to that file. An absolute path left by a training machine is not opened. The file of that name is read from the same directory. Weights that do not belong in git are fetched by that repository's pull command into its own tree. This module does not read another checkout and does not read `runs/full`.
