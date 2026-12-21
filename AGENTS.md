# Design rules

## Paths live next to the file that names them

Never hardcode a home directory, a user profile, a drive letter, a sibling checkout, or any other machine path. That includes `~/OcsCompress/runs`, `C:\Users\...`, and `D:\...`.

A path recorded in a checkpoint, a capabilities file, or a default is relative to the file that names it, or relative to this repository. An absolute path left by a training machine is not opened. The file of that name is read from beside the checkpoint. If a file is required, it is committed and published with the repository that ships it. A missing file is a missing file.
