from pathlib import Path
import tarfile
root=Path('/root/work/filestorage/ckpt/exp002-v14-retry2/development/RUN-003')
out=Path('/root/work/filestorage/hajimi2026/exp002-v14-release-7f8a901/run003_evidence.tar.gz')
with tarfile.open(out,'w:gz',compresslevel=3) as t:
    t.add(root,arcname='RUN-003')
    t.add('/root/work/filestorage/hajimi2026/exp002-v14-release-7f8a901/verify003',arcname='verify003')
print(out,out.stat().st_size)
