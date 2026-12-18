import runpy,sys
sys.argv=['check_receipts14.py','--root','/root/work/filestorage/ckpt/exp002-v14-retry2/development/RUN-003','--release','/root/work/hajimi2026/releases/gsc14-7f8a90178d68','--phase','development','--tokenizer','/root/work/filestorage/models/Qwen3-0.6B/tokenizer.json','--out','/root/work/filestorage/hajimi2026/exp002-v14-release-7f8a901/verify003']
runpy.run_path('/root/work/filestorage/hajimi2026/exp002-v14-release-7f8a901/verify-checker.py',run_name='__main__')
