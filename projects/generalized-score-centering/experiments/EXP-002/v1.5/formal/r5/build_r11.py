from pathlib import Path
import argparse, json
HERE=Path(__file__).resolve().parent
source=(HERE/"build_r5.py").read_text(encoding="utf-8")
source=source.replace('HERE / "launch_r5.sh"', 'HERE / "launch_r11_seed.sh"')
source=source.replace('revision="r5"', 'revision="r11"')
source=source.replace('if output is not None and (repo / ".git").exists():', 'if False:')
ns={"__file__":str(HERE/"build_r5.py"),"__name__":"build_r11_impl"}
exec(compile(source,str(HERE/"build_r5.py"),"exec"),ns)
p=argparse.ArgumentParser()
g=p.add_mutually_exclusive_group(required=True)
g.add_argument("--output",type=Path)
g.add_argument("--check",action="store_true")
a=p.parse_args()
print(json.dumps(ns["build"](a.output),sort_keys=True))
