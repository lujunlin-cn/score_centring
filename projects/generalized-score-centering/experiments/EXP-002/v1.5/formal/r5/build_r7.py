"""Build the split-seed R7 release from the R5 builder with a 2-card launcher."""
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
source = (HERE / "build_r5.py").read_text(encoding="utf-8")
source = source.replace('HERE / "launch_r5.sh"', 'HERE / "launch_r7_seed.sh"')
source = source.replace('revision="r5"', 'revision="r7"')
source = source.replace('if output is not None and (repo / ".git").exists():', 'if False:')
source = source.replace('R5 release', 'R7 release')
source = source.replace('build a flat, content-checked EXP-002 v1.5 A32 release',
                        'build a flat, content-checked EXP-002 v1.5 split-seed R7 release')
namespace = {"__file__": str(HERE / "build_r5.py"), "__name__": "build_r7_impl"}
exec(compile(source, str(HERE / "build_r5.py"), "exec"), namespace)

if __name__ == "__main__":
    namespace["__name__"] = "__main__"
    namespace["argparse"].ArgumentParser
    import argparse, json
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path)
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    print(json.dumps(namespace["build"](args.output), sort_keys=True))
