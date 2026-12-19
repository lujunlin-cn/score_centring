"""Static checks for the split-seed R7 launcher and pair override."""
from pathlib import Path


HERE = Path(__file__).resolve().parent


def main():
    launcher = (HERE / "launch_r7_seed.sh").read_text(encoding="utf-8")
    runner = (HERE / "r5.py").read_text(encoding="utf-8")
    assert 'manifest["revision"] != "r7"' in launcher
    assert "physical_devices(info, 2)" in launcher
    assert 'GSC_R5_LOGICAL_PAIR", "0,1"' in launcher
    assert "GSC_R5_LOGICAL_PAIR" in runner
    assert "if pair != \"0,1\":" in runner
    assert "r5.py\"), seed, *sys.argv[3:]" in launcher
    print("PASS R7 split launcher static checks")


if __name__ == "__main__":
    main()
