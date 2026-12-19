from pathlib import Path
HERE=Path(__file__).resolve().parent
def main():
 s=(HERE/"launch_r9_seed.sh").read_text(encoding="utf-8")
 r=(HERE/"r5.py").read_text(encoding="utf-8")
 assert '"r9"' in s and "physical_devices(info, 2)" in s
 assert 'os.chdir("/root/work/filestorage/datasets/exp002-countdown-v0.6")' in s
 assert 'rng=dict(streams=streams)' in r and 'normalization=normalization' in r
 print("PASS R9 split launcher and RNG receipt checks")
if __name__=="__main__": main()
