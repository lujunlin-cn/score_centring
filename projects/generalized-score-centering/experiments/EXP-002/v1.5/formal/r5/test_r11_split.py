from pathlib import Path
HERE=Path(__file__).resolve().parent
def main():
 s=(HERE/"launch_r11_seed.sh").read_text(encoding="utf-8")
 r=(HERE/"r5.py").read_text(encoding="utf-8")
 assert '"r11"' in s and "physical_devices(info, 2)" in s
 assert 'normalization_error=[[float(value) for value in row] for row in row_error]' in r
 print("PASS R11 split launcher and normalization receipt checks")
if __name__=="__main__": main()
