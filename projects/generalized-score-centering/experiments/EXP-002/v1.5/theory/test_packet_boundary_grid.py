"""Grid regression for packet-boundary connectivity and certificate formula."""
from packet_boundary import certificate

def main():
    checked = 0
    for n in range(3, 11):
        for m in range(2, 13):
            row = certificate(n, m)
            assert row["augmented_rank"] == row["restricted_rank"] + 1
            assert row["bias_quadratic_coefficient"]
            checked += 1
    print(f"PASS packet-boundary grid n=3..10,m=2..12 cases={checked}")

if __name__ == "__main__":
    main()
