"""Bundle the policy separately from the original TA console."""

from zipfile import ZipFile

from dummy_eval import DIGESTS, HERE, RELEASE, verify_release


def main():
    verify_release()
    output = HERE.parents[1] / "runs/mt06_b.zip"
    with ZipFile(output, "w") as archive:
        for name in (
            "dummy_eval.py",
            "calibrate.py",
            "target.pdf",
            "CALIBRATION.md",
            "requirements.txt",
            "README.md",
        ):
            archive.write(HERE / name, f"mt06_b/{name}")
        for name in (*DIGESTS, "README.md"):
            archive.write(RELEASE / name, f"mt06_b/mt06/{name}")
    print(output)


if __name__ == "__main__":
    main()
