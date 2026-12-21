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
            "ARM_LIMITS.md",
            "arm_limits.py",
            "arm_limits.toml",
            "calibrate.sh",
            "calibrate_arm.sh",
            "ta_arm.py",
            "roll_fit.py",
            "jaw_outline.npz",
            "stationary.py",
            "home_front.json",
            "target.pdf",
            "CALIBRATION.md",
            "requirements.txt",
            "README.md",
        ):
            archive.write(HERE / name, f"mt06_b/{name}")
        archive.write(HERE.parents[1] / "guidance/track1_robot_console/scripts/joint_units.py",
                      "mt06_b/joint_units.py")
        for name in (*DIGESTS, "README.md"):
            archive.write(RELEASE / name, f"mt06_b/mt06/{name}")
    print(output)


if __name__ == "__main__":
    main()
