"""Install the held-out Sort batch for green visibility and lighting review."""

import json

from .sample import DATA, ROOT

# These are sampling notes, not annotations. The cohort was selected by
# inspecting the original images without either detector's predictions.
CASES = (
    (18, 256, "front", "visibility", "Gripper over the right side of the table"),
    (93, 230, "left_wrist", "lighting", "First view of the lighting transition"),
    (93, 258, "left_wrist", "lighting", "Second view of the lighting transition"),
    (13, 145, "right_wrist", "visibility", "Close red face next to a bright patch"),
    (48, 120, "right_wrist", "lighting", "Bright exposure and an image-edge crop"),
    (3, 204, "left_wrist", "visibility", "Tape crossing under the gripper"),
    (13, 188, "front", "lighting", "Low contrast near the gripper"),
    (23, 228, "front", "visibility", "Gripper crossing the center of the table"),
    (38, 260, "left_wrist", "lighting", "Deep shadow near the bottom edge"),
    (48, 128, "right_wrist", "visibility", "Red face against a bright background"),
    (48, 254, "left_wrist", "lighting", "Sharp shadow across one face"),
    (43, 125, "left_wrist", "visibility", "Gripper tip and soft table shadow"),
    (58, 287, "front", "lighting", "Low contrast at the side of the gripper"),
    (58, 263, "front", "visibility", "Wrist camera and cable over the table"),
    (8, 260, "left_wrist", "lighting", "Bright reflection on a lower face"),
    (53, 277, "right_wrist", "visibility", "Vertical tape and gripper shadow"),
    (28, 177, "right_wrist", "lighting", "Bright side of the taped area"),
    (78, 79, "front", "visibility", "Arm and cable occupy the center"),
    (58, 315, "left_wrist", "lighting", "Bright strip beside a dark face"),
    (33, 135, "left_wrist", "visibility", "Tape and gripper at the table edge"),
    (63, 211, "left_wrist", "lighting", "Dark face below a broad shadow"),
    (83, 102, "right_wrist", "visibility", "Red face beneath the gripper shadow"),
    (88, 229, "front", "lighting", "Narrow area beside the gripper in shadow"),
    (98, 147, "front", "visibility", "Wrist camera obscures the pickup area"),
)


def install():
    path = DATA / "manifest.json"
    manifest = json.loads(path.read_text())
    rows = {row["id"]: row for row in manifest["rows"]}
    if len(rows) != len(manifest["rows"]):
        raise ValueError("Manifest contains duplicate frames")
    for rank, (episode, frame, camera, group, note) in enumerate(CASES, 1):
        identifier = f"sort-{episode}-{frame}-{camera}"
        row = rows[identifier]
        if row["split"] != "evaluation" or not (ROOT / row["source"]).is_file():
            raise ValueError(f"{identifier} needs an original evaluation frame")
        row.update(evaluation_rank=rank, evaluation_group=group, evaluation_note=note)

    temporary = path.with_suffix(".evaluation.tmp")
    temporary.write_text(json.dumps(manifest), encoding="utf-8")
    temporary.replace(path)


if __name__ == "__main__":
    install()
