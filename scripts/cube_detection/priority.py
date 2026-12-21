"""Install a curated follow-up batch in the annotation studio."""

import json

from scripts.occlusion.frames import FRAMES
from scripts.occlusion.masks import get

from .sample import DATA, ROOT

# Visually reviewed on the original camera images. Reasons guide review and
# are deliberately separate from labels. Validation episodes stay held out.
CASES = (
    (70, 62, "right_wrist", "Both cubes close together"),
    (42, 127, "right_wrist", "Green partly clipped beside red"),
    (24, 46, "right_wrist", "Green at the top of the image"),
    (65, 91, "right_wrist", "Both cubes in view"),
    (77, 69, "right_wrist", "Oblique green cube with dark face"),
    (24, 217, "left_wrist", "Green close to the camera"),
    (64, 321, "left_wrist", "Green partly behind a finger"),
    (59, 342, "left_wrist", "Dark green face after release"),
    (94, 302, "left_wrist", "Tilted green cube shown from the side"),
    (92, 242, "left_wrist", "Tiny green fragment at the image edge"),
    (59, 342, "front", "Same event as the dark left-wrist view"),
    (64, 233, "front", "Small green patch near the gripper"),
    (94, 217, "front", "Finger crossing the green cube"),
    (62, 114, "right_wrist", "Oblique green cube with printed face"),
    (85, 48, "right_wrist", "Green with bright and dark faces"),
    (10, 140, "right_wrist", "Red and green close in projection"),
    (35, 102, "right_wrist", "Green above foreground red cube"),
    (95, 89, "right_wrist", "Green at right edge beside red"),
    (59, 0, "right_wrist", "Check for false detections in empty view"),
    (64, 0, "right_wrist", "Check for false detections near fingers"),
    (59, 0, "left_wrist", "Check for false detections in empty view"),
    (24, 241, "front", "Green held close to the gripper"),
    (94, 189, "front", "Check whether the gripper fully hides green"),
    (64, 124, "front", "Unobstructed green for comparison"),
    (51, 78, "right_wrist", "Validation example with clipped green"),
    (81, 60, "right_wrist", "Validation example with green in shadow"),
    (36, 63, "right_wrist", "Validation example with red and green"),
    (76, 97, "right_wrist", "Validation example with both cube faces visible"),
    (21, 215, "left_wrist", "Validation example close to the fingers"),
    (31, 326, "left_wrist", "Validation example at an oblique angle"),
    (86, 235, "left_wrist", "Validation example with partial visibility"),
    (96, 150, "front", "Validation example near finger occlusion"),
)


def install():
    file = DATA / "manifest.json"
    manifest = json.loads(file.read_text())
    rows = {row["id"]: row for row in manifest["rows"]}
    assert len(rows) == len(manifest["rows"])
    for rank, (episode, frame, camera, reason) in enumerate(CASES, 1):
        identifier = f"sort-{episode}-{frame}-{camera}"
        assert episode % 5 != 3 and not get("sort", episode, camera)[frame][0], identifier
        archived = FRAMES / f"{identifier}.jpg"
        if not archived.is_file():
            archived = ROOT / "runs/stereo/failures" / f"{episode}-{frame}-{camera}.png"
        assert archived.is_file(), identifier
        row = rows.setdefault(identifier, {
            "id": identifier, "task": "sort", "episode": episode, "frame": frame,
            "camera": camera, "split": "validation" if episode % 5 == 1 else "development",
            "source": str(archived.relative_to(ROOT)), "cubes": ["red", "green"],
            "reason": "Targeted follow-up",
        })
        row.update(priority_rank=rank, priority_reason=reason)
    manifest["rows"] = list(rows.values())
    temporary = file.with_suffix(".priority.tmp")
    temporary.write_text(json.dumps(manifest))
    temporary.replace(file)


if __name__ == "__main__":
    install()
