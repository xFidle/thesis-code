from pathlib import Path

from ingest import scan

from microservice.database.schema import ImageType


def test_scan_labels_by_top_folder_and_keys_by_bucket_path(tmp_path: Path) -> None:
    root = tmp_path / "real"
    for rel in ["b/x/0.jpg", "a/1.PNG", "a/2.jpeg", "a/samples.jsonl", "loose.jpg"]:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).touch()

    assert [(img.label, img.key) for img in scan(root, ImageType.GALLERY)] == [
        ("a", "gallery/real/a/1.PNG"),
        ("a", "gallery/real/a/2.jpeg"),
        ("b", "gallery/real/b/x/0.jpg"),
    ]
