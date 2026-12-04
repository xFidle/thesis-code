from pathlib import Path

from ingest import scan


def test_scan_labels_by_top_folder_and_keys_by_bucket_path(tmp_path: Path) -> None:
    root = tmp_path / "real"
    for rel in ["b/x/0.jpg", "a/1.PNG", "a/2.jpeg", "a/samples.jsonl", "loose.jpg"]:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).touch()

    assert [(img.label, img.key) for img in scan(root)] == [
        ("a", "dataset/real/a/1.PNG"),
        ("a", "dataset/real/a/2.jpeg"),
        ("b", "dataset/real/b/x/0.jpg"),
    ]
