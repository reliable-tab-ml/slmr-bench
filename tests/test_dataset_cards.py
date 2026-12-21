from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from slmr_bench import stage02
from slmr_bench.status import CellStatus


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "protocol"
CARDS = ROOT / "dataset_cards"
TEXT = CARDS / "text"


def _finished_run_index():
    """The dataset index as a finished run writes it: every source complete."""

    index = stage02.dataset_index_frame(PROTOCOL, None)
    index["status"] = CellStatus.COMPLETE.value
    index["blocked_external_reason"] = None
    return index


class DatasetCardTests(unittest.TestCase):
    def test_every_task_has_a_text_file(self) -> None:
        index = stage02.dataset_index_frame(PROTOCOL, None)
        names = sorted(path.name for path in TEXT.glob("*"))
        self.assertEqual(names, sorted(f"{task}.md" for task in index["task_id"]))
        self.assertEqual(len(names), 22)

    def test_shipped_cards_are_what_the_code_writes(self) -> None:
        shipped = {path.name: path.read_text(encoding="utf-8") for path in CARDS.glob("*.md")}
        with tempfile.TemporaryDirectory() as directory:
            written = stage02.write_dataset_cards(
                _finished_run_index(),
                directory,
                stage02.dataset_source_locators(PROTOCOL),
            )
            generated = {path.name: path.read_text(encoding="utf-8") for path in written}
        self.assertEqual(sorted(generated), sorted(shipped))
        self.assertEqual(len(generated), 22)
        for name, text in generated.items():
            self.assertEqual(text, shipped[name], name)

    def test_text_carries_both_sections(self) -> None:
        for path in sorted(TEXT.glob("*.md")):
            text = path.read_text(encoding="utf-8")
            self.assertTrue(text.startswith("## Task documentation\n"), path.name)
            self.assertEqual(text.count("## Source, citation, and license"), 1, path.name)
            for label in (
                "- **Label as stated by the provider:**",
                "- **Why selective label observation is plausible:**",
                "- **What is not claimed:**",
                "- **Source:**",
                "- **License:**",
            ):
                self.assertEqual(text.count(label), 1, f"{path.name}: {label}")
            self.assertTrue(text.endswith("\n"), path.name)

    def test_a_task_without_text_gets_the_registry_values_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            empty = Path(directory) / "no-text"
            empty.mkdir()
            written = stage02.write_dataset_cards(
                _finished_run_index(),
                Path(directory) / "cards",
                stage02.dataset_source_locators(PROTOCOL),
                text_root=empty,
            )
            texts = [path.read_text(encoding="utf-8") for path in written]
        self.assertEqual(len(texts), 22)
        for text in texts:
            self.assertNotIn("## Task documentation", text)
            self.assertTrue(text.endswith("restricted source data.\n"))


if __name__ == "__main__":
    unittest.main()
