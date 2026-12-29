import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import score_rolling_shutter as rsc


class ScoreRollingShutterTest(unittest.TestCase):
    def test_split_horizontal_triptych_returns_three_equal_crops(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "concat.png"
            image = Image.new("RGB", (9, 2))
            for x in range(3):
                for y in range(2):
                    image.putpixel((x, y), (255, 0, 0))
            for x in range(3, 6):
                for y in range(2):
                    image.putpixel((x, y), (0, 255, 0))
            for x in range(6, 9):
                for y in range(2):
                    image.putpixel((x, y), (0, 0, 255))
            image.save(path)

            crops = rsc.split_horizontal_triptych(path)

            self.assertEqual(crops.input_image.size, (3, 2))
            self.assertEqual(crops.yang_image.size, (3, 2))
            self.assertEqual(crops.ours_image.size, (3, 2))
            self.assertGreater(crops.input_image.getpixel((1, 1))[0], 200)
            self.assertGreater(crops.yang_image.getpixel((1, 1))[1], 200)
            self.assertGreater(crops.ours_image.getpixel((1, 1))[2], 200)

    def test_compute_overall_score_uses_rsc_weights(self):
        scores = {
            "rs_suppression": 8,
            "geometry_structure": 6,
            "content_preservation": 4,
            "artifact_control": 10,
            "naturalness": 2,
        }

        overall = rsc.compute_overall_score(scores)

        self.assertAlmostEqual(overall, 6.4)

    def test_build_request_payload_contains_only_input_and_one_method_output(self):
        triptych = rsc.TriptychImages(
            input_image=Image.new("RGB", (2, 2), (255, 0, 0)),
            yang_image=Image.new("RGB", (2, 2), (0, 255, 0)),
            ours_image=Image.new("RGB", (2, 2), (0, 0, 255)),
        )

        payload = rsc.build_request_payload(
            pair_id="RE_frame-1",
            method="yang",
            triptych=triptych,
            model="gpt-5.4",
            detail="low",
            response_format="none",
            max_output_tokens=100,
            reasoning_effort="none",
        )

        content = payload["input"][1]["content"]
        image_items = [item for item in content if item["type"] == "input_image"]
        text = "\n".join(item["text"] for item in content if item["type"] == "input_text")
        self.assertEqual(len(image_items), 2)
        self.assertIn("YANG output", text)
        self.assertNotIn("OURS output", text)

    def test_normalize_comparison_record_computes_delta_and_winner_from_independent_results(self):
        yang_result = {
            "pair_id": "RE_frame-1",
            "method": "yang",
            "scores": {
                "rs_suppression": 4,
                "geometry_structure": 4,
                "content_preservation": 8,
                "artifact_control": 5,
                "naturalness": 5,
            },
            "rationale": "still skewed",
            "failure_modes": ["residual_rs_distortion"],
            "confidence": 8,
        }
        ours_result = {
            "pair_id": "RE_frame-1",
            "method": "ours",
            "scores": {
                "rs_suppression": 8,
                "geometry_structure": 7,
                "content_preservation": 8,
                "artifact_control": 7,
                "naturalness": 7,
            },
            "rationale": "straighter",
            "failure_modes": ["none"],
            "confidence": 8,
        }

        record = rsc.normalize_comparison_record(
            pair_id="RE_frame-1",
            concat_path=Path("RS_Yang_Ours/RE_frame-1.jpg"),
            method_results={"yang": yang_result, "ours": ours_result},
        )

        self.assertEqual(record["scoring_mode"], "independent_pairwise")
        self.assertEqual(record["winner"], "ours")
        self.assertGreater(record["delta_ours_minus_yang"], 0)
        self.assertIn("overall", record["scores"]["yang"])
        self.assertIn("overall", record["scores"]["ours"])

    def test_normalize_pair_record_matches_rectangle_like_shape(self):
        parsed = {
            "pair_id": "RE_frame-1",
            "method": "ours",
            "scores": {
                "rs_suppression": 8,
                "geometry_structure": 7,
                "content_preservation": 8,
                "artifact_control": 7,
                "naturalness": 7,
            },
            "rationale": "straighter geometry with minor crop",
            "failure_modes": ["content_loss_or_crop"],
            "confidence": 8,
        }

        record = rsc.normalize_pair_record(
            pair_id="RE_frame-1",
            concat_path=Path("RS_Yang_Ours/RE_frame-1.jpg"),
            method="ours",
            parsed=parsed,
        )

        self.assertEqual(record["pair_id"], "RE_frame-1")
        self.assertEqual(record["method"], "ours")
        self.assertIn("input_path", record)
        self.assertIn("output_path", record)
        self.assertIn("overall", record["scores"])
        self.assertEqual(record["rationale"], "straighter geometry with minor crop")

    def test_extract_response_json_reuses_responses_output_text(self):
        response = {
            "output": [
                {
                    "content": [
                        {
                            "type": "output_text",
                            "text": json.dumps({"winner": "tie"}),
                        }
                    ]
                }
            ]
        }

        parsed = rsc.extract_response_json(response)

        self.assertEqual(parsed["winner"], "tie")

    def test_sample_concat_paths_uses_random_sample_instead_of_prefix(self):
        paths = [Path(f"frame-{index}.jpg") for index in range(10)]

        class ReverseSampler:
            def sample(self, population, k):
                return list(reversed(population))[:k]

        selected = rsc.sample_concat_paths(paths, limit=3, rng=ReverseSampler())

        self.assertEqual([path.name for path in selected], ["frame-7.jpg", "frame-8.jpg", "frame-9.jpg"])
        self.assertNotEqual(selected, paths[:3])

    def test_load_sample_manifest_reuses_previous_limit_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [root / f"frame-{index}.jpg" for index in range(5)]
            for path in paths:
                path.write_bytes(b"image")
            manifest = root / "sample_manifest.txt"
            manifest.write_text("frame-3.jpg\nframe-1.jpg\n", encoding="utf-8")

            selected = rsc.load_sample_manifest(manifest, root)

            self.assertEqual([path.name for path in selected], ["frame-3.jpg", "frame-1.jpg"])


class ScoringModeTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.inputs = self.root / "triptychs"
        self.inputs.mkdir()
        image = Image.new("RGB", (3, 1))
        image.putdata([(255, 0, 0), (0, 255, 0), (0, 0, 255)])
        image.save(self.inputs / "scene.png")
        self.run_dir = self.root / "results"
        self.args = [str(self.inputs), "--save-dir", str(self.run_dir)]
        self.scores = {"yang": dict.fromkeys(rsc.SCORE_FIELDS, 5), "ours": dict.fromkeys(rsc.SCORE_FIELDS, 5)}
        self.scores["ours"]["geometry_structure"] = 6
        # The weighted difference is exactly the tie threshold. Keep the model vote separately.
        self.joint = {
            "pair_id": "scene", "scores": self.scores, "winner": "ours", "preference_margin": 1,
            "rationale": {"yang": "a", "ours": "b", "comparison": "c"},
            "failure_modes": {"yang": ["none"], "ours": ["none"]}, "confidence": 8,
        }

    def run_offline(self, options, responses):
        with patch.object(rsc, "load_provider", return_value=("test", "https://example.invalid", "")), \
                patch.object(rsc, "post_json", side_effect=responses) as send, redirect_stdout(io.StringIO()):
            self.assertEqual(rsc.main(self.args + options), 0)
        return [c.kwargs["payload"] for c in send.call_args_list]

    def test_default_uses_one_joint_request_in_triptych_order(self):
        self.assertEqual(getattr(rsc.parse_args(self.args), "scoring_mode", None), "joint")
        payload, = self.run_offline([], [{"output_parsed": self.joint}])
        content = payload["input"][1]["content"]
        images = [item["image_url"] for item in content if item["type"] == "input_image"]
        tiles = rsc.split_horizontal_triptych(self.inputs / "scene.png")
        self.assertEqual(images, [rsc.image_to_png_data_url(im)
                                  for im in (tiles.input_image, tiles.yang_image, tiles.ours_image)])
        prompt = payload["input"][0]["content"][0]["text"]
        self.assertIn("against the other output", prompt)
        self.assertEqual((self.run_dir / "rubric_prompt.txt").read_text(), prompt + "\n")
        schema = payload["text"]["format"]["schema"]
        self.assertEqual(schema["properties"]["scores"]["required"], ["yang", "ours"])
        record = json.loads((self.run_dir / "pair_scores.jsonl").read_text())
        self.assertEqual(record["winner"], "tie")
        self.assertEqual(record["model_winner"], "ours")
        self.assertEqual(record["scores"]["ours"]["overall"], 5.25)
        summary = json.loads((self.run_dir / "summary.json").read_text())
        self.assertEqual(summary["config"]["scoring_mode"], "joint")
        self.assertEqual(summary["methods"]["ours"]["overall"]["mean"], 5.25)
        self.assertEqual(summary["num_complete_comparisons"], 1)
        with (self.run_dir / "pair_scores.csv").open() as scores:
            row, = csv.DictReader(scores)
        self.assertEqual(row["ours_geometry_structure"], "6")
        self.assertEqual(row["yang_geometry_structure"], "5")
        self.assertTrue((self.run_dir / "raw_responses/scene.json").is_file())
        self.assertEqual(self.run_offline(["--resume"], []), [])

    def test_independent_mode_preserves_one_request_per_output(self):
        self.assertTrue(hasattr(rsc.parse_args(self.args), "scoring_mode"))
        responses = [{"output_parsed": {"pair_id": "scene", "method": m, "scores": self.scores[m]}}
                     for m in rsc.METHODS]
        payloads = self.run_offline(["--scoring-mode", "independent"], responses)
        self.assertEqual(len(payloads), 2)
        for method, payload in zip(rsc.METHODS, payloads):
            content = payload["input"][1]["content"]
            self.assertEqual(sum(c["type"] == "input_image" for c in content), 2)
            self.assertIn("Do not compare", payload["input"][0]["content"][0]["text"])
            self.assertTrue((self.run_dir / "raw_responses" / f"scene_{method}.json").is_file())
        self.assertTrue((self.run_dir / "comparison_pairs.csv").exists())
        summary = json.loads((self.run_dir / "summary.json").read_text())
        self.assertEqual(summary["num_scored_pairs"], 2)
        self.assertEqual(summary["num_complete_comparisons"], 1)
        self.assertEqual(summary["config"]["scoring_mode"], "independent_pairwise")
        self.assertEqual(self.run_offline(["--scoring-mode", "independent", "--resume"], []), [])

    def test_mode_mismatch_cannot_overwrite_a_completed_run(self):
        self.run_dir.mkdir()
        saved = self.run_dir / "pair_scores.jsonl"
        old = json.dumps(rsc.normalize_pair_record(
            "scene", self.inputs / "scene.png", "yang", {"scores": self.scores["yang"]}
        ))
        saved.write_text(old + "\n")
        with self.assertRaisesRegex(SystemExit, "scoring mode"):
            self.run_offline(["--resume", "--dry-run"], [])
        self.assertEqual(saved.read_text(), old + "\n")

    def test_joint_requires_both_scores_for_the_expected_image(self):
        for problem, message in (({"pair_id": "other"}, "pair_id"),
                                 ({"scores": {"yang": self.scores["yang"]}}, "ours")):
            with self.subTest(problem=problem), self.assertRaisesRegex(ValueError, message):
                self.run_offline([], [{"output_parsed": {**self.joint, **problem}}])
        self.assertFalse((self.run_dir / "pair_scores.jsonl").exists())

    def test_dry_run_cannot_clear_existing_scores(self):
        self.run_offline([], [{"output_parsed": self.joint}])
        path = self.run_dir / "pair_scores.jsonl"
        original = path.read_text()
        with self.assertRaisesRegex(SystemExit, "--resume"):
            self.run_offline(["--dry-run"], [])
        self.assertEqual(path.read_text(), original)

    def test_manifest_only_selects_images_in_the_triptych_directory(self):
        Image.new("RGB", (3, 1)).save(self.root / "other.png")
        manifest = self.root / "frames.txt"
        manifest.write_text("../other.png\n")
        with self.assertRaisesRegex(SystemExit, "manifest"):
            self.run_offline(["--sample-manifest", str(manifest), "--dry-run"], [])

    def test_fractional_rating_is_rejected(self):
        self.scores["ours"]["geometry_structure"] = 6.9
        with self.assertRaisesRegex(ValueError, "integer"):
            self.run_offline([], [{"output_parsed": self.joint}])

    def test_manifest_selects_exact_inputs_without_resampling(self):
        self.assertTrue(hasattr(rsc.parse_args(self.args), "sample_manifest"))
        manifest = self.root / "frames.txt"
        manifest.write_text("scene.png\n")
        Image.new("RGB", (6, 1)).save(self.inputs / "extra.png")
        self.run_offline(["--sample-manifest", str(manifest), "--dry-run"], [])
        self.assertEqual((self.run_dir / "sample_manifest.txt").read_text(), "scene.png\n")
        summary = json.loads((self.run_dir / "summary.json").read_text())
        self.assertEqual(summary["config"]["num_triptychs"], 1)


if __name__ == "__main__":
    unittest.main()
