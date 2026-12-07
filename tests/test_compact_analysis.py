"""Compact (c1) representation: lossless round trip + tolerant expansion."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from figure_analysis.analysis_settings import AnalysisSettings  # noqa: E402
from figure_analysis.analyzer import (  # noqa: E402
    analysis_to_dataset_dict,
    build_analysis_request,
    post_validate,
)
from figure_analysis.compact import (  # noqa: E402
    COMPACT_SYSTEM_PROMPT,
    MAX_PEAKS_PER_CURVE,
    build_compact_user_prompt,
    compact_json_schema,
    compress_payload,
    context_mentions_lattice_or_profile,
    expand_compact,
)
from figure_analysis.prompts import SYSTEM_PROMPT  # noqa: E402
from figure_analysis.schemas import (  # noqa: E402
    FigureAnalysisPayload,
    FigureAnalysisResult,
    LatticeParameters,
    XrdCurve,
)


def _rich_payload() -> FigureAnalysisPayload:
    return FigureAnalysisPayload(
        is_xrd=True,
        sample="NCM811",
        x_min=10.0,
        x_max=80.0,
        curves=[
            XrdCurve(
                condition="700 °C",
                peak_positions=[18.7, 36.6, 44.4],
                phases=["layered R-3m"],
                peak_width="broad",
                composition=["LiNi0.8Co0.1Mn0.1O2"],
                space_group=["R-3m"],
                fwhm=0.21,
                lattice_parameters=[
                    LatticeParameters(phase="NCM", a_A=2.87, c_A=14.2, space_group="R-3m")
                ],
                profile_function="Pseudo-Voigt",
            ),
            XrdCurve(condition="900 °C", peak_positions=[18.8, 44.5], peak_width="narrow"),
            XrdCurve(),  # unlabeled curve with nothing extracted must survive
        ],
        trends=["peaks sharpen with temperature"],
        composition=["LiOH"],
        space_group=["P21/m"],
        fwhm=0.3,
        lattice_parameters=[LatticeParameters(phase="LiOH", a_A=3.55)],
        profile_function="Gaussian",
    )


def _dataset(payload: FigureAnalysisPayload) -> dict | None:
    result = FigureAnalysisResult.model_validate(payload.model_dump())
    return analysis_to_dataset_dict(post_validate(result))


class CompactRoundTripTests(unittest.TestCase):
    def test_round_trip_is_lossless_for_dataset_output(self) -> None:
        payload = _rich_payload()
        compact = compress_payload(payload)
        # Survives JSON serialisation exactly like a model response would.
        restored = expand_compact(json.loads(json.dumps(compact)))
        self.assertEqual(_dataset(restored), _dataset(payload))

    def test_empty_fields_are_omitted(self) -> None:
        compact = compress_payload(
            FigureAnalysisPayload(is_xrd=True, curves=[XrdCurve(peak_positions=[30.1])])
        )
        self.assertEqual(compact, {"x": 1, "c": [{"p": [30.1]}]})

    def test_non_xrd(self) -> None:
        self.assertEqual(compress_payload(FigureAnalysisPayload(is_xrd=False)), {"x": 0})
        self.assertFalse(expand_compact({"x": 0, "c": [{"p": [1]}]}).is_xrd)
        self.assertIsNone(_dataset(expand_compact({"x": 0})))

    def test_compact_is_shorter_than_baseline(self) -> None:
        payload = _rich_payload()
        baseline = json.dumps(payload.model_dump(), indent=2)
        compact = json.dumps(compress_payload(payload), separators=(",", ":"))
        self.assertLess(len(compact), 0.5 * len(baseline))


class TolerantExpansionTests(unittest.TestCase):
    def test_accepts_baseline_long_keys(self) -> None:
        long_form = _rich_payload().model_dump()
        self.assertEqual(_dataset(expand_compact(long_form)), _dataset(_rich_payload()))

    def test_coerces_messy_values(self) -> None:
        raw = {
            "x": "true",
            "s": "  ",
            "r": ["80", "10°"],  # reversed + string units
            "c": {"l": "as-made", "p": "28.4°, 33.1, 47.5", "w": "b", "ph": "anatase"},
            "t": "one trend",
            "fw": "0.25°",
        }
        out = expand_compact(raw)
        self.assertTrue(out.is_xrd)
        self.assertIsNone(out.sample)
        self.assertEqual((out.x_min, out.x_max), (10.0, 80.0))
        self.assertEqual(len(out.curves), 1)
        self.assertEqual(out.curves[0].peak_positions, [28.4, 33.1, 47.5])
        self.assertEqual(out.curves[0].peak_width, "broad")
        self.assertEqual(out.curves[0].phases, ["anatase"])
        self.assertEqual(out.trends, ["one trend"])
        self.assertEqual(out.fwhm, 0.25)

    def test_drops_non_numeric_peaks_and_non_dict_curves(self) -> None:
        out = expand_compact({"x": 1, "c": [{"p": [12.0, "n/a", None, True, "31"]}, "junk"]})
        self.assertEqual(out.curves[0].peak_positions, [12.0, 31.0])
        self.assertEqual(len(out.curves), 1)

    def test_peak_dicts_accepted(self) -> None:
        out = expand_compact({"x": 1, "curves": [{"peaks": [{"position_2theta": 25.3}]}]})
        self.assertEqual(out.curves[0].peak_positions, [25.3])

    def test_post_validate_still_filters_out_of_range(self) -> None:
        out = expand_compact({"x": 1, "r": [20, 40], "c": [{"p": [10, 25.33, 25.4, 39]}]})
        result = post_validate(FigureAnalysisResult.model_validate(out.model_dump()))
        self.assertEqual(result.curves[0].peak_positions, [25.3, 39.0])

    def test_rejects_non_object(self) -> None:
        with self.assertRaises(TypeError):
            expand_compact(["x", 1])  # type: ignore[arg-type]


class CompactSchemaAndPromptTests(unittest.TestCase):
    def test_schema_bounds_and_optional_keys(self) -> None:
        schema = compact_json_schema()
        self.assertEqual(schema["required"], ["x"])
        curve = schema["properties"]["c"]["items"]
        self.assertEqual(curve["properties"]["p"]["maxItems"], MAX_PEAKS_PER_CURVE)
        self.assertNotIn("maxItems", compact_json_schema(bounded=False)["properties"]["c"])

    def test_compress_output_conforms_to_schema_keys(self) -> None:
        schema = compact_json_schema()
        compact = compress_payload(_rich_payload())
        self.assertTrue(set(compact) <= set(schema["properties"]))
        curve_keys = set(schema["properties"]["c"]["items"]["properties"])
        for curve in compact["c"]:
            self.assertTrue(set(curve) <= curve_keys)

    def test_prompt_mentions_all_keys_and_example_parses(self) -> None:
        for key in ("x:", "s:", "r:", "c:", "t:", "lp item"):
            self.assertIn(key, COMPACT_SYSTEM_PROMPT)
        example = COMPACT_SYSTEM_PROMPT.split("EXAMPLE\n", 1)[1].strip()
        parsed = json.loads(example)
        self.assertTrue(expand_compact(parsed).is_xrd)

    def test_user_prompt_contains_context(self) -> None:
        prompt = build_compact_user_prompt(
            caption="Fig 2. XRD of TiO2", text="Rietveld refinement gave a = 3.78 Å",
            figure_number=2,
        )
        self.assertIn("Figure 2.", prompt)
        self.assertIn("XRD of TiO2", prompt)
        self.assertIn("Rietveld", prompt)
        self.assertNotIn("no lattice parameters", prompt)
        bare = build_compact_user_prompt(caption="Fig 1. XRD")
        self.assertIn("no lattice parameters", bare)

    def test_lattice_detector(self) -> None:
        self.assertTrue(context_mentions_lattice_or_profile("fitted with a pseudo-Voigt"))
        self.assertTrue(context_mentions_lattice_or_profile("a = 5.43 Å"))
        self.assertFalse(context_mentions_lattice_or_profile("XRD patterns of samples"))


class AnalysisRequestTests(unittest.TestCase):
    def test_baseline_request_is_unchanged(self) -> None:
        req = build_analysis_request(AnalysisSettings(), caption="c", figure_number=1)
        self.assertEqual(req["system"], SYSTEM_PROMPT)
        self.assertIsNone(req["options"])
        self.assertIsNone(req["parse"])

    def test_compact_request(self) -> None:
        settings = AnalysisSettings.resolve("optimized")
        req = build_analysis_request(settings, caption="c")
        self.assertEqual(req["system"], COMPACT_SYSTEM_PROMPT)
        self.assertFalse(req["options"].embed_schema_in_prompt)
        self.assertEqual(req["options"].max_tokens, settings.max_tokens)
        self.assertIs(req["parse"], expand_compact)

    def test_json_schema_mode_attaches_schema(self) -> None:
        settings = AnalysisSettings.resolve("optimized", response_format="json_schema")
        req = build_analysis_request(settings)
        self.assertEqual(req["options"].json_schema, compact_json_schema())


if __name__ == "__main__":
    unittest.main()
