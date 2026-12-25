import unittest
from tempfile import NamedTemporaryFile

import transcription_service as svc
from cohere_engine import Recognition, joined_pieces, language_code, language_label, split_mixed_words
from transcript import (
    build_sentence_timestamps,
    format_result,
    glossary,
    split_sentences,
    subtitles,
)


class TestTranscriptionOptions(unittest.TestCase):
    def test_default_options_keep_json_mode(self):
        options = svc.normalize_transcription_options()

        self.assertEqual(options.response_format, "json")
        self.assertEqual(options.timestamp_granularities, ())
        self.assertFalse(options.return_sentence_timestamps)

    def test_sentence_granularity_requires_verbose_json(self):
        with self.assertRaisesRegex(svc.InputValidationError, "response_format=verbose_json"):
            svc.normalize_transcription_options(
                response_format="json",
                timestamp_granularities=["sentence"],
            )

    def test_segment_alias_maps_to_sentence(self):
        options = svc.normalize_transcription_options(
            response_format="verbose_json",
            timestamp_granularities=["segment,sentence"],
        )

        self.assertEqual(options.timestamp_granularities, ("sentence",))
        self.assertTrue(options.return_sentence_timestamps)

    def test_word_granularity(self):
        opts = svc.normalize_transcription_options("verbose_json", ["word", "segment"])
        self.assertEqual(opts.timestamp_granularities, ("word", "sentence"))

    def test_unknown_response_format_is_rejected(self):
        with self.assertRaisesRegex(svc.InputValidationError, "response_format"):
            svc.normalize_transcription_options(response_format="pdf")


class TestSentenceTimestamps(unittest.TestCase):
    def test_chinese_sentence_timestamps(self):
        sentences = build_sentence_timestamps(
            "第一句。第二句！",
            [
                {"text": "第", "start_time": 0.0, "end_time": 0.1},
                {"text": "一", "start_time": 0.1, "end_time": 0.2},
                {"text": "句", "start_time": 0.2, "end_time": 0.5},
                {"text": "第", "start_time": 0.7, "end_time": 0.8},
                {"text": "二", "start_time": 0.8, "end_time": 0.9},
                {"text": "句", "start_time": 0.9, "end_time": 1.2},
            ],
            duration=1.4,
        )

        self.assertEqual(
            sentences,
            [
                {"id": 0, "text": "第一句。", "start": 0.0, "end": 0.5},
                {"id": 1, "text": "第二句！", "start": 0.7, "end": 1.2},
            ],
        )

    def test_english_sentence_timestamps(self):
        sentences = build_sentence_timestamps(
            "Hello, world. Next sentence.",
            [
                {"text": "Hello", "start_time": 0.0, "end_time": 0.3},
                {"text": "world", "start_time": 0.35, "end_time": 0.8},
                {"text": "Next", "start_time": 1.0, "end_time": 1.2},
                {"text": "sentence", "start_time": 1.25, "end_time": 1.8},
            ],
            duration=2.0,
        )

        self.assertEqual(sentences[0]["text"], "Hello, world.")
        self.assertEqual(sentences[0]["start"], 0.0)
        self.assertEqual(sentences[0]["end"], 0.8)
        self.assertEqual(sentences[1]["text"], "Next sentence.")
        self.assertEqual(sentences[1]["start"], 1.0)
        self.assertEqual(sentences[1]["end"], 1.8)

    def test_decimal_period_does_not_split_sentence(self):
        sentences = build_sentence_timestamps(
            "增速是5.5%。继续看。",
            [
                {"text": "增", "start_time": 0.0, "end_time": 0.1},
                {"text": "速", "start_time": 0.1, "end_time": 0.2},
                {"text": "是", "start_time": 0.2, "end_time": 0.3},
                {"text": "5", "start_time": 0.3, "end_time": 0.35},
                {"text": "5", "start_time": 0.36, "end_time": 0.4},
                {"text": "继", "start_time": 0.7, "end_time": 0.8},
                {"text": "续", "start_time": 0.8, "end_time": 1.0},
                {"text": "看", "start_time": 1.0, "end_time": 1.2},
            ],
            duration=1.4,
        )

        self.assertEqual([item["text"] for item in sentences], ["增速是5.5%。", "继续看。"])

    def test_missing_alignment_is_not_fabricated(self):
        sentences = build_sentence_timestamps("没有对齐。", [], duration=2.0)

        self.assertEqual(sentences, [{"id": 0, "text": "没有对齐。", "start": None, "end": None}])


class TestPromptContext(unittest.TestCase):
    def test_prompt_terms_file_ignores_comments_and_duplicates(self):
        with NamedTemporaryFile("w+", encoding="utf-8") as f:
            f.write("# comment\n\nDCF\nDCF\n财务洗澡\n")
            f.flush()

            self.assertEqual(svc._load_prompt_terms(f.name), ("DCF", "财务洗澡"))

    def test_glossary_applies_only_matching_terms_and_explicit_aliases(self):
        result = Recognition("openai 和 g d p，财务 洗澡。旧名。", 2)
        opts = svc.normalize_transcription_options()
        terms = glossary("OpenAI,旧名=>新名,不存在", svc.DEFAULT_TERMS)
        out = format_result(result, "zh", opts, terms, True)
        self.assertEqual(out["text"], "OpenAI 和 GDP，财务洗澡。新名。")
        self.assertGreater(len(svc.DEFAULT_TERMS), 120)

    def test_ordinary_english_is_preserved(self):
        text = "My mom likes the beta and alpha versions. ADRevenue"
        out = format_result(
            Recognition(text, 1),
            "en",
            svc.normalize_transcription_options(),
            glossary(None, svc.DEFAULT_TERMS),
            True,
        )
        self.assertEqual(out["text"], text)

    def test_bad_mapping(self):
        with self.assertRaises(ValueError):
            glossary("bad=>", ())


class TestModelIntegration(unittest.TestCase):
    def test_mixed_chunk_does_not_treat_several_sentences_as_a_word(self):
        class Tokenizer:
            def tokenize(self, text):
                return list(text)

            def convert_tokens_to_string(self, tokens):
                return tokens[0]

        text = "cloud computing 开始。结束。"
        words = split_mixed_words(Tokenizer(), text.split())
        self.assertEqual(words[:2], ["cloud", "computing"])
        self.assertEqual(words[2:], list("开始。结束。"))
        times = [dict(text=w, start=i, end=i + 0.75) for i, w in enumerate(words)]
        spans = build_sentence_timestamps(text, times)
        self.assertEqual([(x["start"], x["end"]) for x in spans], [(0, 3.75), (5, 6.75)])
        self.assertEqual(language_label("AI 芯片与计算平台的技术进展 GPU", None), "Chinese")
        self.assertEqual(language_label("AI 芯片与计算平台的技术进展 GPU", "en"), "English")

    def test_utf8_pieces_remain_individual_han_characters(self):
        class Tokenizer:
            def tokenize(self, text):
                return ["<0x%02X>" % x for x in "芯泡沫".encode()] + ["片"]

            def convert_tokens_to_string(self, tokens):
                return tokens[0]

        self.assertEqual(joined_pieces(Tokenizer(), "芯泡沫片"), list("芯泡沫片"))

    def test_domains_initials_and_abbreviations(self):
        text = "Dr. Lee saw the U.S. economy. Visit FederalReserve.gov/shed. 增长1.2%。"
        self.assertEqual(
            list(split_sentences(text)),
            ["Dr. Lee saw the U.S. economy.", "Visit FederalReserve.gov/shed.", "增长1.2%。"],
        )

    def test_native_word_intervals_and_partial(self):
        rec = Recognition(
            "Hello. Missing. World.",
            8,
            [{"text": "Hello", "start": 0.1, "end": 1.0}, {"text": "World", "start": 6.1, "end": 6.8}],
        )
        opts = svc.normalize_transcription_options("verbose_json", ["word", "sentence"])
        out = format_result(rec, "en", opts, glossary(None, ()), False)
        self.assertEqual(out["words"][1]["word"], "World")
        self.assertEqual([s["start"] for s in out["sentences"]], [0.1, None, 6.1])
        self.assertIn("alignment_warnings", out)
        with self.assertRaises(ValueError):
            subtitles(out, "vtt")

    def test_preserve_supplied_text(self):
        rec = Recognition("二零二五年", 1, [dict(text="二零二五年", start=0, end=1)])
        opts = svc.normalize_transcription_options("verbose_json", transcript=rec.text)
        out = format_result(rec, "zh", opts, glossary(None, ()), True)
        self.assertEqual(out["text"], rec.text)
        self.assertEqual(out["sentences"][0]["text"], rec.text)
        self.assertIn("00:00:00,000 --> 00:00:01,000", subtitles(out, "srt"))
        self.assertIn("WEBVTT\n\n00:00:00.000", subtitles(out, "vtt"))

    def test_language_and_modes(self):
        for key in ("中文", "zh-TW", "zh_CN", "Chinese"):
            self.assertEqual(language_code(key), "zh")
        self.assertIsNone(language_code("auto"))
        with self.assertRaises(ValueError):
            language_code("unsupported")
        with self.assertRaises(svc.InputValidationError):
            svc.normalize_transcription_options(transcript_mode="freeform")
        self.assertTrue(svc.normalize_transcription_options("srt").return_sentence_timestamps)

    def test_real_seam_phrases_are_not_deduplicated(self):
        for text in (
            "AI已经开始。",
            "input costs that go into crude",
            "the new Congress",
            "pro cyclical acceleration",
        ):
            res = format_result(
                Recognition(text, 1), "zh", svc.normalize_transcription_options(), glossary(None, ()), False
            )
            self.assertEqual(res["text"], text)


if __name__ == "__main__":
    unittest.main()
