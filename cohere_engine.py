"""Local Cohere Transcribe 2 inference. Only a worker imports the ML stack."""

import os
import re
import subprocess
from dataclasses import dataclass, field

MODEL_NAME = "CohereLabs/cohere-transcribe-2.0"
MODEL_COMMIT = "e7a14c47621a0b2f905fe22e42f601ac0e218201"
LANGUAGES = dict(
    zip(
        "ar de el en es fr it ja ko nl pl pt vi zh".split(),
        "Arabic German Greek English Spanish French Italian Japanese Korean Dutch Polish Portuguese Vietnamese Chinese".split(),
        strict=True,
    )
)
_ALIASES = {v.lower(): k for k, v in LANGUAGES.items()}
_ALIASES.update({"中文": "zh", "英文": "en", "日语": "ja", "韩语": "ko"})
_HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_KANA = re.compile(r"[\u3041-\u3096\u30a1-\u30fa]")


def language_code(value):
    name = (value or "").strip().lower().replace("_", "-")
    if name in ("", "auto"):
        return None
    code = _ALIASES.get(name, name.split("-", 1)[0])
    if code not in LANGUAGES:
        raise ValueError("Unsupported language. Use auto or " + ", ".join(LANGUAGES))
    return code


def language_label(text, code):
    if code:
        return LANGUAGES[code]
    # Automatic-mode generation returns no language token identifying the speech.
    if not text.strip():
        return None
    # A transcript with many Latin technical terms can confuse the statistical
    # estimator. Use a script majority only when there is enough text.
    han = len(_HAN.findall(text))
    if han >= 6 and 2 * han > sum(c.isalpha() for c in text):
        if not _KANA.search(text) and not re.search(r"[\uac00-\ud7af]", text):
            return "Chinese"
    from langdetect import DetectorFactory, LangDetectException, detect_langs

    DetectorFactory.seed = 0
    try:
        best = detect_langs(text)[0]
        if best.prob >= 0.75:
            return LANGUAGES.get(best.lang.split("-")[0])
    except LangDetectException:
        pass
    return None


def joined_pieces(tokenizer, text):
    """Transformers 5.27.0 decodes byte-fallback tokens individually in zh/ja."""
    words, buf = [], bytearray()
    for piece in tokenizer.tokenize(text):
        byte = re.fullmatch(r"<0x([0-9A-Fa-f]{2})>", piece)
        if byte:
            buf.append(int(byte[1], 16))
            continue
        if buf:
            words.extend(buf.decode("utf-8"))
            buf.clear()
        words.append(tokenizer.convert_tokens_to_string([piece]))
    if buf:
        words.extend(buf.decode("utf-8"))
    return words


def split_mixed_words(tokenizer, words):
    """A mostly English chunk may also contain unspaced Chinese or Japanese sentences."""
    expanded = []
    for word in words:
        if _HAN.search(word) or _KANA.search(word):
            expanded.extend(joined_pieces(tokenizer, word))
        else:
            expanded.append(word)
    return expanded


def decode_audio(path):
    import imageio_ffmpeg
    import numpy as np

    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-nostdin",
        "-v",
        "error",
        "-protocol_whitelist",
        "file,pipe",
        "-i",
        path,
        "-vn",
        "-map",
        "0:a:0",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "s16le",
        "pipe:1",
    ]
    result = subprocess.run(command, capture_output=True)
    if result.returncode or not result.stdout:
        raise ValueError("No decodable audio stream in the uploaded file.")
    return np.frombuffer(result.stdout, dtype="<i2").astype("float32") / 32768


@dataclass
class Recognition:
    text: str
    duration: float
    items: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def add_times(result, alignment, offset):
    if alignment["alignment_error"]:
        result.warnings.append(alignment["alignment_error"])
    if alignment["unaligned_words"]:
        result.warnings.append(f"{len(alignment['unaligned_words'])} unaligned tokens")
    for token in alignment["chunks"]:
        start, end = token["timestamp"]
        start, end = round(offset + start, 3), round(offset + end, 3)
        if start < 0 or end <= start or start >= result.duration:
            result.warnings.append("Invalid token interval")
            continue
        result.items.append({"text": token["text"], "start": start, "end": min(end, result.duration)})


class CohereEngine:
    def __init__(self, model_id, revision, device, dtype, batch_size):
        from transformers import AutoModelForSpeechSeq2Seq
        from transformers.models.cohere_asr_v2.processing_cohere_asr_v2 import (
            CohereAsrV2Processor,
        )

        class Processor(CohereAsrV2Processor):
            def _split_words(self, text, no_space):
                if no_space:
                    return joined_pieces(self.tokenizer, text)
                return split_mixed_words(self.tokenizer, super()._split_words(text, no_space))

        from pathlib import Path

        from huggingface_hub import snapshot_download

        if os.path.isdir(model_id):
            source = model_id
        else:
            files = [
                "config.json",
                "generation_config.json",
                "model.safetensors",
                "processor_config.json",
                "tokenizer*.json",
                "special_tokens_map.json",
                "chat_template.jinja",
                "alignment_tokenizer/*.json",
            ]
            # Resolve a complete, pinned snapshot locally so the auxiliary tokenizer
            # is read from its own subfolder, including when HF is offline.
            from huggingface_hub.errors import LocalEntryNotFoundError

            source = None
            if revision and re.fullmatch(r"[a-f0-9]{40}", revision):
                try:
                    source = snapshot_download(model_id, revision=revision, local_files_only=True)
                except LocalEntryNotFoundError:
                    pass
            if not source or not all(list(Path(source).glob(name)) for name in files):
                source = snapshot_download(model_id, revision=revision, allow_patterns=files)
        self.processor = Processor.from_pretrained(source, local_files_only=True)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            source, dtype=dtype, local_files_only=True
        ).eval()
        if self.model.config.model_type != "cohere_asr_v2":
            raise ValueError("Expected cohere_asr_v2")
        blank = self.processor.alignment_tokenizer.convert_tokens_to_ids(self.processor.word_start_token)
        if blank != self.model.config.alignment_head_config.vocab_size - 1:
            raise ValueError("Alignment tokenizer does not match the CTC head")
        self.model.to(device)
        self.batch_size = batch_size

    def recognize(self, path, language, mode, timestamps, transcript=None):
        import torch

        audio = decode_audio(path)
        with torch.inference_mode():
            result = Recognition("", round(len(audio) / 16000, 3))
            # Silence and tiny clips must not generate a decoder continuation.
            if len(audio) < 512 or not audio.any():
                if transcript is not None:
                    raise ValueError("Cannot align a transcript to empty or silent audio.")
                return result
            inputs = self.processor.apply_transcription_request(
                audio, language=language, transcript_mode=mode
            )
            if transcript is not None:
                return self._align_transcript(inputs, language, transcript, result)
            return self._generate(inputs, language, timestamps, result)

    def _batches(self, inputs):
        for start in range(0, len(inputs["audio_chunk_index"]), self.batch_size):
            s = slice(start, start + self.batch_size)
            yield {
                key: (
                    v[s].to(self.model.device, dtype=self.model.dtype if v.is_floating_point() else v.dtype)
                    if hasattr(v, "is_floating_point")
                    else v[s]
                )
                for key, v in inputs.items()
            }

    def _generate(self, inputs, language, timestamps, result):
        import torch

        proc = self.processor
        rows = []
        offset_frames = 0
        hop = proc.feature_extractor.hop_length / proc.feature_extractor.sampling_rate
        for batch in self._batches(inputs):
            output = self.model.generate(**batch, return_alignment_logits=timestamps, do_sample=False)
            tokens = (output.sequences if timestamps else output).cpu()
            if not (tokens == self.model.config.eos_token_id).any(dim=1).all():
                raise RuntimeError("A transcription chunk exceeded the decoder limit.")
            rows.extend(tokens)
            if timestamps:
                # Align each row before the next batch. Never concatenate the entire
                # recording's CTC logits on the GPU. Accumulate integer frame offsets.
                parts = proc.decode(tokens, skip_special_tokens=True)
                times = proc.align_word_timestamps(
                    parts, output.alignment_logits, batch["attention_mask"], language=language
                )
                lengths = batch["attention_mask"].sum(-1).tolist()
                for entry, frames in zip(times, lengths, strict=True):
                    add_times(result, entry, offset_frames * hop)
                    offset_frames += int(frames)
            del output
        ids = torch.nn.utils.rnn.pad_sequence(
            rows, batch_first=True, padding_value=self.model.config.pad_token_id
        )
        result.text = proc.decode(
            ids, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"]
        )[0]
        return result

    def _align_transcript(self, inputs, language, text, result):
        """Use both native heads and CTC across chunks. No text generation."""
        import torch
        from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import (
            CohereAsrV2AlignmentLogits,
        )

        cfg = self.model.config.alignment_head_config
        layers = [cfg.word_timestamp_layer + 1, cfg.word_boundary_layer + 1]
        logits = {"word_timestamp_logits": [], "word_boundary_logits": []}
        for batch in self._batches(inputs):
            features, mask = batch["input_features"], batch["attention_mask"]
            encoder = self.model.model.encoder(features, attention_mask=mask, output_hidden_states=layers)
            heads = self.model.get_alignment_logits(encoder, features, mask)
            for key, values in logits.items():
                values.append(getattr(heads, key).cpu())
            del heads, encoder
        combined = CohereAsrV2AlignmentLogits(**{k: torch.cat(v) for k, v in logits.items()})
        logits.clear()
        aligned = self.processor.align_word_timestamps(
            [text],
            combined,
            inputs["attention_mask"],
            language=language,
            audio_chunk_index=inputs["audio_chunk_index"],
        )[0]
        result.text = text
        add_times(result, aligned, 0)
        return result
