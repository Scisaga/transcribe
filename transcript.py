"""Text formatting and conversion of native timing spans to public API results."""

import bisect
import html
import math
import re
import unicodedata
from functools import lru_cache

from cohere_engine import language_label
from text_normalize import normalize_zh_numbers


def _alignment_key(text):
    value = unicodedata.normalize("NFKC", text).casefold()
    return "".join(c for c in value if c.isalnum())


def _period_ends(text, i):
    before = text[i - 1] if i else ""
    after = text[i + 1] if i + 1 < len(text) else ""
    if before.isalnum() and after.isalnum() and before.isascii() and after.isascii():
        return False  # decimals, abbreviations and domains
    if after in (".", "．"):
        return False
    prefix = text[max(0, i - 15) : i + 1]
    if re.search(r"(?i)(?:^|\W)(?:mr|mrs|ms|dr|prof|sr|jr|vs|e\.g|i\.e|[a-z]|(?:[a-z]\.)+[a-z])\.$", prefix):
        return False
    return True


def split_sentences(text):
    start = 0
    for i, ch in enumerate(text):
        if ch in "\r\n。！？!?…" or (ch in ".．" and _period_ends(text, i)):
            end = i + 1
            while end < len(text) and text[end] in '。！？!?…”’"」』】）)':
                end += 1
            if end > start and text[start:end].strip():
                yield text[start:end].strip()
                start = end
    if text[start:].strip():
        yield text[start:].strip()


def build_sentence_timestamps(text, time_stamps, duration=None):
    """Match tokens monotonically. A missing span never gets a whole-file timestamp."""
    slices = list(split_sentences(text))
    limits = []
    keys = []
    total = 0
    for part in slices:
        key = _alignment_key(part)
        keys.append(key)
        total += len(key)
        limits.append(total)
    target = "".join(keys)
    starts = [None] * len(slices)
    ends = [None] * len(slices)
    cursor = 0
    prev = 0
    for item in time_stamps or []:
        key = _alignment_key(item.get("text", item.get("word", "")))
        if not key:
            continue
        try:
            a = float(item.get("start", item.get("start_time")))
            b = float(item.get("end", item.get("end_time")))
        except (ValueError, TypeError):
            continue
        if not (math.isfinite(a) and math.isfinite(b) and 0 <= a < b) or a < prev - 0.001:
            continue
        if duration is not None:
            b = min(duration, b)
        if a >= b:
            continue
        pos = target.find(key, cursor)
        if pos < 0:
            continue
        idx = bisect.bisect_right(limits, pos)
        cursor = pos + len(key)
        if cursor > limits[idx]:
            # One token crosses a punctuation boundary. Do not invent two word times.
            continue
        if starts[idx] is None:
            starts[idx] = round(a, 3)
        ends[idx] = round(b, 3)
        prev = b
    return [dict(id=i, text=part, start=starts[i], end=ends[i]) for i, part in enumerate(slices)]


def glossary(prompt, defaults):
    """Only restore spellings or explicit literal aliases. No user-supplied regex."""
    supplied = [s.strip() for s in re.split(r"[\n,，、;；]", prompt or "") if s.strip()]
    if len(supplied) > 128 or len(prompt or "") > 4096:
        raise ValueError("prompt supports up to 128 terms and 4096 characters")
    pairs = {}
    for entry in supplied:
        left, sep, right = entry.partition("=>")
        if not left.strip() or (sep and not right.strip()):
            raise ValueError("Use a term, or source=>replacement")
        pairs[left.strip()] = right.strip() if sep else left.strip()
    return pairs, defaults


@lru_cache(maxsize=1)
def _default_terms(terms):
    # Avoid changing ordinary English words such as 'mom' or 'st'.
    return {
        t: t
        for t in terms
        if (t.isupper() and t.isascii() and len(t) >= 3) or re.search(r"[\u3400-\u9fff]", t)
    }


def apply_terms(text, terms):
    if not terms or not text:
        return text
    allow_han = not text.isascii() and (" " in text or "\t" in text)
    patterns = []
    changes = []
    for key, value in sorted(terms.items(), key=lambda pair: -len(pair[0])):
        if key.isascii() and key.isupper() and key.isalpha() and len(key) <= 10:
            pat = r"[ \t]*".join(map(re.escape, key))
        elif key == value and not key.isascii():
            # Allow spaces introduced between Han characters.
            if not allow_han:
                continue
            pat = r"[ \t]*".join(map(re.escape, key))
        else:
            pat = re.escape(key)
        if key[0].isascii() and key[0].isalnum():
            pat = r"(?<![A-Za-z0-9])" + pat
        if key[-1].isascii() and key[-1].isalnum():
            pat += r"(?![A-Za-z0-9])"
        patterns.append("(" + pat + ")")
        changes.append(value)
    if not patterns:
        return text
    return re.sub("|".join(patterns), lambda m: changes[m.lastindex - 1], text, flags=re.IGNORECASE)


def format_result(result, language, options, terms, numbers):
    forced = options.transcript is not None

    def display(text):
        if forced:
            return text
        supplied, defaults = terms
        if numbers:
            text = normalize_zh_numbers(text)
        return apply_terms(apply_terms(text, _default_terms(defaults)), supplied)

    raw = result.text
    response = {"text": display(raw), "language": language_label(raw, language)}
    if options.response_format == "json" and not options.timestamp_granularities:
        return response
    response.update(duration=result.duration, language_source="request" if language else "text_estimate")
    if options.timestamp_granularities:
        warnings = list(result.warnings)
        timed = "".join(t["text"] for t in result.items)
        if _alignment_key(timed) != _alignment_key(raw):
            warnings.append("Native timing tokens do not cover the complete transcript.")
        if options.return_sentence_timestamps:
            spans = build_sentence_timestamps(raw, result.items, result.duration)
            for item in spans:
                item["text"] = display(item["text"])
            if any(x["start"] is None for x in spans):
                warnings.append("Some sentences have no reliable timing.")
            response["sentences"] = spans
        if "word" in options.timestamp_granularities:
            response["words"] = [dict(word=w["text"], start=w["start"], end=w["end"]) for w in result.items]
            if response["text"] != raw:
                response["raw_text"] = raw
        if warnings:
            response["alignment_warnings"] = list(dict.fromkeys(warnings))
    return response


def subtitles(result, fmt):
    """Export only cues with timing evidence."""

    def stamp(value):
        seconds, ms = divmod(round(value * 1000), 1000)
        minutes, s = divmod(seconds, 60)
        h, m = divmod(minutes, 60)
        sep = "," if fmt == "srt" else "."
        return f"{h:02}:{m:02}:{s:02}{sep}{ms:03}"

    if result.get("alignment_warnings"):
        raise ValueError("Incomplete alignment. Use verbose_json to inspect timing warnings.")
    blocks = ["WEBVTT"] if fmt == "vtt" else []
    for n, span in enumerate(result["sentences"], 1):
        if span["start"] is None or span["end"] is None:
            raise ValueError("Cannot export a subtitle without timestamps.")
        label = f"{n}\n" if fmt == "srt" else ""
        cue = html.escape(span["text"], quote=False)
        blocks.append(f"{label}{stamp(span['start'])} --> {stamp(span['end'])}\n{cue}")
    return "\n\n".join(blocks) + "\n\n"
