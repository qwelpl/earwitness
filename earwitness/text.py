import re

# How letter names come out of a character CTC model ("ECG" -> "E SEE GEE").
LETTER_NAMES = {
    "A": "A", "B": "BE", "C": "SEE", "D": "DE", "E": "E", "F": "EF", "G": "GEE",
    "H": "AITCH", "I": "I", "J": "JAY", "K": "KAY", "L": "EL", "M": "EM", "N": "EN",
    "O": "O", "P": "PE", "Q": "CUE", "R": "AR", "S": "ES", "T": "TE", "U": "YOU",
    "V": "VE", "W": "DOUBLE YOU", "X": "EX", "Y": "WHY", "Z": "ZED",
}

ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def number_words(n):
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    if n < 1000:
        rest = n % 100
        return ONES[n // 100] + " hundred" + ("" if rest == 0 else " " + number_words(rest))
    if 1100 <= n < 2000 or 2010 <= n < 2100:
        # read like a year: 1984 -> nineteen eighty four
        hi, lo = divmod(n, 100)
        return number_words(hi) + " " + ("hundred" if lo == 0 else number_words(lo))
    if n < 1_000_000:
        rest = n % 1000
        return number_words(n // 1000) + " thousand" + ("" if rest == 0 else " " + number_words(rest))
    return " ".join(ONES[int(d)] for d in str(n))


def spoken(word):
    """Display word -> list of uppercase spoken tokens the acoustic model can align."""
    w = word.strip()
    if not w:
        return []
    core = w.strip(".,!?;:\"()[]{}")
    if re.fullmatch(r"[A-Z]{2,5}s?", core) and core not in ("I", "A"):
        letters = core[:-1] if core.endswith("s") else core
        out = []
        for ch in letters:
            out += LETTER_NAMES[ch].split()
        if core.endswith("s"):
            out[-1] += "S"
        return out
    out = []
    for part in re.split(r"[-/–—\s]+", core):
        m = re.fullmatch(r"(\d+)(st|nd|rd|th|s)?", part)
        if m:
            out += number_words(int(m.group(1))).upper().split()
            continue
        if re.fullmatch(r"\d+:\d\d", part):
            h, mm = part.split(":")
            out += number_words(int(h)).upper().split()
            if mm != "00":
                out += number_words(int(mm)).upper().split()
            continue
        part = part.replace("%", " percent").replace("&", " and")
        cleaned = re.sub(r"[^A-Za-z' ]", "", part).upper().replace("’", "'")
        out += [t for t in cleaned.split() if t.strip("'")]
    return out


def tokenize(text):
    """Split a transcript into display words, keeping punctuation attached."""
    return [w for w in re.split(r"\s+", text.strip()) if w]
