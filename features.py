import json
import math
import re
from dataclasses import dataclass

VERTICALS = ("Goods", "Transport", "Realty", "Services")
MASK = re.compile(r"<[^>]+>|\\u[\da-fA-F]{4}")
SP = r"[^\S\r\n]*"
NUM = r"\d+(?:[., \xa0\u202f]\d{3}(?!\d))*(?:[.,]\d+)?"
UNIT = r"(?:тысяч[аиу]?|тысч?|тыщ[аи]?|млн|миллион(?:а|ов)?|мил|мл|лям[а]?|[ктkmм])(?=\b|р)"
RUB = r"(?:(?:рублей|рубля|рубль|руб|р|рэ|дирхам)\b|[₽$€])"
WORDS = (r"\b(?:(?:один|два|три|четыре|пять|две|десять|пятьсот|пятьдесят) +"
         r"(?:миллион(?:а|ов)?|млн|тысяч[аи]?)|(?:миллион|лям)(?: +(?:двести|триста|пятьдесят))?"
         r"|тысяч[ау]|сотку|тыщу|полтинник|полтора|полмиллиона|десятку|лимон)\b")
PRICE = re.compile(
    rf"(?:\b(?:тысяч|тыщ|мил|миллион|лям) +(?:за +)?{NUM}|"
    rf"{NUM}(?:{SP}(?:млн|м|миллион) *\d{{3}}\b|{SP}\.?{UNIT})?|{WORDS})"
    rf"(?:{SP}\.?{SP}{RUB})?(?:(?<=т\.р)\.|(?<=т\. р)\.)?", re.I)
OFFER = r"заб[ие]р|возьм|купл|купи|отда|отд[аеё]т|отдад|предл[ао]г|предлож|готов|рассмотр|забрал|прода[шёе]|продад|сдад|сниму|забрать|дава[йт]|по рукам|договорим|устроит|заплачу|соглас|подойдет|подойдёт"
BUDGET = r"бюдж|макс|предел|располага|рассчит|расчит|край|потолок|больше нет|не больше|улож|на руках|потяну|в наличии|смогу|есть только"
NEG = r"достав|скид|скину|доплат|обмен|первонач|аванс|залог|комисс|предоплат|дорого|сниж|сброс|уступи"
NONPRICE = r"^(?:год|г\b|км|кг|штук|шт\b|мин|час|дн|дней|метр|см\b|м²|мм|кв|соток|размер|человек|чел\b|литр|л\b|мест|спаль|комн|этаж|лет|раза|дата|дюйм|%|:|янв|фев|марта|апр|мая|июн|июл|авг|сент|окт|нояб|дек)"
SELL = r"торг|скин|миним|цен|отда|дорог|дешев|дёшев|мало|предлаг|предлож|бюдж|уступ|сумм|сколько|рассчит|край"

@dataclass
class Candidate:
    raw: str
    message: int
    start: int
    end: int
    chars: str
    words: str
    categorical: dict
    numeric: list


def amount(raw):
    digits = re.sub(r"[^\d,.]", "", raw).replace(",", ".")
    if digits.count(".") > 1 or re.search(r"\.\d{3}$", digits):
        digits = digits.replace(".", "")
    n = float(digits or 1)
    if re.search("мил|мл|лям|лимон", raw):
        n *= 1e6
    elif re.search(r"ты|[кkт]", raw):
        n *= 1e3
    return min(n, 1e12)


def has(pattern, text):
    return bool(re.search(pattern, text))


def extract(row, pattern=PRICE):
    messages = json.loads(row["payload"])
    clean = [MASK.sub(lambda m: " " * len(m[0]), m["text"]) for m in messages]
    found = [(j, match) for j, s in enumerate(clean) if not messages[j]["side"]
             for match in pattern.finditer(s) if "<" not in messages[j]["text"][match.start():match.end()]]
    values = [amount(m[0].lower()) for _, m in found]
    result = []
    for k, (j, m) in enumerate(found):
        s = clean[j]
        raw = messages[j]["text"][m.start():m.end()]
        v = raw.lower()
        a, b = s[:m.start()].lower().strip(), s[m.end():].lower().strip()
        left, right = " ".join(a.split()[-7:]), " ".join(b.split()[:7])
        prev = clean[j-1].lower().strip()[-110:] if j else ""
        nxt = clean[j+1].lower().strip()[:110] if j+1 < len(clean) else ""
        ctx = left + " @ " + right
        digits = re.sub(r"\D", "", v)
        num = int(digits[:12] or 0)
        unit = re.sub(r"[\d.,\s]", "", v)
        form = re.sub(r"\d+", "N", v)
        value = values[k]
        features = [
            *[row["vertical"] == x for x in VERTICALS],
            len(digits), len(digits)-len(digits.rstrip("0")), math.log1p(value),
            num % 5 == 0, num % 100 == 0, 1950 <= num <= 2035, num <= 24,
            bool(unit), has("₽|руб|р$|дирхам", v), has("ты|тр|мл|мил|лям|[кkт]$", v),
            unit == "м", "." in v, "," in v, " " in v, len(raw),
            m.start() > 0 and s[m.start()-1].isalpha(),
            m.end() < len(s) and s[m.end()].isalpha(),
            len(messages), j, len(messages)-j, len(found), k, len(found)-k,
            value == max(values), value == min(values), values.count(value),
            len(a), len(b), len(s), len(prev), len(nxt), len(a.split()), len(b.split()),
            len(re.findall(r"\d+", s)), len(re.findall(r"\d+", prev)),
            len(re.findall(r"\d+", nxt)), v in prev, v in nxt,
            bool(j and messages[j-1]["side"]), bool(nxt and messages[j+1]["side"]),
            has(r"\bза\W*$", a), has(r"\bдо\W*$", a), has(r"\b(на|от|в|по|с|из)\W*$", a),
            has(r"\b(или|до)\s*$|[-–—]$", a), has(r"^[-–—]", b),
            has(r"^\W*$", b), has(r"\?$", b), b.startswith("?"), "?" in s,
            has(r"[:+№#]$", a), has(NONPRICE, b), has(r"час|врем|завтра|сегодня в", ctx),
            has(r"пробег|размер|километр|год[ау]?\b|соток|квадрат|этаж", ctx),
            has(r"цен|стои|сколько|поч.м|прайс", ctx), has(r"сколько|какая|какой|стоимост", a),
            has(r"здрав|добры|добро|привет", a), has(r"^нет\b|^мало|^не |^забира|^да\b", nxt),
            has(SELL, prev), has(SELL, nxt), has(r"^\s*\d", nxt),
            *[has(pattern, part) for pattern in (OFFER, BUDGET, NEG)
              for part in (left, right, prev, nxt, s.lower())],
        ]
        categories = dict(vertical=row["vertical"], form=form, unit=unit,
                          length=str(len(digits)), zeros=str(len(digits)-len(digits.rstrip("0"))))
        for size in (1, 2, 3, 5):
            categories[f"before{size}"] = a[-size:]
            categories[f"after{size}"] = b[:size]
        words = f"начало {left} сумма {right} конец"
        for pos, text in (("до", prev), ("после", nxt)):
            words += " " + " ".join(pos + w[:5] for w in re.findall(r"[а-яё]+", text))
        result.append(Candidate(raw, j, m.start(), m.end(), ctx, words, categories, features))
    return result
