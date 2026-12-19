import re
import numpy as np
from scipy.special import expit, logit

GROUPS = {
    "limit": r"\b(?:край|потолок|максимум|предел|бюджет)\b.{0,14}@|@.{0,12}\b(?:это край|край|предел|потолок|бюджет)\b",
    "own": r"\b(?:мо[яёе] (?:цена|предложение)|цену вижу|могу предложить|могу дать|готов (?:отдать|дать|купить|заплатить)|ближе к|рассчитыва[лю]|потяну|могу заплатить|смогу (?:дать|отдать)|предлагаю|дам за)\b.{0,14}@|@\s*(?:могу дать|предлагаю|могу предложить|готов дать|заплачу|смогу дать)",
    "extra": r"(?:доплат[ауыи]?|доплачу|сверху|скидк[аиуы]|скинете на|минус|плюс)\b.{0,12}@|@.{0,9}(?:допла|скидк|на доставку|сверху|докину)",
    "decline": r"дорог(?:овато|о) за\s*@|@.{0,14}(?:не готов|не заберу|не куплю|не потяну|(?<!больше )не могу|не возьму|очень дорого|это много|дорого для меня)|(?:не потяну|не дам|не готов отдать)\s*(?:за )?@",
    "reference": r"\b(?:купил[аи]?|покупал[аи]?|брал[аи]?|продал[аи]?|наш[её]л|уже уехало|на озоне|в магазине|обходится|выставлен[оа]?|написано|висело|было указано|у вас было|новый стоит|стоят|прода[её]тся)\b.{0,16}@|@.{0,8}(?:наш[её]л|покупал|стоят|купил|прода[её]тся|отдают|обходится)",
    "quantity": r"\b(?:штук|штуки|упаковок|соток|пачек|метров|пробег|объ[её]м|размер|до конца)\b.{0,8}@|@\s*(?:шт\b|штук|пачек|павильон|километр|км\b|год[ау]?\b|метр|градус|час[ао]|минут|соток|недел|дней|дня\b|месяц[ае])",
}
WEIGHTS = {"limit":1.5, "own":1.5, "extra":-3., "decline":-3., "reference":-1.5, "quantity":-3.}
PATTERNS = [re.compile(p) for p in GROUPS.values()]


def signals(data):
    result = []
    for s in data.chars:
        left, _, right = s.partition(" @ ")
        phrase = re.split(r"[!?;]|\. ",left)[-1][-42:]+" @ "+re.split(r"[!?;]|\. ",right)[0][:42]
        result.append([bool(p.search(phrase)) for p in PATTERNS])
    return np.asarray(result, dtype=float)


def adjust(data, scores):
    coefficients = [WEIGHTS[name] for name in GROUPS]
    return expit(logit(np.clip(scores,1e-6,1-1e-6))+signals(data)@coefficients)


def repair_spans(data):
    from copy import copy
    import json
    from context import enriched

    out = copy(data)
    out.raw, out.chars = data.raw.copy(), data.chars.copy()
    possible = [i for i, (raw, text) in enumerate(zip(out.raw, out.chars))
                if raw[-1].lower() in "ктм" and " @ р" in text]
    for i in possible:
        j = data.index[i]
        row = data.rows[j]
        item = enriched(row)[i - np.searchsorted(data.index,j)]
        original = json.loads(row["payload"])[item.message]["text"]
        if original[item.end:item.end+1].lower() == "р":
            left, _, right = out.chars[i].partition(" @ ")
            out.chars[i] = left+" @ "+out.raw[i][-1].lower()+right
            out.raw[i] = out.raw[i][:-1].rstrip()
    out.y = out.raw == out.target[out.index]
    return out


def later_offer(data, conf):
    from features import amount
    out = conf.copy()
    values = np.array([amount(s.lower()) for s in data.raw])
    for begin,end in zip(data.starts,np.r_[data.starts[1:],len(conf)]):
        if end-begin < 2:
            continue
        order = np.argsort(-conf[begin:end])+begin
        i = order[0]
        j = next((k for k in order if data.raw[k]!=data.raw[i]),None)
        if j is None or j<i or conf[j]<.15 or min(values[i],values[j])<=0:
            continue
        if re.search(r"дорог|не готов|не забер|не куплю|стоит|стоят|предлагали|если (?:цел|нов)|выстав|объявлен|продал|наш[её]л",
                     data.chars[j]):
            continue
        ratio = values[j]/values[i]
        ratio /= 1000**round(np.log(ratio)/np.log(1000))
        if 1.00001 < ratio < 1/.65:
            out[i],out[j] = out[j],out[i]
    return out
