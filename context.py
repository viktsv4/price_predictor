import json
import re
from features import extract, PRICE, MASK, OFFER, BUDGET, NEG, NONPRICE, has, amount

NUMWORD = (r"один|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|"
           r"[а-яё]+надцать|двадцать|тридцать|сорок|[а-яё]+десят|сто|двести|"
           r"триста|четыреста|[а-яё]+сот|миллион(?:а|ов)?")
LONG = re.compile(
    rf"\b(?:{NUMWORD})(?: +(?:{NUMWORD}))+(?: +тысяч[аи]?)?(?: +рублей)?\b|"
    rf"\b(?:{NUMWORD}) +тысяч[иа]?(?: +рублей)?\b|"
    r"\d+ *(?:млн|мил|м|миллион) +\d{2,3}(?: *т(?:ыс)?)?\b|"
    r"\d+[’']\d+(?: *млн)?|"
    r"\d+(?:[. ,]\d+)? *(?:руб(?:лей)?/мес|в месяц|тыс\. *руб\b|млн\. *руб\.)|"
    + PRICE.pattern + r"|\b(?:сто|триста|двести|пятьсот|тр[её]хсот)\b", re.I)
INTENT = OFFER + "|" + BUDGET + r"|(?:^|\s)(?:за|до|по)\s*$|хотел|сумм|цен[ау]|можно|реально|забира|хочу|возьм|взя[тл]|дам\b|торг|нормаль|могу|надо|хватит|расч[её]т|более|потрат|прошу"
DECLINE = r"мало|не готов|не интерес|дешев|дёшев|не отдам|откаж|ниже|миним|не могу|не пойд|не подойд|смешн|извин|отда[мт]|соглас|забира|самовывоз|край|торг|нет\b"
ASK = r"сколько|ваш[аи]? (?:сумм|предлож|цен)|хотите|хотели|за какую|рассчит|бюдж|предлаг|за сколько|ожидан|цен[ау]|дорог"
OTHER = r"наш[её]л|предложили|у других|нов[аы][йя]|в магазин|другие|продал|продан|покупал|купил|заказал|брал|стои[тл]|сказал|просят|вы писали|у вас|правильно|верно|объявлен"
MEASURE = r"модель|дат[ау]|число|год|размер|врем|дн[яей]|сколько штук|сколько лет|пробег|километр|час|температур|айфон|iphone|градус|вес|рост|этаж|кв\.|метр|площад|во сколько|месяц[ае]|литр"
AGREE = r"заберу|возьму|куплю|предлагаю|готов|по рукам|давай|отдад|сдад|сниму|забрать|заплачу|договор|соглас|могу дать|рассмотрите|оплачу"
DAY = re.compile(r"(?:[012]?\d|3[01])[.,:/](?:[01]?\d|[0-5]\d)(?:[./]\d{2,4})?$")
SCALE = re.compile(r"мил|мл|лям|ты|[ктk₽р$]")
TOKENS = re.compile(r"[а-яёa-z]+|\d+|[?!]")


def stem(text):
    return ["число" if t.isdigit() else t[:5] for t in TOKENS.findall(text)]


def nearby(numbers, price):
    if not numbers or price <= 0:
        return [0, 0, 0, 0, 0]
    ratios = [n/price for n in numbers if n > 0]
    ratios = [r for r in ratios if 0.35 <= r <= 2.8]
    return [1 in ratios, any(1 < r < 1.6 for r in ratios),
            any(.6 < r < 1 for r in ratios), any(r != 1 for r in ratios), len(ratios)]


def enriched(row):
    candidates = extract(row, LONG)
    if not candidates:
        return []
    msgs = json.loads(row["payload"])
    texts = [MASK.sub(lambda m: " "*len(m[0]), m["text"]).lower() for m in msgs]
    sellers = [(i, amount(m[0])) for i, s in enumerate(texts) if msgs[i]["side"]
               for m in PRICE.finditer(s)]
    values = [amount(c.raw.lower()) for c in candidates]
    for k, c in enumerate(candidates):
        i = c.message
        s = texts[i]
        left = s[:c.start].rstrip()
        right = s[c.end:].lstrip()
        a = re.split(r"[!?;\n]|\. ", left)[-1][-55:]
        b = re.split(r"[!?;\n]|\. ", right)[0][:55]
        local = a + " @ " + b
        raw = c.raw.lower()
        prev = [s for j,s in enumerate(texts[:i]) if msgs[j]["side"] and s.strip()]
        after = [s for j,s in enumerate(texts[i+1:],i+1) if msgs[j]["side"] and s.strip()]
        prompt = " ".join(prev[-2:])[-180:]
        reply = " ".join(after[:2])[:180]
        next_buyer = " ".join(texts[j] for j in range(i+1, min(i+3,len(texts)))
                               if not msgs[j]["side"])
        earlier = [v for j,v in sellers if j<i]
        later = [v for j,v in sellers if j>i]
        val = values[k]
        before = values[:k]
        following = values[k+1:]
        numeric = re.sub(r"\D", "", raw)
        digits = int(numeric[:12] or "0")
        scale = bool(SCALE.search(raw))
        neighbors = [*earlier, *later, *before, *following]
        units = [val*1000 if val<10000 else val/1000]
        c.numeric.extend([
            len(prev),len(after),len(earlier),len(later),len(prompt),len(reply),
            sum(x.message==i for x in candidates), sum(x.message==i for x in candidates[:k]),
            len(a),len(b),len(a.split()),len(b.split()),len(local.strip()),
            digits, digits%10, digits%50==0, digits%500==0, 1990<=digits<=2035,
            bool(DAY.fullmatch(raw)), has(r"\d\s*[:хx×/-]$",left),has(r"^[:хx×/-]\s*\d",right),
            bool(re.search(r"[A-ZА-Я][a-zа-яёa-zA-ZА-Я]+ *$", msgs[i]["text"][:c.start])),
            has(r"\b(?:на|в|по|к|за|до)\s*$",a), has(r"(?:^|\s)за\s*$",a),
            has(r"^\s*(?:руб|тыс|₽|млн)",right),has(r"\bот\s*$",a),
            has(r"\d",a),has(r"\d",b),has(r"\d",prompt),has(r"\d",reply),
            has(r"(?:за|до|по)\s*$",a) and not has(NONPRICE,b),
            scale, has(r"^[а-я]", raw), has(r"^\W*$",a), has(r"^\W*$",b),
            len(s.split()),len(s.splitlines()),bool(neighbors), val==max(values),
            *nearby(earlier,val), *nearby(later,val), *nearby(before,val), *nearby(following,val),
            *nearby(neighbors,units[0]),
            *[has(p,t) for p in (ASK,DECLINE,MEASURE,OTHER,BUDGET,NEG,AGREE,INTENT)
              for t in (a,b,prompt,reply,next_buyer)],
        ])
        l,r = stem(left),stem(right)
        words = []
        for prefix, seq in (("лев",l[::-1]), ("прав",r)):
            for j,w in enumerate(seq[:6]):
                words.extend([prefix+w, prefix+str(j)+w])
                if j<2:
                    c.categorical[prefix+str(j)] = w
        for pre, sentence in (("вопрос",prompt),("ответ",reply),("далее",next_buyer)):
            words.extend(pre+w for w in stem(sentence)[:20])
        c.words += " " + " ".join(words)
        c.chars = re.sub(r"\d+", "0", c.chars)
    return candidates
