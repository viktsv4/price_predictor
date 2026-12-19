import re
import numpy as np
from scipy.special import expit, logit

SPEC = re.compile(r"\bдо(?:граду|темпе|разме|пробе|возра|длина|длину|высот|ширин|мощно|рост|вес|объем|объём|площа|колич|килом)\b")
MONEY = re.compile(r"\bдо(?:сумм\w*|цен\w*|стоим|торг\w*|денег|руб\w*|бюдже|предл|плати)\b")
UNITS = re.compile(r"\b(?:на рост|для роста|на вес|мощность|на возраст|площадь|длиной|шириной|высотой|размером)\s*@|"
                   r"@\s*(?:см\b|кг\b|кв\. м|м²|л\.с\.|ватт|лет\b|сантиметр)")
SELLING = re.compile(r"\b(?:продам|продаю|выставил[аи]?|отдам)\s+(?:вам |его |её |ее |это )?за\s*@|"
                     r"\b(?:заберите|выкупите|купите у меня)\s+(?:за )?@")
CHECK = re.compile(r"правильно (?:ли )?(?:я |вс[её] )?(?:понял|понимаю)|"
                   r"\b(?:уточняю|хочу уточнить|у вас в объявлении)\b.{0,22}@|"
                   r"\b(?:итого|получается|выходит)\s*[:,]?\s*@\s*\?|@\s*(?:выходит|получается)\b")
QUOTED = re.compile(r"\b(?:мне (?:цену )?(?:называют|назвали|озвучили)|цена (?:на сайте|в магазине|в объявлении)|"
                    r"цена за (?:сотку|квадрат|метр)|мне обходится|покупал за|на маркетплейсе|озоне|авито оценивает)\b.{0,32}@|"
                    r"@.{0,24}\b(?:обходится|обходиться|ремонта получается|говорят цена)\b")
PARTIAL = re.compile(r"\b(?:плат[её]ж|ежемесячно|взнос|аванс|задаток|залог)\b.{0,12}@|"
                     r"\b(?:по|платить)\s*@\s*в месяц|\b(?:скинете|скиньте|сбросите|сбросьте)\s*@")
POSITIVE = re.compile(r"\b(?:заберу|куплю|предлагал[аи]?|предлагаю|бюджет|возьму|договоримся|готов купить|готов заплатить)\b")


def qualify(data, conf):
    penalties = np.zeros(len(conf))
    for i, (text, raw, words) in enumerate(zip(data.chars, data.raw, data.words)):
        if conf[i] < .1:
            continue
        left, _, right = text.partition(" @ ")
        phrase = re.split(r"[!?;]",left)[-1][-55:]+" @ "+right[:55]
        if raw.lower().endswith(" в месяц"):
            phrase = phrase.replace("@", "@ в месяц", 1)
        if UNITS.search(phrase):
            penalties[i] = 3
        elif POSITIVE.search(phrase):
            continue
        elif SELLING.search(phrase) or PARTIAL.search(phrase):
            penalties[i] = 2
        elif CHECK.search(phrase) or QUOTED.search(phrase):
            penalties[i] = 1.5
        elif (len(text.split()) <= 6 and raw.isdigit() and SPEC.search(words)
              and not MONEY.search(words) and not re.search(r"\bза\s*@|\bдам\b", text)):
            penalties[i] = 2
    return expit(logit(np.clip(conf,1e-8,1-1e-8))-penalties)
