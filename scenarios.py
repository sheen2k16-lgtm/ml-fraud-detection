"""
Демонстрационные сценарии по 17 видам мошенничества (ТЗ, критерии MVP-03 и MVP-07):
для каждого вида одна операция или событие → решение → причины связной фразой на русском.

Для каждого вида берётся мошенническая операция (событие) проверочного периода с наибольшим скором,
то есть лучший пример вида; рядом приводится полнота по всему виду, чтобы пример не выдавался
за типичный результат. Сценарий пройден, если решение «Отказ» или «Ручная проверка».

Запуск:  python scenarios.py --data data
Результат: data/scenarios.json и data/scenarios.md; код выхода 1, если есть непройденные сценарии.
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd
import lightgbm as lgb

import aux_models as A
from explain_serve import load, to_numeric

POLICY = {"decline": 0.0005, "review": 0.003, "mfa": 0.01}
DEC_RU = {"Decline": "Отказ", "Review": "Ручная проверка", "MFA": "Запрос MFA", "Approve": "Одобрено"}
TX_RU = {"pos": "Оплата картой", "qr_payment": "Оплата по QR", "ecom": "Интернет-покупка", "atm_withdrawal": "Снятие в банкомате",
         "p2p_phone": "Перевод по номеру телефона", "transfer_own": "Перевод между своими счетами",
         "payment_utility": "Коммунальный платёж", "loan_disbursement": "Выдача займа"}
CH_RU = {"pos": "терминал", "atm": "банкомат", "mobile": "мобильное приложение", "web": "интернет-банкинг"}

TYPES = [  # номер вида в ТЗ (раздел 4.9), название, fraud_type или журнал
    (1, "Фиктивные магазины и объявления", "fake_shop"), (2, "Ложные звонки «банка», «полиции»", "phone_scam"),
    (3, "Лжеинвестирование", "investment_scam"), (4, "Взлом аккаунтов знакомых в мессенджерах", "messenger_friend"),
    (5, "Кредитное мошенничество", "credit_fraud"), (6, "Захват учётной записи", "account_takeover"),
    (7, "Перевыпуск SIM-карты", "sim_swap"), (8, "Удалённый доступ к телефону", "remote_access"),
    (9, "Дипфейки для обхода биометрии", "deepfake_biometric"), (10, "Кража карты и скимминг", "card_theft|atm_skimming"),
    (11, "Покупки без карты (CNP)", "cnp_ecom"), (12, "Дропперы", "dropper_cashout"), (13, "Подмена QR-кода", "qr_substitution"),
    (14, "Ложные оспаривания клиентом", "journal:disputes"), (15, "Счета на подставных лиц", "journal:applications"),
    (16, "Внутреннее мошенничество", "journal:employees"), (17, "Атаки на банкомат", "journal:atm"),
]


def plural(n, one, few, many):
    n = abs(int(round(n)))
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


def times(v):
    k = float(np.exp(v))
    return f"в {k:.0f} {plural(k, 'раз', 'раза', 'раз')}" if k >= 2 else f"в {k:.1f} раза".replace(".", ",")


def money(v):
    return f"{v:,.0f}".replace(",", " ") + " ₸"


# признак операции → фраза-причина по значению (None: признак не даёт понятной причины)
TX_CLAUSES = {
    "amount_vs_client_mean": lambda v: f"сумма {times(v)} больше обычной для клиента" if v > 0.4 else None,
    "new_recipient": lambda v: "получатель новый для клиента" if v == 1 else None,
    "call_active": lambda v: "во время телефонного звонка" if v == 1 else None,
    "screen_sharing": lambda v: "при включённой демонстрации экрана" if v == 1 else None,
    "remote_access_app": lambda v: "при запущенном приложении удалённого доступа" if v == 1 else None,
    "sim_swap_24h": lambda v: "SIM-карту клиента заменили меньше суток назад" if v == 1 else None,
    "new_device": lambda v: "с нового для клиента устройства" if v == 1 else None,
    "device_clients_so_far": lambda v: f"этим устройством пользуются {v:.0f} {plural(v, 'клиент', 'клиента', 'клиентов')}" if v > 1 else None,
    "min_since_loan": lambda v: f"через {v:.0f} {plural(v, 'минуту', 'минуты', 'минут')} после выдачи займа" if v < 600 else None,
    "liveness_last_1h": lambda v: f"живость лица при биометрии всего {v:.2f}".replace(".", ",") if v < 0.8 else None,
    "away_from_home": lambda v: "не в домашнем городе клиента" if v == 1 else None,
    "new_terminal": lambda v: "в банкомате, где клиент раньше не снимал" if v == 1 else None,
    "foreign_ip": lambda v: "с зарубежного IP-адреса" if v == 1 else None,
    "foreign_merchant": lambda v: "у зарубежного мерчанта" if v == 1 else None,
    "recipient_listed": lambda v: "получатель в списке подозреваемых" if v == 1 else None,
    "subj_payers_24h": lambda v: f"получателю за сутки платили {v:.0f} {plural(v, 'клиент', 'клиента', 'клиентов')}" if v >= 3 else None,
    "subj_payers_7d": lambda v: f"получателю за неделю платили {v:.0f} {plural(v, 'клиент', 'клиента', 'клиентов')}" if v >= 3 else None,
    "subj_tx_7d": lambda v: f"у получателя {v:.0f} {plural(v, 'входящая операция', 'входящие операции', 'входящих операций')} за неделю" if v >= 5 else None,
    "subj_payers_spike": lambda v: "у получателя всплеск новых плательщиков" if v > 1.5 else None,
    "subj_known_frauds": lambda v: f"по получателю уже {plural(v, 'было', 'было', 'было')} {v:.0f} {plural(v, 'сообщение', 'сообщения', 'сообщений')} о мошенничестве" if v > 0 else None,
    "subj_known_fraud_rate_7d": lambda v: "по получателю уже поступали сообщения о мошенничестве" if v > 0 else None,
    "subj_has_known_fraud": lambda v: "по получателю уже поступали сообщения о мошенничестве" if v == 1 else None,
    "recipient_tenure_days": lambda v: f"счёт получателя открыт {v:.0f} {plural(v, 'день', 'дня', 'дней')} назад" if v < 120 else None,
    "recipient_external": lambda v: "получатель в другом банке" if v == 1 else None,
    "out_up_streak": lambda v: f"{v:.0f}-й подряд перевод с ростом суммы" if v >= 2 else None,
    "out_growth": lambda v: f"сумма выросла {times(v)} к прошлому переводу" if v > 0.2 else None,
    "inv_foreign_14d": lambda v: f"{v:.0f} {plural(v, 'платёж', 'платежа', 'платежей')} на зарубежные инвестплатформы за 14 дней" if v > 0 else None,
    "inv_cnt_14d": lambda v: f"{v:.0f} {plural(v, 'платёж', 'платежа', 'платежей')} на инвестплатформы за 14 дней" if v > 0 else None,
    "out_sum_14d": lambda v: f"переводы за 14 дней на {money(v)}" if v > 0 else None,
    "sum_1h": lambda v: f"за час операций на {money(v)}" if v > 0 else None,
    "cnt_1h": lambda v: f"{v:.0f} {plural(v, 'операция', 'операции', 'операций')} за час" if v >= 2 else None,
    "night": lambda v: "ночью" if v == 1 else None,
    "tenure_days": lambda v: "счёт клиента открыт недавно" if v < 60 else None,
    "n_prev_tx": lambda v: "у клиента почти нет истории операций" if v < 5 else None,
    "merchant_in_24h": lambda v: f"у мерчанта {v:.0f} {plural(v, 'оплата', 'оплаты', 'оплат')} за сутки" if v >= 3 else None,
    "merchant_first_seen": lambda v: "мерчант встретился впервые" if v == 1 else None,
    "new_recipients_30d": lambda v: f"{v:.0f} {plural(v, 'новый получатель', 'новых получателя', 'новых получателей')} за 30 дней" if v >= 3 else None,
    "amount": lambda v: f"сумма {money(v)}",
}
JOURNAL_CLAUSES = {
    "disputes": {
        "prior_disputes": lambda v: f"клиент уже оспаривал {v:.0f} {plural(v, 'операцию', 'операции', 'операций')}" if v > 0 else None,
        "usual_device": lambda v: "операция сделана с обычного устройства клиента" if v == 1 else None,
        "away_from_home": lambda v: "операция в домашнем городе клиента" if v == 0 else None,
        "foreign": lambda v: "у операции нет зарубежных признаков" if v == 0 else None,
        "days_to_dispute": lambda v: f"спор подан через {v:.0f} {plural(v, 'день', 'дня', 'дней')} после операции",
        "amount": lambda v: f"сумма {money(v)}",
        "tenure_days": lambda v: f"клиент обслуживается {v:.0f} {plural(v, 'день', 'дня', 'дней')}" if v > 0 else None,
    },
    "applications": {
        **{f"prev_same_{c}": (lambda name, verb: (lambda v: f"{name} уже {verb} в {v:.0f} {plural(v, 'другой заявке', 'других заявках', 'других заявках')}" if v > 0 else None))(n, vb)
           for c, n, vb in [("phone_id", "телефон", "указан"), ("device_id", "устройство", "использовано"), ("address_id", "адрес", "указан")]},
        **{f"days_since_same_{c}": (lambda name, verb: (lambda v: f"{name} {verb} в другой заявке {v:.0f} {plural(v, 'день', 'дня', 'дней')} назад" if v == v else None))(n, vb)
           for c, n, vb in [("phone_id", "тот же телефон", "указан"), ("device_id", "то же устройство", "использовано"), ("address_id", "тот же адрес", "указан")]},
        "n_attrs_shared": lambda v: f"{v:.0f} из 3 реквизитов совпадают с другими заявками" if v > 0 else None,
        "shared_total": lambda v: f"{v:.0f} совпадений реквизитов с другими заявками" if v > 0 else None,
    },
    "employees": {
        "night_vs_usual": lambda v: "работа в нехарактерное для сотрудника вечернее время" if v > 0.3 else None,
        "night": lambda v: "вечером или ночью" if v == 1 else None,
        "views_1h": lambda v: f"{v:.0f} {plural(v, 'просмотр', 'просмотра', 'просмотров')} клиентов за час" if v >= 3 else None,
        "views_24h": lambda v: f"{v:.0f} {plural(v, 'просмотр', 'просмотра', 'просмотров')} клиентов за сутки" if v >= 5 else None,
        "change_phone_7d": lambda v: f"{v:.0f} {plural(v, 'смена', 'смены', 'смен')} телефона клиентам за неделю" if v > 0 else None,
        "client_other_city": lambda v: "клиент из другого города, чем отделение сотрудника" if v == 1 else None,
        "hour": lambda v: f"в {v:.0f}:00",
    },
    "atm": {
        "dispense_without_transaction_30m": lambda v: "выдача наличных без операции клиента" if v > 0 else None,
        "unknown_usb_device_30m": lambda v: "подключено неизвестное USB-устройство" if v > 0 else None,
        "tamper_sensor_30m": lambda v: "сработал датчик вскрытия" if v > 0 else None,
        "dispenser_reconnected_30m": lambda v: "диспенсер переподключали" if v > 0 else None,
        "service_mode_30m": lambda v: "банкомат переводили в сервисный режим" if v > 0 else None,
        "night": lambda v: "ночью" if v == 1 else None,
        "events_30m": lambda v: f"{v:.0f} {plural(v, 'событие', 'события', 'событий')} за 30 минут" if v >= 3 else None,
        "cash_load_12h": lambda v: "плановой инкассации в этот день не было" if v == 0 else None,
    },
}


# общие признаки: в фразу попадают, только если содержательных причин меньше трёх
LOW_PRIORITY = {"amount", "sum_1h", "hour", "tenure_days", "days_to_dispute", "out_sum_14d"}


def phrase(contrib, cols, values, clauses, k=3):
    """Связная фраза из главных причин, повысивших риск: «перевод новому получателю, сумма в 6 раз больше обычной, во время звонка»."""
    main, low, used = [], [], set()
    for j in np.argsort(-contrib):
        if contrib[j] <= 0:
            break
        f = clauses.get(cols[j])
        if f is None or pd.isna(values[j]):
            continue
        c = f(values[j])
        if c and c not in used:
            (low if cols[j] in LOW_PRIORITY else main).append(c)
            used.add(c)
    out = (main + low)[:k]
    if not out:
        return "сочетание нескольких слабых признаков"
    text = out[0] if len(out) == 1 else ", ".join(out[:-1]) + " и " + out[-1]
    return text[0].upper() + text[1:]


def decide(share):
    if share <= POLICY["decline"]:
        return "Decline"
    if share <= POLICY["decline"] + POLICY["review"]:
        return "Review"
    if share <= POLICY["decline"] + POLICY["review"] + POLICY["mfa"]:
        return "MFA"
    return "Approve"


def tx_scenarios(d):
    tx, X, lab = load(d)
    Xn, cats, maps = to_numeric(X)
    t0 = tx["ts"].min().normalize()
    day = (tx["ts"] - t0).dt.days.values
    tr, te = day < 30, day >= 60
    yk = (lab["report_ts"].notna() & (lab["report_ts"] <= t0 + pd.Timedelta(days=60))).astype(int).values
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=100, verbose=-1,
                           random_state=1).fit(Xn[tr], yk[tr], categorical_feature=cats)
    T = tx.loc[te].reset_index(drop=True)
    Xt = Xn[te].reset_index(drop=True)
    ft = lab.loc[te, "fraud_type"].reset_index(drop=True)
    p = m.predict_proba(Xt)[:, 1]
    rank = pd.Series(p).rank(ascending=False, method="first").values
    share = rank / len(p)
    dec = np.array([decide(s) for s in share])
    cols = list(Xt.columns)
    out = {}
    for num, name, key in TYPES:
        if key.startswith("journal:"):
            continue
        types = key.split("|")
        idx = np.where(ft.isin(types).values)[0]
        if not len(idx):
            continue
        best = idx[np.argmax(p[idx])]
        c = m.booster_.predict(Xt.iloc[[best]], pred_contrib=True)[0, :-1]
        row = T.iloc[best]
        caught = np.isin(dec[idx], ["Decline", "Review"]).mean()
        out[num] = {
            "number": num, "name": name, "source": "операции",
            "object": f"{TX_RU.get(row['tx_type'], row['tx_type'])} на {money(row['amount_kzt'])}, {CH_RU.get(row['channel'], row['channel'])}"
                      + (f", {row['city']}" if pd.notna(row["city"]) else "") + f", {row['ts'].strftime('%d.%m.%Y %H:%M')}",
            "id": row["tx_id"], "fraud_type": ft.iloc[best], "score": round(float(p[best]), 4),
            "decision": dec[best], "decision_ru": DEC_RU[dec[best]],
            "reasons": phrase(c, cols, Xt.iloc[best].values, TX_CLAUSES),
            "type_cases": int(len(idx)), "type_stopped_or_reviewed": round(float(caught), 3),
        }
    return out


def journal_scenarios(d):
    tx = pd.read_parquet(f"{d}/transactions.parquet")
    cl = pd.read_parquet(f"{d}/clients.parquet")
    builders = {
        14: ("disputes", lambda: A.disputes_model(pd.read_parquet(f"{d}/disputes.parquet"), tx, cl, return_data=True), "спор"),
        15: ("applications", lambda: A.applications_model(pd.read_parquet(f"{d}/applications.parquet"), return_data=True), "заявка"),
        16: ("employees", lambda: A.employee_model(pd.read_parquet(f"{d}/employee_actions.parquet"), cl, return_data=True), "действие"),
        17: ("atm", lambda: A.atm_model(pd.read_parquet(f"{d}/atm_events.parquet"), return_data=True), "событие"),
    }
    out = {}
    for num, (key, build, noun) in builders.items():
        X, y, ts, src = build()
        tr, te = A.time_split(ts)
        Xn, cats, _ = to_numeric(X)
        m = lgb.LGBMClassifier(random_state=1, **A.PARAMS).fit(Xn[tr], y[tr], categorical_feature=cats)
        p = m.predict_proba(Xn[te])[:, 1]
        yt = y[te]
        # на проверку уходят события с наибольшим скором, вдвое больше доли положительных
        k = max(1, int(round(2 * yt.mean() * len(yt))))
        thr = np.sort(p)[::-1][k - 1]
        flagged = p >= thr
        pos = np.where(yt == 1)[0]
        best = pos[np.argmax(p[pos])]
        c = m.booster_.predict(Xn[te].iloc[[best]], pred_contrib=True)[0, :-1]
        row = src[te].iloc[best]
        name = [n for nn, n, _ in TYPES if nn == num][0]
        if key == "disputes":
            obj = f"Спор по операции {row['tx_id']} на {money(row['amount_kzt'])}, причина: " \
                  f"{'товар не получен' if row['reason'] == 'goods_not_received' else 'операцию не совершал'}"
        elif key == "applications":
            obj = f"Заявка на открытие счёта, канал {'онлайн' if row['channel'] == 'online' else 'отделение'}, {row['city']}, возраст {row['age_band']}"
        elif key == "employees":
            obj = f"Сотрудник {row['employee_id']} ({row['branch_city']}), действие «{ {'view_client': 'просмотр клиента', 'change_phone': 'смена телефона'}.get(row['action'], row['action']) }», клиент {row['client_id']}"
        else:
            obj = f"Банкомат {row['terminal_id']}, событие «{row['event_type']}», {pd.Timestamp(row['ts']).strftime('%d.%m.%Y %H:%M')}"
        out[num] = {
            "number": num, "name": name, "source": "журнал",
            "object": obj, "score": round(float(p[best]), 4),
            "decision": "Review" if flagged[best] else "Approve",
            "decision_ru": "На проверку" if flagged[best] else "Без реакции",
            "reasons": phrase(c, list(Xn.columns), Xn[te].iloc[best].values, JOURNAL_CLAUSES[key]),
            "type_cases": int(len(pos)), "type_stopped_or_reviewed": round(float(flagged[pos].mean()), 3),
        }
    return out


def to_markdown(sc):
    lines = ["# Демонстрационные сценарии по 17 видам мошенничества", "",
             "Сценарий: операция или событие → решение → причины. Для каждого вида показан лучший пример проверочного периода; "
             "колонка «Вид целиком» показывает, какая доля всех случаев вида уходит на отказ или ручную проверку.",
             f"Политика решений: отказ {POLICY['decline']:.2%}, ручная проверка {POLICY['review']:.1%}, MFA {POLICY['mfa']:.0%} операций "
             "(пример, с банком не согласован). Данные синтетические.", "",
             "| № | Вид | Решение | Причины | Вид целиком | Итог |", "| --- | --- | --- | --- | --- | --- |"]
    for n in sorted(sc):
        s = sc[n]
        ok = s["decision"] in ("Decline", "Review")
        lines.append(f"| {n} | {s['name']} | {s['decision_ru']} | {s['reasons']} | {s['type_stopped_or_reviewed']:.0%} из {s['type_cases']} | {'пройден' if ok else 'не пройден'} |")
    lines += ["", "## Сценарии подробно", ""]
    for n in sorted(sc):
        s = sc[n]
        lines += [f"### {n}. {s['name']}", "", f"- Что произошло: {s['object']}.", f"- Решение: {s['decision_ru']}, скор {str(s['score']).replace('.', ',')}.",
                  f"- Причины: {s['reasons']}.", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    a = ap.parse_args()
    sc = {**tx_scenarios(a.data), **journal_scenarios(a.data)}
    passed = sum(s["decision"] in ("Decline", "Review") for s in sc.values())
    res = {"policy": POLICY, "passed": passed, "total": len(sc), "scenarios": [sc[k] for k in sorted(sc)]}
    with open(f"{a.data}/scenarios.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2, default=str)
    with open(f"{a.data}/scenarios.md", "w", encoding="utf-8") as fh:
        fh.write(to_markdown(sc))
    for k in sorted(sc):
        s = sc[k]
        print(f"{k:2d}. {s['name']}: {s['decision_ru']}. {s['reasons']}")
    print(f"Пройдено {passed} из {len(sc)}")
    sys.exit(0 if passed == len(sc) == 17 else 1)


if __name__ == "__main__":
    main()
